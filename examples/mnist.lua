-- examples/mnist.lua -- M1 acceptance (roadmap.md 2.12)
-- criteria: lua examples/mnist.lua, 2 epochs, test accuracy > 95%
-- upstream reference: python/paddle/dataset/mnist.py (URL/MD5/normalisation mnist.py:31-76).
--
-- data: 4 IDX files under build-test/mnist-data/ (download/extract/MD5 check, see
-- the v1 one-off command is done; the 12-dataset-vision.md sec.3.1 download plan goes to P12).
--   images: magic 2051, num, rows=28, cols=28, num*784 uint8 (big-endian)
--   labels: magic 2049, num, num uint8 (big-endian)
-- normalisation: images/255*2-1 -> [-1,1] (mnist.py:73-75); label 0-9 -> 1-10 (C4).
--
-- known gap (measured 2026-10-26): nn.Linear defaults weight Constant(0)
--   (layer.lua:573 self-admits, 2.9.3 nn.initializer not landed) -- all-zero weights
--   + ReLU dead zone = gradients all 0, training necessarily fails. Conv layers carry their own gaussian init
--   (conv.lua); this script initialises the Linear weight explicitly gaussian (a user-side init;
--   upstream Linear's default is ParamAttr's default initializer). Once the initializer batch lands
--   this line can be deleted.
--
-- 1-based discipline (C4): CrossEntropyLoss's label, argmax's index are all
-- 1-based; layer/argmax internally convert 1-based to 0-based before feeding the op.

-- ---- runtime env (same as smoke: run from the repo root, Insight not required) ----------
-- package.path/cpath point at this repo's Lua layer and paddle_core under build
-- (same as io_smoke.lua; the libpaddle runtime DLLs are placed in PATH by the caller).
-- dual-build machine explicit selection: MNIST_BUILD=build-test-cuda (default build-test,
-- i.e. the M1 acceptance path) + MNIST_DEVICE=gpu goes GPU. On the GPU route data still first goes through
-- from_host_bytes to CPU (the only safe host-byte channel), then :to(device); params and
-- optimiser state follow the default device/param device automatically.
local BUILD_DIR = os.getenv("MNIST_BUILD") or "build-test"
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path
package.cpath = "./" .. BUILD_DIR .. "/?.dll;./build-test/?.dll;"
             .. "./build-test-cuda/?.dll;" .. package.cpath

local paddle_core = require "paddle_core"
paddle_core.init()

require "paddle.tensor"
local paddle = require "paddle"

local DEVICE = os.getenv("MNIST_DEVICE") or "cpu"
local DEV_PLACE = paddle.device.set_device(DEVICE)
print("MNIST device: " .. paddle.device.get_device())

local DATA_DIR = os.getenv("MNIST_DATA_DIR") or "build-test/mnist-data"

local function be_u32(s, off)
  return s:byte(off) * 16777216 + s:byte(off + 1) * 65536
       + s:byte(off + 2) * 256 + s:byte(off + 3)
end

-- read IDX, return (num, rows, cols, payload) -- numbers all big-endian
local function read_idx(path, want_magic)
  local f = assert(io.open(path, "rb"), "cannot open " .. path)
  local all = f:read("*a")
  f:close()
  local magic = be_u32(all, 1)
  assert(magic == want_magic,
    ("%s: bad magic 0x%08x, want 0x%08x"):format(path, magic, want_magic))
  local num = be_u32(all, 5)
  if want_magic == 2051 then
    local rows = be_u32(all, 9)
    local cols = be_u32(all, 13)
    return num, rows, cols, string.sub(all, 17)
  end
  return num, nil, nil, string.sub(all, 9)
end

-- CPU place (all CPU; paddle_memory tracking is handled by scope, P5)
local CPU_PLACE = paddle_core.pd_place_new(paddle_core.PD_PLACE_CPU, 0)

-- build [N,1,28,28] FLOAT32 normalised images; the raw bytes come in as a whole block (60000*784
-- per-op is infeasible, from_host_bytes is the 2.12 data-pipeline base):
--   from_host_bytes(data, dims, dtype, place) → UINT8 tensor
--   cast → FLOAT32
--   scale(2/255, -1, 1):out = (2/255)*x - 1 = x/255*2 - 1(mnist.py)
local function make_images(rows, cols, payload)
  local u8 = paddle_core.from_host_bytes(
    payload, { math.floor(#payload / (rows * cols)), 1, rows, cols },
    paddle_core.PD_DTYPE_UINT8, CPU_PLACE)
  local f32 = paddle_core.pd_op_cast(u8, paddle_core.PD_DTYPE_FLOAT32)
  return paddle_core.pd_op_scale(f32, 2 / 255, -1, 1)
end

-- build [N] INT64 1-based labels (0-9 -> 1-10, C4)
local function make_labels(payload)
  local u8 = paddle_core.from_host_bytes(
    payload, { #payload }, paddle_core.PD_DTYPE_UINT8, CPU_PLACE)
  local i64 = paddle_core.pd_op_cast(u8, paddle_core.PD_DTYPE_INT64)
  local ones = paddle_core.pd_op_full(
    { #payload }, 1, paddle_core.PD_DTYPE_INT64, CPU_PLACE)
  return paddle_core.pd_op_add(i64, ones)
end

-- ---- data loading ------------------------------------------------
local tr_n, tr_rows, tr_cols, tr_img_payload =
  read_idx(DATA_DIR .. "/train-images-idx3-ubyte", 2051)
local _, _, _, tr_label_payload =
  read_idx(DATA_DIR .. "/train-labels-idx1-ubyte", 2049)
local te_n, te_rows, te_cols, te_img_payload =
  read_idx(DATA_DIR .. "/t10k-images-idx3-ubyte", 2051)
local _, _, _, te_label_payload =
  read_idx(DATA_DIR .. "/t10k-labels-idx1-ubyte", 2049)
assert(tr_rows == 28 and tr_cols == 28, "MNIST rows/cols must be 28")
assert(tr_n == 60000 and te_n == 10000, "MNIST sizes must be 60k/10k")

local tr_x = make_images(tr_rows, tr_cols, tr_img_payload)
local tr_y = make_labels(tr_label_payload)
local te_x = make_images(te_rows, te_cols, te_img_payload)
local te_y = make_labels(te_label_payload)

-- GPU route: data is built whole-block on CPU first (from_host_bytes' only safe channel),
-- then a one-shot :to(target device) (to returns as-is when already on the device).
if DEVICE ~= "cpu" then
  tr_x = tr_x:to(DEV_PLACE)
  tr_y = tr_y:to(DEV_PLACE)
  te_x = te_x:to(DEV_PLACE)
  te_y = te_y:to(DEV_PLACE)
  print("MNIST data moved to: " .. tostring(tr_x.place))
end

-- ---- model (LeNet style): 28->14->7 ---------------------------------
-- Conv2D weights carry their own gaussian (conv.lua); Linear weights are initialised explicitly
local nn = paddle.nn
local net = nn.Sequential{
  nn.Conv2D{ in_channels = 1, out_channels = 32, kernel_size = 3,
             padding = 1 },
  nn.ReLU(),
  nn.MaxPool2D{ kernel_size = 2 },
  nn.Conv2D{ in_channels = 32, out_channels = 64, kernel_size = 3,
             padding = 1 },
  nn.ReLU(),
  nn.MaxPool2D{ kernel_size = 2 },
  nn.Flatten(),
  nn.Linear{ in_features = 64 * 7 * 7, out_features = 128 },
  nn.ReLU(),
  nn.Linear{ in_features = 128, out_features = 10 },
}

-- Linear defaults Constant(0) -> explicit gaussian init (He style, same as conv).
-- see the file header "known gap". shape=[in,out], fan_in=shape[1].
-- must be done under no_grad: gaussian_inplace carries its own backward node
-- (gaussian_inplace_grad, ops.yaml:2564); under has_grad init it attaches the node to the
-- autograd graph, and a later training backward to the same param crashes (FatalError:
-- "TensorWrappers of GaussianInplaceGradNode do not exist",
-- backward.cc:215 -- proved 2026-10-27).
local old_g = paddle_core.has_grad()
paddle_core.set_has_grad(false)
for _, p in ipairs(net:parameters()) do
  local s = p:shape()
  if #s == 2 then
    local fan_in = s[1]
    paddle_core.pd_op_gaussian_inplace(p, 0.0, (2 / fan_in) ^ 0.5, 0)
  end
end
paddle_core.set_has_grad(old_g)

-- ---- training loop (2 epochs, batch=64, slicing along axis 0) -------------
local BATCH = 64
local EPOCHS = 2
local criterion = nn.CrossEntropyLoss{ reduction = "mean" }
local opt = paddle.optimizer.Adam{
  parameters = net:parameters(), learning_rate = 0.001,
}

-- slice's starts/ends are coordinates (not index semantics); Lua passes a 0-based interval
local function batch_of(t, start0, end0)
  return paddle_core.pd_op_slice(t, { 0 }, { start0 }, { end0 },
    { 1 }, {})
end

for epoch = 1, EPOCHS do
  local total_loss = 0
  local n_batches = 0
  local i0 = 0
  while i0 < tr_n do
    local i1 = math.min(i0 + BATCH, tr_n)
    local x = batch_of(tr_x, i0, i1)
    local y = batch_of(tr_y, i0, i1)
    local loss = criterion(net(x), y)
    total_loss = total_loss + loss:item()
    n_batches = n_batches + 1
    loss:backward()
    opt:step()
    opt:clear_grad()
    -- explicit GC (proved 2026-10-27): LuaJIT's default GC threshold does not reclaim the per-batch
    -- accumulated LuaTensor shells -> C side (autograd graph/phi tensors) piles up,
    -- 0xC0000005 after ~300 batches. Collect once every 100 batches (same mental model as Python
    -- gc.collect; probe 12: after explicit GC all 938 batches run to completion).
    if n_batches % 100 == 0 then collectgarbage("collect") end
    i0 = i1
  end
  print(("epoch %d  loss %.4f"):format(epoch, total_loss / n_batches))
end

-- ---- test-set accuracy ------------------------------------------------
-- argmax(logits, axis=-1) -> 1-based index (returns_index already +1),
-- compared directly with the 1-based label.
paddle_core.set_has_grad(false)
local correct = 0
local i0 = 0
while i0 < te_n do
  local i1 = math.min(i0 + BATCH, te_n)
  local x = batch_of(te_x, i0, i1)
  local y = batch_of(te_y, i0, i1)
  local logits = net(x)
  local pred = paddle_core.pd_op_argmax(
    logits, -1, 0, 0, paddle_core.PD_DTYPE_INT64)
  local eq = paddle_core.pd_op_equal(pred, y)
  local eqi = paddle_core.pd_op_cast(eq, paddle_core.PD_DTYPE_INT32)
  correct = correct + paddle_core.pd_op_sum(
    eqi, {}, paddle_core.PD_DTYPE_UNDEFINED, 0):item()
  i0 = i1
end
paddle_core.set_has_grad(true)

local acc = correct / te_n
print(("test accuracy %.4f (%d/%d)"):format(acc, correct, te_n))
assert(acc > 0.95,
  ("M1 acceptance FAILED: test accuracy %.4f <= 0.95"):format(acc))
print("MNIST M1 ACCEPT: test accuracy > 95%")