-- busted port of tools/smoke/vision_cifar_smoke.lua.
-- paddle.vision.datasets.Cifar10 (M2 3.4), mirroring python
-- test/dataset/cifar10_test.py semantics + byte-level spot checks against
-- the raw archive: 50000 train / 10000 test, x is insight.Array [32,32,3]
-- uint8 HWC (upstream pil backend reshape+transpose), label 1-based (C4),
-- and the HWC origin pixel against the archive's CHW planes (1024 apart).
-- The archive resolves to the repo-local copy (build-test/cifar-data,
-- same file the smoke used via PADDLE_LUA_DATASET_HOME) so the suite
-- stays offline; the env override wins when set.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath
-- lua-pickle (the CIFAR archive is py2 pickle)
package.path = "E:/code/lua-pickle/src/?.lua;E:/code/lua-pickle/src/?/init.lua;"
  .. package.path

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"
local pickle = require "pickle"
local ins = require "insight"

-- PADDLE_LUA_DATASET_HOME override (mirrors the dataset module), else the
-- repo-local copy (the smoke's data cache), else the default cache dir
local TAR
local ds_home = os.getenv("PADDLE_LUA_DATASET_HOME")
if ds_home and ds_home ~= "" then
  TAR = ds_home .. "/cifar/cifar-10-python.tar.gz"
else
  TAR = "build-test/cifar-data/cifar/cifar-10-python.tar.gz"
end

-- ground truth: pickle-decoded data_batch_1 row 0 (3072 bytes, CHW layout).
-- Cached: the archive inflate + pickle decode is expensive; two its use it.
local RAW_CACHE
local function raw_row0()
  if RAW_CACHE then return RAW_CACHE[1], RAW_CACHE[2] end
  local function parse_tar_members(blob, want)
    local out, pos, n = {}, 1, #blob
    while pos + 512 <= n do
      local hdr = blob:sub(pos, pos + 511)
      local name = hdr:match("^(.-)%z")
      if not name or name == "" then break end
      local size_str = hdr:sub(125, 136):match("^(.-)%z")
      local size = 0
      if size_str then
        for i = 1, #size_str do
          local c = size_str:byte(i)
          if c >= 48 and c <= 55 then size = size * 8 + (c - 48) end
        end
      end
      local tf = hdr:sub(157, 157)
      if (tf == "0" or tf == " " or tf == "\0")
        and name:find(want, 1, true) then
        out[#out + 1] = { name = name,
                          data = blob:sub(pos + 512, pos + 512 + size - 1) }
      end
      pos = pos + 512 + math.floor((size + 511) / 512) * 512
    end
    return out
  end
  local f = assert(io.open(TAR, "rb"))
  local gz = f:read("*a")
  f:close()
  local tar = core.gzip_inflate(gz)
  local batch1 = parse_tar_members(tar, "data_batch_1")[1]
  local obj = pickle.loads(batch1.data)
  local data_arr, labels = nil, nil
  for k, v in pairs(obj) do
    if type(k) == "table" and k.__pd_kind == "bytes" then
      if k.data == "data" then data_arr = v end
      if k.data == "labels" then labels = v end
    end
  end
  RAW_CACHE = { ins.to_dlpack(data_arr):bytes(), labels }
  return RAW_CACHE[1], RAW_CACHE[2]
end

-- pure 5.1 subset f32 LE decode (no string.unpack)
local function f32_from_le(b, off)
  local b1, b2, b3, b4 = b:byte(off), b:byte(off + 1),
                          b:byte(off + 2), b:byte(off + 3)
  local bits = b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
  local sign = (bits >= 0x80000000) and -1.0 or 1.0
  local exp = math.floor((bits % 0x80000000) / 0x800000)
  local mant = bits % 0x800000
  if exp == 0 then
    return sign * (mant / 0x800000) * 2 ^ -126
  elseif exp == 255 then
    return sign * (mant == 0 and math.huge or 0 / 0)
  end
  return sign * (1 + mant / 0x800000) * 2 ^ (exp - 127)
end

describe("paddle.vision.datasets.Cifar10", function()
  it("splits: 50000 train / 10000 test", function()
    local test = paddle.vision.datasets.Cifar10{ data_file = TAR,
                                                 mode = "test" }
    assert(test:len() == 10000,
           ("test len == 10000 (got %d)"):format(test:len()))
    local train = paddle.vision.datasets.Cifar10{ data_file = TAR,
                                                  mode = "train" }
    assert(train:len() == 50000,
           ("train len == 50000 (got %d)"):format(train:len()))
  end)

  it("get(i): insight.Array [32,32,3] uint8 HWC + 1-based label", function()
    local train = paddle.vision.datasets.Cifar10{ data_file = TAR,
                                                  mode = "train" }
    local x, y = train:get(1)
    assert(type(x) == "userdata", "get(1) x is userdata (insight.Array)")
    assert(x.shape[1] == 32 and x.shape[2] == 32 and x.shape[3] == 3,
           ("x shape == {32,32,3} (got {%d,%d,%d})")
             :format(x.shape[1], x.shape[2], x.shape[3]))
    assert(x.nbytes == 32 * 32 * 3, "x holds 3072 uint8 samples (HWC)")
    assert(y >= 1 and y <= 10, ("label 1-based (got %d)"):format(y))
  end)

  it("spot pixels match the raw archive (CHW -> HWC permute)", function()
    local train = paddle.vision.datasets.Cifar10{ data_file = TAR,
                                                  mode = "train" }
    local raw_all, labels = raw_row0()
    assert(#raw_all == 10000 * 3072, "data_batch_1 has 10000*3072 bytes")
    local x1, y1 = train:get(1)
    -- HWC origin pixel = (raw[0], raw[1024], raw[2048]); Array:get is
    -- the 0-based flat accessor
    assert(x1:get(0) == raw_all:byte(1), "HWC origin R == archive raw[0]")
    assert(x1:get(1) == raw_all:byte(1025),
           "HWC origin G == archive raw[1024]")
    assert(x1:get(2) == raw_all:byte(2049),
           "HWC origin B == archive raw[2048]")
    -- label parity (archive labels 0-based; ours 1-based)
    assert(y1 == labels[1] + 1,
           ("label[1] parity (got %d, archive %d)"):format(y1, labels[1]))
  end)

  it("ToTensor folds a Cifar image to a float32 CHW /255 tensor", function()
    local train = paddle.vision.datasets.Cifar10{ data_file = TAR,
                                                  mode = "train" }
    local raw_all = raw_row0()
    local xd = train:get(1)
    local t = paddle.vision.transforms.ToTensor{}(xd)
    assert(type(t) == "userdata" and t:ndim() == 3,
           "ToTensor on Cifar image -> 3-D tensor")
    assert(t:shape()[1] == 3 and t:shape()[2] == 32 and t:shape()[3] == 32,
           "tensor shape == {3,32,32}")
    -- tensor[1][1][1] (R at origin, CHW) == raw byte 1 / 255
    local expected_first = raw_all:byte(1) / 255.0
    local first_f32 = f32_from_le(t:to_host_bytes(), 1)
    assert(math.abs(first_f32 - expected_first) < 1e-6,
           ("ToTensor /255 R == %.4f (got %.4f)")
             :format(expected_first, first_f32))
  end)

  it("a bad mode raises a clear error", function()
    local okm, errm = pcall(function()
      return paddle.vision.datasets.Cifar10{ data_file = TAR, mode = "val" }
    end)
    assert(not okm, "bad mode raises")
    assert(tostring(errm):find("mode", 1, true) ~= nil,
           "error mentions mode")
  end)
end)
