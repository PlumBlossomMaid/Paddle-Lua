-- busted port of tools/smoke/vision_mnist_smoke.lua.
-- paddle.vision.datasets.MNIST (M2 3.1.2), mirroring python
-- test/dataset/mnist_test.py + core facts: local .gz files (offline),
-- .gz -> core.gzip_inflate -> IDX big-endian parse, image [28,28] as
-- insight.Array (D26), label 1-based (C4; upstream 0..9), and byte
-- identity of the decompressed payload against the reference .ubyte.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()

local paddle = require "paddle"
require "insight"  -- array producer (soft dep, provided by the runner env)

local DATA = "build-test/mnist-data"

local function read_bin(p)
  local f = assert(io.open(p, "rb"))
  local d = f:read("*a")
  f:close()
  return d
end

describe("paddle.vision.datasets.MNIST", function()
  it("train split: len 60000 + byte-identical IDX payload", function()
    local train = paddle.vision.datasets.MNIST{
      mode = "train",
      image_path = DATA .. "/train-images-idx3-ubyte.gz",
      label_path = DATA .. "/train-labels-idx1-ubyte.gz",
    }
    assert(train:len() == 60000, "train len == 60000")
    -- raw payload through the same gzip path MNIST uses internally
    local img_payload = core.gzip_inflate(
      read_bin(DATA .. "/train-images-idx3-ubyte.gz"))
    local lab_payload = core.gzip_inflate(
      read_bin(DATA .. "/train-labels-idx1-ubyte.gz"))
    assert(img_payload == read_bin(DATA .. "/train-images-idx3-ubyte"),
           "train image full IDX byte-identical")
    assert(lab_payload == read_bin(DATA .. "/train-labels-idx1-ubyte"),
           "train label full IDX byte-identical")
    -- max raw label over the whole set (upstream 0..9; ours 1..10 via C4)
    local max_label = 0
    for i = 9, #lab_payload do      -- skip the 8-byte IDX header
      local v = lab_payload:byte(i)
      if v > max_label then max_label = v end
    end
    assert(max_label == 9, ("train max raw label == 9 (got %d)")
           :format(max_label))
  end)

  it("get(i): insight.Array [28,28] uint8 + 1-based labels", function()
    local train = paddle.vision.datasets.MNIST{
      mode = "train",
      image_path = DATA .. "/train-images-idx3-ubyte.gz",
      label_path = DATA .. "/train-labels-idx1-ubyte.gz",
    }
    local ref_lab = read_bin(DATA .. "/train-labels-idx1-ubyte")
    local x, y = train:get(1)
    assert(type(x) == "userdata", "get(1) x is userdata (insight.Array)")
    assert(x.shape[1] == 28 and x.shape[2] == 28, "x shape {28,28}")
    assert(x.nbytes == 784 * 1, "x holds 784 uint8 samples")
    assert(y == ref_lab:byte(9) + 1,
           ("train label[1] 1-based (got %d)"):format(y))
    for _, idx in ipairs{ 100, 30000, 60000 } do
      local xi, yi = train:get(idx)
      assert(xi.shape[1] == 28 and xi.shape[2] == 28,
             ("x[%d] shape"):format(idx))
      assert(yi == ref_lab:byte(8 + idx) + 1,
             ("label[%d] 1-based"):format(idx))
    end
  end)

  it("test split: len 10000 + 1-based labels", function()
    local test = paddle.vision.datasets.MNIST{
      mode = "test",
      image_path = DATA .. "/t10k-images-idx3-ubyte.gz",
      label_path = DATA .. "/t10k-labels-idx1-ubyte.gz",
    }
    assert(test:len() == 10000, "test len == 10000")
    local ref_test_lab = read_bin(DATA .. "/t10k-labels-idx1-ubyte")
    for _, idx in ipairs{ 1, 5000, 10000 } do
      local _, yj = test:get(idx)
      assert(yj == ref_test_lab:byte(8 + idx) + 1,
             ("test label[%d] 1-based"):format(idx))
    end
  end)

  it("a bad mode raises a clear error", function()
    local ok, err = pcall(function()
      return paddle.vision.datasets.MNIST{ mode = "val" }
    end)
    assert(not ok, "bad mode raises")
    assert(tostring(err):find("mode", 1, true) ~= nil,
           "error mentions mode")
  end)
end)
