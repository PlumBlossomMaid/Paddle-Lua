-- busted port of tools/smoke/vision_transforms_smoke.lua.
-- paddle.vision.transforms (M2 3.1.3), mirroring upstream numerics
-- (transforms.py + functional_cv2.py):
--   ToTensor  uint8 -> float32 /255 (functional_cv2.py:27-57); 2D ->
--             [H,W,1]; CHW transpose(2,0,1)
--   Normalize (x-mean)/std, scalar mean/std expanded to [v,v,v]
--             (transforms.py:913-917), CHW mean reshape(-1,1,1) / HWC
--             (1,1,-1) (functional_cv2.py:682-714)
--   Resize    int short-edge match, tuple (h,w); nearest floor(dx*scale)
--             / bilinear (dx+0.5)*scale-0.5 4-neighbour (resize.cpp)
--   Compose   applies in order; the uint8 chain must stay float32
--   RandomHorizontalFlip / RandomCrop shape + determinism contracts
--   FashionMNIST subclass overrides FILES/NAME only (mnist.py:333-340)

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()

local paddle = require "paddle"
local T = paddle.vision.transforms
local insight = require "insight"

local DATA = "build-test/mnist-data"

local function close_to(a, b, eps)
  return math.abs(a - b) <= (eps or 1e-5)
end

-- LuaJIT has no string.unpack: decode little-endian f32 by hand
local function f32_at(s, idx)
  local b1, b2, b3, b4 = s:byte(idx, idx + 3)
  local bits = b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
  local sign = bits >= 2147483648 and 1 or 0
  local exp = math.floor(bits / 8388608) % 256
  local mant = bits % 8388608
  if exp == 0 then return 0.0 end
  if exp == 255 then return math.huge end
  local v = (1 + mant / 8388608) * 2 ^ (exp - 127)
  return sign == 1 and -v or v
end

describe("paddle.vision.transforms", function()
  it("ToTensor: uint8 [H,W] -> [1,H,W] float32, values /255", function()
    -- mirror functional_cv2.py:27-57: 2x3 uint8
    local arr = insight.from_dlpack({ 2, 3 }, "u1",
      string.char(0, 255, 17, 128, 64, 200))
    local t = T.ToTensor{}(arr)
    assert(t:ndim() == 3, "ToTensor 2D -> 3D")
    local shp = t:shape()
    assert(shp[1] == 1 and shp[2] == 2 and shp[3] == 3,
           ("ToTensor shape {1,2,3} (got %d,%d,%d)")
             :format(shp[1], shp[2], shp[3]))
    local hb = t:to_host_bytes()
    assert(close_to(f32_at(hb, 1 + 1 * 4), 1.0, 1e-6),
           "ToTensor [1,1] == 1.0 (255/255)")
    assert(close_to(f32_at(hb, 1 + 4 * 4), 64 / 255, 1e-6),
           ("ToTensor [2,2] == 64/255 (got %s)")
             :format(f32_at(hb, 1 + 4 * 4)))
    local shp_hwc = T.ToTensor{ data_format = "HWC" }(arr):shape()
    assert(shp_hwc[1] == 2 and shp_hwc[2] == 3 and shp_hwc[3] == 1,
           "ToTensor HWC keeps (2,3,1)")
  end)

  it("Normalize: scalar expansion + channel broadcast (CHW and HWC)", function()
    local x3 = insight.Array{ 0.5, 0.25, 0.75 }:reshape{ 3, 1, 1 }
    local n = T.Normalize{ mean = 0.5, std = 0.5 }(x3)
    -- Array:get(idx) is the raw 0-based flat accessor (insight_lua.cpp:685)
    assert(close_to(n:get(0), 0.0, 1e-9),
           "Normalize ch1 (0.5-0.5)/0.5 == 0")
    assert(close_to(n:get(1), -0.5, 1e-9),
           "Normalize ch2 (0.25-0.5)/0.5 == -0.5")
    assert(close_to(n:get(2), 0.5, 1e-9),
           "Normalize ch3 (0.75-0.5)/0.5 == 0.5")
    -- HWC path: mean broadcast over (1,1,3)
    local xhwc = insight.Array{ 0.1, 0.2, 0.3 }:reshape{ 1, 1, 3 }
    local nh = T.Normalize{ mean = { 0.0, 0.1, 0.2 }, std = 1.0,
                            data_format = "HWC" }(xhwc)
    -- 1e-6 not 1e-9: mean/std are float32 (functional_cv2.py:699-704)
    assert(close_to(nh:get(0), 0.1, 1e-6), "Normalize HWC ch1 == 0.1")
    assert(close_to(nh:get(1), 0.1, 1e-6), "Normalize HWC ch2 == 0.1")
    assert(close_to(nh:get(2), 0.1, 1e-6), "Normalize HWC ch3 == 0.1")
  end)

  it("Resize: nearest + bilinear hand-computed + the float32 path", function()
    -- 2x2 grayscale: [[0,255],[128,64]] -> 4x4 nearest (scale=2)
    local src2 = string.char(0, 255, 128, 64)
    local r_n = core.image_resize(src2, 2, 2, 1, core.PD_DTYPE_UINT8,
                                  4, 4, 0)
    assert(#r_n == 16, "image_resize nearest output size 4x4")
    assert(r_n:byte(1) == 0 and r_n:byte(2) == 0,
           "resize nearest row1 col1-2")
    assert(r_n:byte(3) == 255 and r_n:byte(4) == 255,
           "resize nearest row1 col3-4")
    assert(r_n:byte(9) == 128 and r_n:byte(15) == 64,
           "resize nearest row3/row4")
    -- 2x2 -> 3x3 bilinear: center = mean of the four corners = 111.75
    -- -> round(111.75+0.5)=112
    local r_b = core.image_resize(src2, 2, 2, 1, core.PD_DTYPE_UINT8,
                                   3, 3, 1)
    assert(#r_b == 9, "image_resize bilinear output size 3x3")
    assert(r_b:byte(5) == 112,
           ("resize bilinear center == 112 (got %d)"):format(r_b:byte(5)))
    -- Float32 path: 1x2 [1.5,-2.0] -> 2x3 nearest keeps exact values
    local r_f = core.image_resize(string.char(0, 0, 192, 63, 0, 0, 0, 192),
                                  1, 2, 1, core.PD_DTYPE_FLOAT32, 2, 3, 0)
    assert(#r_f == 24, "image_resize float32 output size 2x3")
    local function rf(row, col)
      return f32_at(r_f, 1 + (row * 3 + col) * 4)
    end
    assert(close_to(rf(0, 0), 1.5, 1e-6), "resize f32 nearest v==1.5")
    assert(close_to(rf(1, 2), -2.0, 1e-6), "resize f32 nearest v==-2.0")
  end)

  it("transform-level Resize: tuple + int short-edge match", function()
    local arr28 = insight.Array{ { 0, 255, 17 }, { 128, 64, 200 } }
      :to(insight.uint8)
    local rs = T.Resize{ size = { 4, 6 }, interpolation = "nearest" }(arr28)
    assert(rs.shape[1] == 4 and rs.shape[2] == 6,
           "Resize transform output shape")
    assert(rs.dtype == insight.uint8, "Resize transform keeps dtype")
    local rs2 = T.Resize{ size = 4, interpolation = "nearest" }(arr28)
    assert(rs2.shape[1] == 4 and rs2.shape[2] == 6,
           "Resize int short-edge match (2x3, h<w -> oh=4, ow=6)")
  end)

  it("Compose applies in order (array -> array -> tensor)", function()
    local pipe = T.Compose{ transforms = {
      T.Normalize{ mean = { 0.5 }, std = { 0.5 } },
      T.ToTensor{},
    } }
    -- 1x1x1 float [[1.0]] -> normalize (1-0.5)/0.5 = 1.0 -> ToTensor
    -- (not uint8: no /255) -> single-element Tensor == 1.0
    local one = insight.Array{ 1.0 }:reshape{ 1, 1, 1 }
    local out = pipe(one)
    assert(out:ndim() == 3, "Compose output is a tensor (boundary)")
    assert(out:numel() == 1, "Compose keeps single element")
    assert(close_to(out:item(), 1.0, 1e-6),
           ("Compose normalize+tensor [[1.0]] == 1.0 (got %s)")
             :format(out:item()))
    -- Regression (3.4.3): a TRUE uint8 chain must NOT promote to
    -- float64; ToTensor output dtype must be FLOAT32 (upstream casts
    -- mean/std to float32, functional_cv2.py:699-704)
    local pipe_u8 = T.Compose{ transforms = {
      T.Normalize{ mean = { 127.5 }, std = { 127.5 } },
      T.ToTensor{},
    } }
    local u8one = insight.from_dlpack({ 1, 1, 1 }, "u1", string.char(255))
    local out_u8 = pipe_u8(u8one)
    assert(out_u8:dtype() == core.PD_DTYPE_FLOAT32,
           ("Compose uint8 chain dtype FLOAT32 (got %s)")
             :format(tostring(out_u8:dtype())))
    assert(close_to(out_u8:item(), 1.0, 1e-6),
           ("Compose uint8 (255-127.5)/127.5 == 1.0 (got %s)")
             :format(out_u8:item()))
  end)

  it("RandomHorizontalFlip: prob=1 always flips, prob=0 never", function()
    local img231 = insight.from_dlpack({ 1, 3, 1 }, "u1",
                                       string.char(1, 2, 3))
    local fl1 = T.RandomHorizontalFlip{ prob = 1 }(img231)
    assert(fl1:get(0) == 3 and fl1:get(1) == 2 and fl1:get(2) == 1,
           ("RandomHorizontalFlip prob=1 flips W (got %d %d %d)")
             :format(fl1:get(0), fl1:get(1), fl1:get(2)))
    local fl0 = T.RandomHorizontalFlip{ prob = 0 }(img231)
    assert(fl0:get(0) == 1 and fl0:get(2) == 3,
           "RandomHorizontalFlip prob=0 keeps")
    assert(not pcall(function() T.RandomHorizontalFlip{ prob = 1.5 } end),
           "RandomHorizontalFlip prob>1 raises")
  end)

  it("RandomCrop: shape contract + padded value range + mode gate", function()
    -- no pad, exact size: identity shape
    local rc0 = T.RandomCrop{ size = 3 }(insight.from_dlpack(
      { 3, 4, 1 }, "u1",
      string.char(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))
    assert(rc0.shape[1] == 3 and rc0.shape[2] == 3 and rc0.shape[3] == 1,
           ("RandomCrop size==h keeps shape (got %d %d)")
             :format(rc0.shape[1], rc0.shape[2]))
    -- pad=1 on a 2x3 -> 4x5 padded, crop 2x3 back
    local rc1 = T.RandomCrop{ size = { 2, 3 }, padding = 1 }(
      insight.from_dlpack({ 2, 3, 1 }, "u1", string.char(1, 2, 3, 4, 5, 6)))
    assert(rc1.shape[1] == 2 and rc1.shape[2] == 3,
           ("RandomCrop pad+crop output shape (got %d %d)")
             :format(rc1.shape[1], rc1.shape[2])
    )
    local vals_ok = true
    for k = 0, 5 do
      local v = rc1:get(k)
      if v < 0 or v > 6 then vals_ok = false end
    end
    assert(vals_ok, "RandomCrop crop values within padded range")
    assert(not pcall(function()
      T.RandomCrop{ size = 2, padding_mode = "reflect" }
    end), "RandomCrop reflect padding_mode raises (constant-only v1)")
  end)

  it("FashionMNIST: subclass overrides FILES/NAME, parse path inherited", function()
    local F = paddle.vision.datasets.FashionMNIST
    assert(F.NAME == "fashion-mnist", "FashionMNIST.NAME == fashion-mnist")
    assert(F.URL_PREFIX == "https://dataset.bj.bcebos.com/fashion_mnist/",
           "FashionMNIST URL prefix matches mnist.py:333-340")
    assert(F.FILES.train.image.md5 == "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
           "FashionMNIST train image md5 matches mnist.py:336")
    assert(F.FILES.test.image.md5 == "bef4ecab320f06d8554ea6380940ec79",
           "FashionMNIST test image md5 matches mnist.py:333-334")
    -- the parse path is identical to MNIST (IDX): feed the local .gz files
    local fds = F{
      image_path = DATA .. "/train-images-idx3-ubyte.gz",
      label_path = DATA .. "/train-labels-idx1-ubyte.gz",
    }
    assert(fds:len() == 60000, "FashionMNIST train len == 60000")
    local fx, fy = fds:get(1)
    assert(type(fx) == "userdata", "FashionMNIST get(1) returns Array")
    assert(fx.shape[1] == 28 and fx.shape[2] == 28,
           "FashionMNIST image 28x28")
    assert(fy >= 1 and fy <= 10, "FashionMNIST label 1..10 (C4)")
    assert(fx.dtype == insight.uint8,
           "FashionMNIST image uint8 (pil mirror)")
    local ok, err = pcall(function() return F{ mode = "val" } end)
    assert(not ok, "FashionMNIST bad mode raises")
    assert(tostring(err):find("mode", 1, true) ~= nil,
           "inherited bad-mode guard mentions mode")
  end)
end)
