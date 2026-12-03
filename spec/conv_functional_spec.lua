-- busted port of tools/smoke/conv_functional_smoke.lua.
-- paddle.nn.functional.conv2d (+ F.pad reflect), mirroring the assertion
-- LOGIC of the Python functional conv tests (test/legacy_test/
-- test_conv2d_op.py + test/test_functional_conv.py): fixed small inputs ->
-- hand-computed output -> numeric compare 1e-5. Upstream blueprint:
-- python/paddle/nn/functional/conv.py:716 (conv2d), :83
-- (_update_padding_nd), :259 (bias reshape+add), :856 (groups).

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
assert(paddle.nn ~= nil and paddle.nn.functional ~= nil,
       "paddle.nn.functional exported")
local F = paddle.nn.functional

local function close(a, b, msg)
  assert(math.abs(a - b) <= 1e-5,
         ("%s (expected %s, got %s)"):format(msg, b, a))
end

-- element reads go through :item(i) (no hand-written f32 decoding)
local function elems(t)
  local out = {}
  for i = 1, t:numel() do out[i] = t:item(i) end
  return out
end

-- 1-D arange -> given shape
local function iota(lo, hi, shape)
  local v = paddle.arange{ lo, hi, 1, "float32" }
  return core.pd_op_reshape(v, shape)
end

local function shape4(t)
  local s = t:shape()
  return s[1], s[2], s[3], s[4]
end

describe("paddle.nn.functional.conv2d", function()
  it("no padding, no bias: hand-computed 3x3 iota * ones(2x2)", function()
    local x = iota(1, 10, { 1, 1, 3, 3 })
    local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }
    local y = F.conv2d(x, w)
    local n, c, h, wd = shape4(y)
    assert(n == 1 and c == 1 and h == 2 and wd == 2,
           "conv2d no-pad output [1,1,2,2]")
    local v = elems(y)
    close(v[1], 12.0, "no-pad out[1,1]=1+2+4+5")
    close(v[2], 16.0, "no-pad out[1,2]=2+3+5+6")
    close(v[3], 24.0, "no-pad out[2,1]=4+5+7+8")
    close(v[4], 28.0, "no-pad out[2,2]=5+6+8+9")
  end)

  it("padding=1: corners and edges hand-computed", function()
    local x = iota(1, 10, { 1, 1, 3, 3 })
    local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }
    local y2 = F.conv2d{ x, w, padding = 1 }
    local n2, c2, h2, w2 = shape4(y2)
    assert(n2 == 1 and c2 == 1 and h2 == 4 and w2 == 4,
           "padding=1 output [1,1,4,4]")
    local v2 = elems(y2)
    close(v2[1], 1.0, "pad=1 corner = x[1,1]")
    close(v2[2], 3.0, "pad=1 top row [1,2] = 1+2")
    close(v2[6], 12.0, "pad=1 center [2,1] = 1+2+4+5")
  end)

  it("bias [M] is reshaped to [1,M,1,1] then added (conv.py:259)", function()
    local x = iota(1, 10, { 1, 1, 3, 3 })
    local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }
    local b = paddle.full{ { 1 }, 100.0 }
    local y3 = F.conv2d{ x, w, bias = b }
    close(elems(y3)[1], 112.0, "bias adds 100 to the corner")
    close(elems(y3)[4], 128.0, "bias adds 100 to the last window")
  end)

  it("stride=2 on a 4x4 of ones -> 2x2, four ones per window", function()
    local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }
    local x4 = paddle.full{ { 1, 1, 4, 4 }, 1.0 }
    local y4 = F.conv2d{ x4, w, stride = 2 }
    local _, _, h4, w4 = shape4(y4)
    assert(h4 == 2 and w4 == 2, "stride=2 output [1,1,2,2]")
    for i, e in ipairs(elems(y4)) do
      close(e, 4.0, ("stride=2 window %d sums 4 ones"):format(i))
    end
  end)

  it('padding="SAME" keeps the input size; a bad string errors', function()
    local x = iota(1, 10, { 1, 1, 3, 3 })
    local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }
    local y5 = F.conv2d{ x, w, padding = "SAME" }
    local _, _, h5, w5 = shape4(y5)
    assert(h5 == 3 and w5 == 3, "padding=SAME keeps 3x3 (stride 1)")
    close(elems(y5)[5], 28.0, "SAME center = 5+6+8+9")
    assert(not pcall(F.conv2d, { x, w, padding = "BAD" }),
           "padding='BAD' errors (conv.py:88)")
  end)

  it("dilation=2 on a 5x5 of ones -> 3x3", function()
    local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }
    local x6 = paddle.full{ { 1, 1, 5, 5 }, 1.0 }
    local y6 = F.conv2d{ x6, w, dilation = 2 }
    local _, _, h6, w6 = shape4(y6)
    assert(h6 == 3 and w6 == 3, "dilation=2 output [1,1,3,3]")
    close(elems(y6)[1], 4.0, "dilation=2 window sums 4 ones")
  end)

  it("groups=2 convolves each channel independently + divisibility gates",
     function()
    -- x: ch1 = 1..4, ch2 = 5..8 (2x2 spatial); w = [2,1,1,1] all ones
    local xg = iota(1, 9, { 1, 2, 2, 2 })
    local wg = paddle.full{ { 2, 1, 1, 1 }, 1.0 }
    local yg = F.conv2d{ xg, wg, groups = 2 }
    local _, cg, hg, wg2 = shape4(yg)
    assert(cg == 2 and hg == 2 and wg2 == 2, "groups=2 output [1,2,2,2]")
    local vg = elems(yg)
    close(vg[1], 1.0, "groups=2 channel 1 keeps x ch1")
    close(vg[4], 4.0, "groups=2 channel 1 last = 4")
    close(vg[5], 5.0, "groups=2 channel 2 first = 5")
    close(vg[8], 8.0, "groups=2 channel 2 last = 8")
    local x1 = iota(1, 10, { 1, 1, 3, 3 })
    assert(not pcall(F.conv2d, { x1, wg, groups = 2 }),
           "in_channels not divisible by groups errors")
    assert(not pcall(F.conv2d, { xg, paddle.full{ { 3, 1, 1, 1 }, 1.0 },
                                  groups = 2 }),
           "num_filters not divisible by groups errors")
  end)

  it('data_format="NHWC" matches NCHW when C=1; a bad format errors',
     function()
    local x = iota(1, 10, { 1, 1, 3, 3 })
    local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }
    local x8 = core.pd_op_reshape(x, { 1, 3, 3, 1 })
    local y8 = F.conv2d{ x8, w, data_format = "NHWC" }
    local n8, h8, w8, c8 = shape4(y8)
    assert(n8 == 1 and h8 == 2 and w8 == 2 and c8 == 1,
           "NHWC output [1,2,2,1]")
    local v8 = elems(y8)
    close(v8[1], 12.0, "NHWC corner equals NCHW corner (C=1)")
    close(v8[4], 28.0, "NHWC last equals NCHW last (C=1)")
    assert(not pcall(F.conv2d, { x, w, data_format = "NCHWX" }),
           "bad data_format errors")
  end)

  it("nn.Conv2D forward == functional.conv2d (same pd_op_conv2d)", function()
    local x = iota(1, 10, { 1, 1, 3, 3 })
    local layer = paddle.nn.Conv2D{ in_channels = 1, out_channels = 1,
                                    kernel_size = 3, padding = 1 }
    layer.weight:copy_from(paddle.full{ { 1, 1, 3, 3 }, 0.5 })
    layer.bias:copy_from(paddle.full{ { 1 }, 0.25 })
    local yl = layer(x)
    local yf = F.conv2d{ x, layer.weight, layer.bias, padding = 1 }
    local vl, vf = elems(yl), elems(yf)
    assert(#vl == #vf, "layer/functional same output size")
    local maxd = 0
    for i = 1, #vl do
      local d = math.abs(vl[i] - vf[i])
      if d > maxd then maxd = d end
    end
    assert(maxd < 1e-6, "nn.Conv2D forward == functional.conv2d")
  end)

  it("F.pad reflect/constant (common.py:2303-2325) + gates", function()
    local xp = iota(1, 10, { 1, 1, 3, 3 })
    local yr = F.pad{ xp, { 1, 1, 1, 1 }, "reflect" }
    local _, _, hr, wr = shape4(yr)
    assert(hr == 5 and wr == 5, "pad reflect output [1,1,5,5]")
    close(elems(yr)[1], 5.0, "reflect corner = x[2,2]")
    close(elems(yr)[2], 4.0, "reflect top row [1,2] = x[2,1]")
    local yc = F.pad{ xp, { 1, 1, 1, 1 } }  -- mode defaults to constant
    close(elems(yc)[1], 0.0, "constant corner = 0")
    close(elems(yc)[7], 1.0, "constant: first original element at [1,2]")
    assert(not pcall(F.pad, { xp, { 4, 2, 3 } }),
           "pad with wrong length errors")
    assert(not pcall(F.pad, { xp, { 1, 1, 1, 1 }, "BADMODE" }),
           "pad bad mode errors")
  end)
end)
