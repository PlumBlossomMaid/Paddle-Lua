-- tools/smoke/conv_functional_smoke.lua -- paddle.nn.functional.conv2d
-- Mirrors the assertion LOGIC of the Python functional conv tests
-- (test/legacy_test/test_conv2d_op.py + test/test_functional_conv.py):
-- fixed small inputs → hand-computed output → numeric compare 1e-5.
-- 用户纪律 2026-10-25: Python 有的测试 Lua 必须有同样逻辑。
--
-- Covered: no-pad / pad=1 / bias / stride=2 / "SAME" / dilation /
-- groups=2 / "NHWC" / layer equivalence / error paths.
-- Upstream blueprint: python/paddle/nn/functional/conv.py:716 (conv2d),
--   :83 (_update_padding_nd), :259 (bias reshape+add), :856 (groups).
--
-- Run (from the repo root, identical env to nn_linear_smoke):
--   PATH=<paddle runtime dll dirs>;$PATH luajit tools/smoke/conv_functional_smoke.lua
-- Lua 5.1 / LuaJIT compatible; matches the 5.1 subset (C3).

package.cpath = "./build-test/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
assert(paddle.nn ~= nil and paddle.nn.functional ~= nil,
       "paddle.nn.functional exported")
local F = paddle.nn.functional

local F32 = core.PD_DTYPE_FLOAT32
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)

local ntests = 0
local function check(cond, msg)
  ntests = ntests + 1
  if not cond then
    error(("assertion #%d failed: %s"):format(ntests, msg), 2)
  end
end

local function close(a, b, msg)
  ntests = ntests + 1
  if math.abs(a - b) > 1e-5 then
    error(("assertion #%d failed: %s (expected %s, got %s)")
      :format(ntests, msg, b, a), 2)
  end
end

-- 元素读取走 :item(i)(nn_functional_smoke 同款,免手写 f32 解码)
local function elems(t)
  local out = {}
  for i = 1, t:numel() do out[i] = t:item(i) end
  return out
end

-- 1-D arange → 指定 shape(避开未落地的 paddle.to_tensor)
local function iota(lo, hi, shape)
  local v = paddle.arange{ lo, hi, 1, "float32" }
  return core.pd_op_reshape(v, shape)
end

local function shape4(t)
  local s = t:shape()
  return s[1], s[2], s[3], s[4]
end

-- ---- 1: no padding, no bias: 3x3 iota * ones(2x2) ---------------------
-- 手算(逐窗口求和): 12 / 16 / 24 / 28(conv.py:759 公式 stride1 pad0)
local x = iota(1, 10, { 1, 1, 3, 3 })
local w = paddle.full{ { 1, 1, 2, 2 }, 1.0 }
local y = F.conv2d(x, w)
local n, c, h, wd = shape4(y)
check(n == 1 and c == 1 and h == 2 and wd == 2,
      "conv2d no-pad output [1,1,2,2]")
local v = elems(y)
close(v[1], 12.0, "no-pad out[1,1]=1+2+4+5")
close(v[2], 16.0, "no-pad out[1,2]=2+3+5+6")
close(v[3], 24.0, "no-pad out[2,1]=4+5+7+8")
close(v[4], 28.0, "no-pad out[2,2]=5+6+8+9")

-- ---- 2: padding=1(int) → 4x4,角/边手算 ------------------------------
local y2 = F.conv2d{ x, w, padding = 1 }
local n2, c2, h2, w2 = shape4(y2)
check(n2 == 1 and c2 == 1 and h2 == 4 and w2 == 4,
      "padding=1 output [1,1,4,4]")
local v2 = elems(y2)
close(v2[1], 1.0, "pad=1 corner = x[1,1]")
close(v2[2], 3.0, "pad=1 top row [1,2] = 1+2")
close(v2[6], 12.0, "pad=1 center [2,1] = 1+2+4+5")

-- ---- 3: bias [M] → reshape 成 [1,M,1,1] 后 add(conv.py:259) ----------
local b = paddle.full{ { 1 }, 100.0 }
local y3 = F.conv2d{ x, w, bias = b }
close(elems(y3)[1], 112.0, "bias adds 100 to the corner")
close(elems(y3)[4], 128.0, "bias adds 100 to the last window")

-- ---- 4: stride=2 on 4x4 ones → 2x2,每窗口 4 个 1 ---------------------
local x4 = paddle.full{ { 1, 1, 4, 4 }, 1.0 }
local y4 = F.conv2d{ x4, w, stride = 2 }
local _, _, h4, w4 = shape4(y4)
check(h4 == 2 and w4 == 2, "stride=2 output [1,1,2,2]")
for i, e in ipairs(elems(y4)) do
  close(e, 4.0, ("stride=2 window %d sums 4 ones"):format(i))
end

-- ---- 5: padding="SAME"(stride 1)→ 输出与输入同尺寸 -------------------
local y5 = F.conv2d{ x, w, padding = "SAME" }
local _, _, h5, w5 = shape4(y5)
check(h5 == 3 and w5 == 3, "padding=SAME keeps 3x3 (stride 1)")
close(elems(y5)[5], 28.0, "SAME center = 5+6+8+9")
local ok_bad = pcall(F.conv2d, { x, w, padding = "BAD" })
check(not ok_bad, "padding='BAD' errors (conv.py:88)")

-- ---- 6: dilation=2 on 5x5 ones → 3x3,每窗口仍 4 个 1 ------------------
local x6 = paddle.full{ { 1, 1, 5, 5 }, 1.0 }
local y6 = F.conv2d{ x6, w, dilation = 2 }
local _, _, h6, w6 = shape4(y6)
check(h6 == 3 and w6 == 3, "dilation=2 output [1,1,3,3]")
close(elems(y6)[1], 4.0, "dilation=2 window sums 4 ones")

-- ---- 7: groups=2(每通道独立卷积,conv.py:856 整除校验) --------------
-- x: ch1 = 1..4, ch2 = 5..8 (2x2 空间);w = [2,1,1,1] 全 1
local xg = iota(1, 9, { 1, 2, 2, 2 })
local wg = paddle.full{ { 2, 1, 1, 1 }, 1.0 }
local yg = F.conv2d{ xg, wg, groups = 2 }
local _, cg, hg, wg2 = shape4(yg)
check(cg == 2 and hg == 2 and wg2 == 2, "groups=2 output [1,2,2,2]")
local vg = elems(yg)
close(vg[1], 1.0, "groups=2 channel 1 keeps x ch1")
close(vg[4], 4.0, "groups=2 channel 1 last = 4")
close(vg[5], 5.0, "groups=2 channel 2 first = 5")
close(vg[8], 8.0, "groups=2 channel 2 last = 8")
local ok_grp = pcall(F.conv2d, { x, wg, groups = 2 })
check(not ok_grp, "in_channels not divisible by groups errors")
local ok_grp2 = pcall(F.conv2d, { xg, paddle.full{ { 3, 1, 1, 1 }, 1.0 },
                                  groups = 2 })
check(not ok_grp2, "num_filters not divisible by groups errors")

-- ---- 8: data_format="NHWC"(C=1 时等价 NCHW)---------------------------
local x8 = core.pd_op_reshape(x, { 1, 3, 3, 1 })
local y8 = F.conv2d{ x8, w, data_format = "NHWC" }
local n8, h8, w8, c8 = shape4(y8)
check(n8 == 1 and h8 == 2 and w8 == 2 and c8 == 1,
      "NHWC output [1,2,2,1]")
local v8 = elems(y8)
close(v8[1], 12.0, "NHWC corner equals NCHW corner (C=1)")
close(v8[4], 28.0, "NHWC last equals NCHW last (C=1)")
local ok_df = pcall(F.conv2d, { x, w, data_format = "NCHWX" })
check(not ok_df, "bad data_format errors")

-- ---- 9: 层类等价性(nn.Conv2D 走同一 pd_op_conv2d)--------------------
local layer = paddle.nn.Conv2D{ in_channels = 1, out_channels = 1,
                                kernel_size = 3, padding = 1 }
layer.weight:copy_from(paddle.full{ { 1, 1, 3, 3 }, 0.5 })
layer.bias:copy_from(paddle.full{ { 1 }, 0.25 })
local yl = layer(x)                                   -- 层类路径
local yf = F.conv2d{ x, layer.weight, layer.bias, padding = 1 }
local vl, vf = elems(yl), elems(yf)
check(#vl == #vf, "layer/functional same output size")
local maxd = 0
for i = 1, #vl do
  local d = math.abs(vl[i] - vf[i])
  if d > maxd then maxd = d end
end
check(maxd < 1e-6, "nn.Conv2D forward == functional.conv2d")

-- ---- 10: F.pad reflect / constant(SSIM 前置,common.py:2303-2325) -----
-- reflect 语义(F.pad(mode="reflect")):边界不复制,1..9 的 3x3 左/上各
-- 补 1 后 out[1,1] = x[2,2] = 5;constant 同位置 = 0。
local xp = iota(1, 10, { 1, 1, 3, 3 })
local yr = F.pad{ xp, { 1, 1, 1, 1 }, "reflect" }
local _, _, hr, wr = shape4(yr)
check(hr == 5 and wr == 5, "pad reflect output [1,1,5,5]")
close(elems(yr)[1], 5.0, "reflect corner = x[2,2]")
close(elems(yr)[2], 4.0, "reflect top row [1,2] = x[2,1]")
local yc = F.pad{ xp, { 1, 1, 1, 1 } }          -- mode 默认 constant
close(elems(yc)[1], 0.0, "constant corner = 0")
close(elems(yc)[7], 1.0, "constant: first original element at [1,2]")
local ok_pad = pcall(F.pad, { xp, { 1, 2, 3 } })
check(not ok_pad, "pad with wrong length errors")
local ok_pad2 = pcall(F.pad, { xp, { 1, 1, 1, 1 }, "BADMODE" })
check(not ok_pad2, "pad bad mode errors")

print(("CONV_FUNCTIONAL_SMOKE PASS: %d assertions"):format(ntests))
