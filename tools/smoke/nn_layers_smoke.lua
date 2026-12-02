-- tools/smoke/nn_layers_smoke.lua -- M1 2.9.4: paddle.nn layer classes batch
-- (MNIST acceptance path). Mirrors Python test_* assertion logic: fixed inputs/weights ->
-- hand-computed expectations -> rtol numeric comparison. Layer forward goes through functional (verified in 2.9.3)
-- or calls paddle_core directly; this file verifies the LAYER-SHELL correctness: constructor params landing,
-- param registration, forward-forwarding semantics (incl. 1-based conversion, data_format passthrough).
--
-- Covered:
--   Conv2D (numeric: fixed-weight hand-computed conv + bias reshape->add)
--   ReLU / MaxPool2D / Flatten / Dropout / BatchNorm2D / Embedding /
--   CrossEntropyLoss (numeric: hand-computed softmax cross-entropy)
--   argrule gate: bad type / unknown key / conflicting params raise
--
-- NOTE: pd_op_arange's sol binding requires three LuaTensors (start/end/step,
-- gen_ops_a.cc:305); passing plain numbers in a smoke is a 0xC0000005 -- non-constant tensors are
-- always built via pd_op_concat (gen_ops_c.cc:254)/pd_op_stack joining full-built ones.
--
-- Run (from the repo root, same env as nn_linear_smoke):
--   PATH=<paddle runtime dll dirs>;$PATH luajit tools/smoke/nn_layers_smoke.lua

package.cpath = "./build-test/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local nn = paddle.nn

local F32 = core.PD_DTYPE_FLOAT32
local I64 = core.PD_DTYPE_INT64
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
  local err = math.abs(a - b) / math.max(1.0, math.abs(b))
  if not (err < 1e-5) then
    error(("assertion #%d failed: %s (got %.7g, want %.7g, rel %.2e)"
      ):format(ntests, msg, a, b, err), 2)
  end
end

local function item(t, i)
  return t:item(i or 1)
end

-- fixed-value N-dim tensor (1-based shape table)
local function ctensor(shape, v, dtype)
  return core.pd_op_full(shape, v, dtype or F32, CPU)
end

local function shape_of(t)
  return t:shape()
end

-- non-constant 1-D tensor: per-element full + concat (arange needs LuaTensors, unusable)
local function cvec(vals, dtype)
  local parts = {}
  for _, v in ipairs(vals) do
    parts[#parts + 1] = core.pd_op_full({1}, v, dtype or F32, CPU)
  end
  if #parts == 1 then return parts[1] end
  return core.pd_op_concat(parts, 0)
end

-- ---------------------------------------------------------------------
-- 1: Conv2D construction + param registration
-- ---------------------------------------------------------------------
check(nn.Conv2D ~= nil and nn.ReLU ~= nil and nn.MaxPool2D ~= nil
  and nn.Flatten ~= nil and nn.Dropout ~= nil and nn.BatchNorm2D ~= nil
  and nn.CrossEntropyLoss ~= nil and nn.Embedding ~= nil,
  "all 8 layer classes exported")

local conv = nn.Conv2D{ 1, 1, 2 }  -- in=1,out=1,kernel=2
local wsh = conv.weight:shape()
check(wsh[1] == 1 and wsh[2] == 1 and wsh[3] == 2 and wsh[4] == 2,
  "Conv2D weight shape [1,1,2,2]")
check(conv.bias ~= nil and conv.bias:shape()[1] == 1, "Conv2D bias [1]")
check(conv.weight:stop_gradient() == false, "Conv2D weight trainable")
-- state_dict key names match Python
local sd = conv:state_dict()
check(sd["weight"] ~= nil and sd["bias"] ~= nil, "Conv2D state_dict keys")

-- ---------------------------------------------------------------------
-- 2: Conv2D numeric -- fixed weights, hand-computed conv
--   x = all-1 [1,1,3,3]; W = all-1 [1,1,2,2]; bias = 1.0; kernel=2, stride=1,
--   padding=0 -> output [1,1,2,2], each element = sum(W)(4) + bias(1) = 5
-- ---------------------------------------------------------------------
conv:set_state_dict{
  weight = ctensor({1, 1, 2, 2}, 1.0),
  bias = ctensor({1}, 1.0),
}
local x2 = ctensor({1, 1, 3, 3}, 1.0)
local y2 = conv(x2)
local osh = shape_of(y2)
check(osh[1] == 1 and osh[2] == 1 and osh[3] == 2 and osh[4] == 2,
  "Conv2D output shape [1,1,2,2]")
close(item(y2, 1), 5.0, "conv sum(W)=4 + bias=1 -> 5")
close(item(y2, 4), 5.0, "conv last element also 5")

-- SAME padding goes through padding_algorithm
local conv_s = nn.Conv2D{ 1, 1, 2, padding = "SAME" }
check(conv_s ~= nil, "Conv2D padding='SAME' accepted")
local y_s = conv_s(ctensor({1, 1, 3, 3}, 1.0))
check(shape_of(y_s)[3] == 3 and shape_of(y_s)[4] == 3,
  "Conv2D SAME keeps spatial size")

-- ---------------------------------------------------------------------
-- 3: ReLU -- max(x,0) (forward forwards to functional.relu)
-- ---------------------------------------------------------------------
local relu = nn.ReLU{}
local y = relu(ctensor({3}, -2.0))
close(item(y, 1), 0.0, "ReLU(-2) == 0")
local y = relu(ctensor({3}, 3.0))
close(item(y, 1), 3.0, "ReLU(3) == 3")

-- ---------------------------------------------------------------------
-- 4: MaxPool2D -- fixed 4x4, kernel=2 stride=2 -> max over each 2x2 window
--   [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]] → [[6,8],[14,16]]
-- ---------------------------------------------------------------------
local mp = nn.MaxPool2D{ kernel_size = 2, stride = 2 }
local xm = core.pd_op_reshape(cvec{
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
}, { 1, 1, 4, 4 })
local ym = mp(xm)
local msh = shape_of(ym)
check(msh[1] == 1 and msh[2] == 1 and msh[3] == 2 and msh[4] == 2,
  "MaxPool2D output [1,1,2,2]")
close(item(ym, 1), 6.0, "max of [1,2;5,6] == 6")
close(item(ym, 2), 8.0, "max of [3,4;7,8] == 8")
close(item(ym, 3), 14.0, "max of [9,10;13,14] == 14")
close(item(ym, 4), 16.0, "max of [11,12;15,16] == 16")

-- ---------------------------------------------------------------------
-- 5: Flatten -- default (start_axis=2 1-based) flattens [N, C, H, W] -> [N, C*H*W]
--   (1-based from dim 2 = C++ 0-based 1, same as Python Flatten() default)
-- ---------------------------------------------------------------------
local fl = nn.Flatten{}
local yf = fl(ctensor({2, 3, 4, 5}, 0.0))
local fsh = shape_of(yf)
check(fsh[1] == 2 and fsh[2] == 60, "Flatten [2,3,4,5] -> [2,60]")

-- ---------------------------------------------------------------------
-- 6: Dropout -- eval identity; training upscale semantics (0 or x/(1-p))
-- ---------------------------------------------------------------------
local dp = nn.Dropout{ p = 0.5 }
dp:eval()
local yd = dp(ctensor({4}, 2.0))
close(item(yd, 1), 2.0, "Dropout eval keeps input")
close(item(yd, 4), 2.0, "Dropout eval keeps input (last)")
dp:train()
local yt = dp(ctensor({4}, 2.0))
local tsh = shape_of(yt)
check(tsh[1] == 4, "Dropout train keeps shape")
-- upscale_in_train:out ∈ {0, x/(1-p)} = {0, 4}
for i = 1, 4 do
  local v = item(yt, i)
  check(v == 0.0 or math.abs(v - 4.0) < 1e-6,
    ("Dropout train value %g in {0,4}"):format(v))
end

-- ---------------------------------------------------------------------
-- 7: BatchNorm2D -- eval uses running stats: x=1, mean=0, var=1, weight=1,
--   bias=0 → out = 1/sqrt(1+eps) ≈ 0.999995
-- ---------------------------------------------------------------------
local bn = nn.BatchNorm2D{ num_features = 2 }
bn:set_state_dict{
  weight = ctensor({2}, 1.0),
  bias = ctensor({2}, 0.0),
  _mean = ctensor({2}, 0.0),
  _variance = ctensor({2}, 1.0),
}
bn:eval()
local yb = bn(ctensor({1, 2, 2, 2}, 1.0))
close(item(yb, 1), 1.0 / math.sqrt(1.0 + 1e-5),
  "BatchNorm2D eval x=1 -> 1/sqrt(1+eps)")

-- ---------------------------------------------------------------------
-- 8: Embedding -- table lookup; x is index semantics, 1-based input ids (C ABI -1)
--   weight rows 0..2 = [0.1,0.2]/[1.1,1.2]/[2.1,2.2]; x=[1,2] (1-based)
--   -> rows 0, 1 -> [[0.1,0.2],[1.1,1.2]]
-- ---------------------------------------------------------------------
local emb = nn.Embedding{ num_embeddings = 3, embedding_dim = 2 }
local wrows = {}
for _, rowvals in ipairs({ {0.1, 0.2}, {1.1, 1.2}, {2.1, 2.2} }) do
  wrows[#wrows + 1] = core.pd_op_reshape(cvec(rowvals), { 1, 2 })
end
emb:set_state_dict{
  weight = core.pd_op_concat(wrows, 0),
}
local xe = core.pd_op_reshape(cvec({1, 2}, I64), { 2 })
local ye = emb(xe)
close(item(ye, 1), 0.1, "embed id1 -> row0[0]=0.1")
close(item(ye, 2), 0.2, "embed id1 -> row0[1]=0.2")
close(item(ye, 3), 1.1, "embed id2 -> row1[0]=1.1")
close(item(ye, 4), 1.2, "embed id2 -> row1[1]=1.2")

-- ---------------------------------------------------------------------
-- 9: CrossEntropyLoss -- logits [1,3] = [1,2,3], label=2 (1-based class 2)
--   loss = logsumexp(logits) - logit[label-1] = ln(e+e^2+e^3) - 2
-- ---------------------------------------------------------------------
local ce = nn.CrossEntropyLoss{}
local xl = core.pd_op_reshape(cvec{1.0, 2.0, 3.0}, { 1, 3 })
local lb = ctensor({1}, 2.0, I64)  -- 1-based class 2
local yl = ce(xl, lb)
local ls = math.log(math.exp(1.0) + math.exp(2.0) + math.exp(3.0)) - 2.0
close(item(yl, 1), ls, "CrossEntropyLoss logsumexp - logit2")

-- ---------------------------------------------------------------------
-- 10: argrule gate -- bad type / unknown key / conflicting params raise
-- ---------------------------------------------------------------------
local okk, err = pcall(function() nn.Conv2D{ 1, 1, 2, groups = "x" } end)
check(not okk, "Conv2D groups='x' must raise")
local okk, err = pcall(function() nn.Conv2D{ 1, 1, 2, bogus = 1 } end)
check(not okk, "Conv2D unknown key must raise")
local okk, err = pcall(function() nn.BatchNorm2D{ 2, data_format = "BAD" } end)
check(not okk, "BatchNorm2D data_format='BAD' must raise")
local okk, err = pcall(function() nn.MaxPool2D{ kernel_size = "x" } end)
check(not okk, "MaxPool2D kernel_size='x' must raise")
local okk, err = pcall(function() nn.Flatten{ start_axis = "x" } end)
check(not okk, "Flatten start_axis='x' must raise")
-- p is validated in F.dropout (common.py:1404): not at construction, errors at forward
local dpbad = nn.Dropout{ p = -0.5 }
local okk, err = pcall(function() dpbad(ctensor({4}, 1.0)) end)
check(not okk, "Dropout p=-0.5 forward must raise")
-- reduction is validated in F.cross_entropy (loss.py:3196): not at construction, errors at forward
local cebad = nn.CrossEntropyLoss{ reduction = "avg" }
local okk, err = pcall(function() cebad(ctensor({1, 3}, 1.0),
                                        ctensor({1}, 1.0, I64)) end)
check(not okk, "CrossEntropyLoss reduction='avg' forward must raise")

-- ---------------------------------------------------------------------
-- 11: pooling layer classes (2.9.4.2) -- the layer shell forwards to functional (numerics verified in 2.9.3.3
--   ); this section verifies constructor params landing + forwarding semantics. Mirrors Python test_pool2d
--   fixed-value hand computation (same expectations as the NN_FUNCTIONAL_SMOKE pooling section).
-- ---------------------------------------------------------------------
-- exports complete
check(nn.AvgPool1D ~= nil and nn.AvgPool2D ~= nil and nn.AvgPool3D ~= nil
  and nn.MaxPool1D ~= nil and nn.MaxPool3D ~= nil
  and nn.AdaptiveAvgPool1D ~= nil and nn.AdaptiveAvgPool2D ~= nil
  and nn.AdaptiveAvgPool3D ~= nil and nn.AdaptiveMaxPool1D ~= nil
  and nn.AdaptiveMaxPool2D ~= nil and nn.AdaptiveMaxPool3D ~= nil,
  "all 11 pooling layer classes exported")

-- AvgPool1D: all-1 [1,1,4] k2 s2 -> [1,1,2] all 1
local ap1 = nn.AvgPool1D{ kernel_size = 2, stride = 2 }
local y = ap1(ctensor({1, 1, 4}, 1.0))
local sh = shape_of(y)
check(sh[1] == 1 and sh[2] == 1 and sh[3] == 2, "AvgPool1D k2 s2 -> [1,1,2]")
check(math.abs(item(y, 1) - 1.0) < 1e-6, "AvgPool1D all-1 -> all-1")

-- AvgPool2D: all-1 [1,1,4,4] k2 s2 -> [1,1,2,2] all 1; divisor_override=2 -> 2
local ap2 = nn.AvgPool2D{ kernel_size = 2, stride = 2 }
local y = ap2(ctensor({1, 1, 4, 4}, 1.0))
local sh = shape_of(y)
check(sh[3] == 2 and sh[4] == 2, "AvgPool2D k2 s2 -> [1,1,2,2]")
check(math.abs(item(y, 1) - 1.0) < 1e-6, "AvgPool2D all-1 -> all-1")
local ap2d = nn.AvgPool2D{ kernel_size = 2, stride = 2, divisor_override = 2 }
local y = ap2d(ctensor({1, 1, 4, 4}, 1.0))
check(math.abs(item(y, 1) - 2.0) < 1e-6,
  "AvgPool2D divisor_override=2 -> 2 (pooling.py:407)")

-- AvgPool3D: all-1 [1,1,2,2,2] k2 -> [1,1,1,1,1] all 1
local ap3 = nn.AvgPool3D{ kernel_size = 2 }
local y = ap3(ctensor({1, 1, 2, 2, 2}, 1.0))
local sh = shape_of(y)
check(sh[3] == 1 and sh[4] == 1 and sh[5] == 1, "AvgPool3D k2 -> [1,1,1,1,1]")
check(math.abs(item(y, 1) - 1.0) < 1e-6, "AvgPool3D all-1 -> all-1")

-- MaxPool1D: all-4 [1,1,4] k2 s2 -> [1,1,2] all 4
local mp1 = nn.MaxPool1D{ kernel_size = 2, stride = 2 }
local y = mp1(ctensor({1, 1, 4}, 4.0))
check(shape_of(y)[3] == 2 and math.abs(item(y, 1) - 4.0) < 1e-6,
  "MaxPool1D all-4 k2 s2 -> [1,1,2] all-4")

-- MaxPool3D: all-5 [1,1,2,2,2] k2 -> [1,1,1,1,1] all 5
local mp3 = nn.MaxPool3D{ kernel_size = 2 }
local y = mp3(ctensor({1, 1, 2, 2, 2}, 5.0))
local sh = shape_of(y)
check(sh[3] == 1 and sh[4] == 1 and sh[5] == 1, "MaxPool3D k2 -> [1,1,1,1,1]")
check(math.abs(item(y, 1) - 5.0) < 1e-6, "MaxPool3D all-5 -> all-5")

-- AdaptiveAvgPool1D/2D/3D: all 1 -> target shape all 1
local aa1 = nn.AdaptiveAvgPool1D{ output_size = 2 }
local y = aa1(ctensor({1, 1, 4}, 1.0))
check(shape_of(y)[3] == 2, "AdaptiveAvgPool1D os=2 -> L=2")
local aa2 = nn.AdaptiveAvgPool2D{ output_size = 2 }
local y = aa2(ctensor({1, 1, 4, 4}, 1.0))
local sh = shape_of(y)
check(sh[3] == 2 and sh[4] == 2, "AdaptiveAvgPool2D os=2 -> [1,1,2,2]")
local aa3 = nn.AdaptiveAvgPool3D{ output_size = 2 }
local y = aa3(ctensor({1, 1, 4, 4, 4}, 1.0))
local sh = shape_of(y)
check(sh[3] == 2 and sh[4] == 2 and sh[5] == 2,
  "AdaptiveAvgPool3D os=2 -> [1,1,2,2,2]")

-- AdaptiveMaxPool1D/2D/3D: all 5 -> target shape all 5; return_mask dual outputs
local am1 = nn.AdaptiveMaxPool1D{ output_size = 2 }
local y = am1(ctensor({1, 1, 4}, 5.0))
check(shape_of(y)[3] == 2 and math.abs(item(y, 1) - 5.0) < 1e-6,
  "AdaptiveMaxPool1D os=2 all-5")
local am2 = nn.AdaptiveMaxPool2D{ output_size = 2 }
local y = am2(ctensor({1, 1, 4, 4}, 5.0))
local sh = shape_of(y)
check(sh[3] == 2 and sh[4] == 2, "AdaptiveMaxPool2D os=2 -> [1,1,2,2]")
local am3 = nn.AdaptiveMaxPool3D{ output_size = 2, return_mask = true }
local y, m = am3(ctensor({1, 1, 4, 4, 4}, 5.0))
local sh = shape_of(y)
check(sh[3] == 2 and sh[4] == 2 and sh[5] == 2,
  "AdaptiveMaxPool3D os=2 return_mask -> [1,1,2,2,2]")
check(m ~= nil and shape_of(m)[3] == 2, "AdaptiveMaxPool3D mask output")

-- pooling layer-class argrule gate
local okk, err = pcall(function() nn.AvgPool1D{ kernel_size = "x" } end)
check(not okk, "AvgPool1D kernel_size='x' must raise")
local okk, err = pcall(function() nn.MaxPool3D{ kernel_size = 2, bogus = 1 } end)
check(not okk, "MaxPool3D unknown key must raise")
local okk, err = pcall(function() nn.AdaptiveAvgPool2D{ output_size = "x" } end)
check(not okk, "AdaptiveAvgPool2D output_size='x' must raise")

-- ---------------------------------------------------------------------
-- 12: 2.9.4.2b remaining layer classes -- Conv variant numerics (fixed-value hand computation) + construction registration +
--    norm/activation/loss/Dropout2D/3D exports and gates. Mirrors Python test_conv,
--    test_norm, test_loss logic; pooling/norm numerics already verified in functional,
--    the layer classes only verify shell forwarding + construction landing.
-- ---------------------------------------------------------------------
check(nn.Conv1D ~= nil and nn.Conv3D ~= nil and nn.Conv1DTranspose ~= nil
  and nn.Conv2DTranspose ~= nil and nn.Conv3DTranspose ~= nil,
  "all 5 conv variants exported")

-- Conv1D: all-1 [1,1,4], W all-1 [1,1,2], bias=0, k2 s1 -> [1,1,3] all 2
local c1 = nn.Conv1D{ in_channels = 1, out_channels = 1, kernel_size = 2 }
c1:set_state_dict{ weight = ctensor({1, 1, 2}, 1.0),
                   bias = ctensor({1}, 0.0) }
local y = c1(ctensor({1, 1, 4}, 1.0))
local sh = shape_of(y)
check(sh[1] == 1 and sh[2] == 1 and sh[3] == 3,
  "Conv1D k2 s1 -> [1,1,3]")
close(item(y, 1), 2.0, "Conv1D sum(W)=2 (NCL conv2d simulation chain)")

-- Conv3D: all-1 [1,1,2,2,2], W all-1 [1,1,2,2,2], bias=0, k2 -> [1,1,1,1,1] = 8
local c3 = nn.Conv3D{ in_channels = 1, out_channels = 1, kernel_size = 2 }
c3:set_state_dict{ weight = ctensor({1, 1, 2, 2, 2}, 1.0),
                   bias = ctensor({1}, 0.0) }
local y = c3(ctensor({1, 1, 2, 2, 2}, 1.0))
local sh = shape_of(y)
check(sh[1] == 1 and sh[2] == 1 and sh[5] == 1,
  "Conv3D k2 -> [1,1,1,1,1]")
close(item(y, 1), 8.0, "Conv3D sum(W)=8")

-- Conv2DTranspose: all-1 [1,1,2,2], W all-1 [1,1,2,2], bias=0, k2 s1 p0
-- -> output [1,1,3,3], center weight = 4 (overlap all-1)
local ct = nn.Conv2DTranspose{ in_channels = 1, out_channels = 1,
                               kernel_size = 2 }
ct:set_state_dict{ weight = ctensor({1, 1, 2, 2}, 1.0),
                   bias = ctensor({1}, 0.0) }
local y = ct(ctensor({1, 1, 2, 2}, 1.0))
local sh = shape_of(y)
check(sh[3] == 3 and sh[4] == 3, "Conv2DTranspose k2 -> [1,1,3,3]")
close(item(y, 5), 4.0, "Conv2DTranspose center overlaps 4")

-- LayerNorm: all-2 [1,4], normalized_shape 4 -> all 0 after normalisation
local ln = nn.LayerNorm{ normalized_shape = 4 }
local y = ln(ctensor({1, 4}, 2.0))
close(item(y, 1), 0.0, "LayerNorm all-2 -> 0")
close(item(y, 4), 0.0, "LayerNorm last -> 0")

-- GroupNorm: all-2 [1,4], num_groups=2 -> normalise within each group -> all 0
local gn = nn.GroupNorm{ num_groups = 2, num_channels = 4 }
local y = gn(ctensor({1, 4}, 2.0))
close(item(y, 1), 0.0, "GroupNorm g2 all-2 -> 0")
close(item(y, 4), 0.0, "GroupNorm last -> 0")

-- BatchNorm1D/3D: eval uses running stats, same logic as BatchNorm2D
local bn1 = nn.BatchNorm1D{ num_features = 2 }
bn1:set_state_dict{ weight = ctensor({2}, 1.0), bias = ctensor({2}, 0.0),
                    _mean = ctensor({2}, 0.0),
                    _variance = ctensor({2}, 1.0) }
bn1:eval()
local y = bn1(ctensor({1, 2, 4}, 1.0))
close(item(y, 1), 1.0 / math.sqrt(1.0 + 1e-5), "BatchNorm1D eval x=1")
local bn3 = nn.BatchNorm3D{ num_features = 2 }
bn3:set_state_dict{ weight = ctensor({2}, 1.0), bias = ctensor({2}, 0.0),
                    _mean = ctensor({2}, 0.0),
                    _variance = ctensor({2}, 1.0) }
bn3:eval()
local y = bn3(ctensor({1, 2, 2, 2, 2}, 1.0))
close(item(y, 1), 1.0 / math.sqrt(1.0 + 1e-5), "BatchNorm3D eval x=1")

-- activation layer classes batch: constant-formula verification (same expectations as NN_FUNCTIONAL_SMOKE)
close(item(nn.LeakyReLU{ negative_slope = 0.01 }(
  ctensor({2}, -2.0)), 1), -0.02, "LeakyReLU(-2) = -0.02")
close(item(nn.Hardswish{}(ctensor({2}, 1.0)), 1), 1.0 * (1.0 + 3.0) / 6.0,
  "Hardswish(1) = x(x+3)/6")
close(item(nn.Sigmoid{}(ctensor({2}, 0.0)), 1), 0.5, "Sigmoid(0) = 0.5")
close(item(nn.Softplus{}(ctensor({2}, 10.0)), 1), 10.0,
  "Softplus(10) ~ x (threshold 20)")
local sm = nn.Softmax{ axis = -1 }
local y = sm(ctensor({1, 3}, 1.0))
close(item(y, 1), math.exp(1.0) / (3.0 * math.exp(1.0)),
  "Softmax all-equal -> 1/3")

-- loss layer classes: numerics mirror the already-verified functional logic
local mse = nn.MSELoss{}
close(item(mse(ctensor({2}, 2.0), ctensor({2}, 1.0)), 1), 1.0,
  "MSELoss(2,1) mean = 1")
local l1 = nn.L1Loss{}
close(item(l1(ctensor({2}, 2.0), ctensor({2}, 1.0)), 1), 1.0,
  "L1Loss(2,1) mean = 1")
local sml = nn.SmoothL1Loss{}
close(item(sml(ctensor({2}, 0.5), ctensor({2}, 0.0)), 1), 0.125,
  "SmoothL1Loss(|0.5|<1) = 0.5*0.25")
local bce = nn.BCELoss{}
close(item(bce(ctensor({2}, 0.5), ctensor({2}, 1.0)), 1), -math.log(0.5),
  "BCELoss(0.5,1) = -log0.5")
local bcewl = nn.BCEWithLogitsLoss{}
close(item(bcewl(ctensor({2}, 0.0), ctensor({2}, 1.0)), 1), math.log(2.0),
  "BCEWithLogits(0,1) = ln2")

-- Dropout2D/3D: eval identity, construction gate
local d2 = nn.Dropout2D{ p = 0.5 }
d2:eval()
local y = d2(ctensor({1, 1, 2, 2}, 3.0))
close(item(y, 1), 3.0, "Dropout2D eval keeps input")
local d3 = nn.Dropout3D{ p = 0.5 }
d3:eval()
local y = d3(ctensor({1, 1, 2, 2, 2}, 3.0))
close(item(y, 1), 3.0, "Dropout3D eval keeps input")
local okk, err = pcall(function() nn.Dropout2D{ p = 0.5,
                                                 data_format = "BAD" } end)
check(not okk, "Dropout2D data_format='BAD' must raise")

-- 2.9.4.2b construction gate (bad types)
local okk, err = pcall(function() nn.Conv1D{ 1, 1, 2, groups = "x" } end)
check(not okk, "Conv1D groups='x' must raise")
local okk, err = pcall(function() nn.GroupNorm{ groups = 1 } end)
check(not okk, "GroupNorm missing num_channels must raise")

print(("NN_LAYERS_SMOKE PASS (%d assertions)"):format(ntests))
