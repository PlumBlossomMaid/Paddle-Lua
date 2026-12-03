-- busted port of tools/smoke/nn_functional_smoke.lua.
-- paddle.nn.functional activation batch (M1 2.9.3) + the second activation
-- batch + pooling (2.9.3.3) + normalisation + losses (2.9.3.4), mirroring
-- the assertion LOGIC of Python test_activation_op.py / test_pool2d_op.py /
-- test_layer_norm / test_batch_norm (input -> formula -> rtol=1e-5).
-- Constant inputs keep the expectations hand-computable while still
-- exercising the real formula.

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

local F32 = core.PD_DTYPE_FLOAT32
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)

local function close(a, b, msg)
  local err = math.abs(a - b) / math.max(1.0, math.abs(b))
  assert(err < 1e-5,
         ("%s (got %.7g, want %.7g, rel %.2e)"):format(msg, a, b, err))
end

local function cvec(n, v)
  return core.pd_op_full({n}, v, F32, CPU)
end

local function ctensor(shape, v)
  return core.pd_op_full(shape, v, F32, CPU)
end

local function item(t, i)
  return t:item(i or 1)
end

local function all_equals(t, v)
  for i = 1, t:numel() do
    if math.abs(item(t, i) - v) > 1e-6 then return false end
  end
  return true
end

-- Abramowitz-Stegun 7.1.26, |err| < 1.5e-7
local function erf(x)
  local t = 1.0 / (1.0 + 0.3275911 * math.abs(x))
  local poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                  - 0.284496736) * t + 0.254829592) * t
  local e = 1.0 - poly * math.exp(-x * x)
  if x < 0 then return -e end
  return e
end

describe("paddle.nn.functional activations", function()
  it("relu / leaky_relu", function()
    -- relu -- max(x, 0) (TestRelu)
    close(item(F.relu{ cvec(3, -2.0) }, 1), 0.0, "relu(-2) == 0")
    close(item(F.relu{ cvec(3, -2.0) }, 2), 0.0, "relu(-2) == 0 (2nd)")
    close(item(F.relu{ x = cvec(3, 3.0) }, 1), 3.0, "relu(3) == 3")
    -- leaky_relu -- x>=0 ? x : negative_slope*x (Python default 0.01)
    close(item(F.leaky_relu{ x = cvec(3, 2.0) }, 1), 2.0, "leaky_relu(2) == 2")
    close(item(F.leaky_relu{ x = cvec(3, -2.0) }, 1), -0.02,
          "leaky_relu(-2, 0.01) == -0.02")
    close(item(F.leaky_relu{ x = cvec(3, -2.0), negative_slope = 0.5 }, 1),
          -1.0, "leaky_relu(-2, 0.5) == -1")
  end)

  it("silu / sigmoid / tanh", function()
    -- silu(2) = 2*sigmoid(2)
    close(item(F.silu{ cvec(3, 2.0) }, 1), 2.0 / (1.0 + math.exp(-2.0)),
          "silu(2) == 2*sigmoid(2)")
    close(item(F.sigmoid{ cvec(3, 0.0) }, 1), 0.5, "sigmoid(0) == 0.5")
    close(item(F.sigmoid{ cvec(3, 1.0) }, 1), 1.0 / (1.0 + math.exp(-1.0)),
          "sigmoid(1) == 1/(1+e^-1)")
    close(item(F.tanh{ cvec(3, 0.0) }, 1), 0.0, "tanh(0) == 0")
    close(item(F.tanh{ cvec(3, 1.0) }, 1), math.tanh(1.0), "tanh(1)")
  end)

  it("gelu exact and approximate", function()
    -- 0.5*x*(1+erf(x/sqrt(2))), approximate=false (yaml default)
    close(item(F.gelu{ cvec(3, 1.0) }, 1),
          0.5 * (1.0 + erf(1.0 / math.sqrt(2.0))), "gelu(1) exact")
    local y = F.gelu{ x = cvec(3, 1.0), approximate = true }
    local t = math.tanh(math.sqrt(2.0 / math.pi) * (1.0 + 0.044715 * 1.0))
    close(item(y, 1), 0.5 * 1.0 * (1.0 + t), "gelu(1) approximate")
  end)

  it("softmax / log_softmax / softplus", function()
    -- softmax over the default last axis; a constant vec -> 1/3
    close(item(F.softmax{ cvec(3, 1.0) }, 1), 1.0 / 3.0,
          "softmax const == 1/3")
    close(item(F.softmax{ cvec(3, 1.0) }, 2), 1.0 / 3.0,
          "softmax const == 1/3 (2nd)")
    close(item(F.log_softmax{ cvec(3, 1.0) }, 1), math.log(1.0 / 3.0),
          "log_softmax const == log(1/3)")
    -- softplus(0) = ln(2); beta=2 at x=1
    close(item(F.softplus{ cvec(3, 0.0) }, 1), math.log(2.0),
          "softplus(0) == ln2")
    close(item(F.softplus{ x = cvec(3, 1.0), beta = 2.0 }, 1),
          0.5 * math.log(1.0 + math.exp(2.0)), "softplus(1,beta=2)")
  end)

  it("clamped / piecewise activations", function()
    -- hardswish -- x*min(max(x+3,0),6)/6
    close(item(F.hardswish{ cvec(3, 3.0) }, 1), 3.0, "hardswish(3) == 3")
    close(item(F.hardswish{ cvec(3, -10.0) }, 1), 0.0, "hardswish(-10) == 0")
    close(item(F.hardswish{ cvec(3, -1.0) }, 1), -1.0 / 3.0,
          "hardswish(-1) == -1/3")
    -- elu -- x>0 ? x : alpha*(e^x - 1)
    close(item(F.elu{ cvec(3, 2.0) }, 1), 2.0, "elu(2) == 2")
    close(item(F.elu{ cvec(3, -1.0) }, 1), math.exp(-1.0) - 1.0,
          "elu(-1) == e^-1 - 1")
    close(item(F.elu{ x = cvec(3, -1.0), alpha = 0.5 }, 1),
          0.5 * (math.exp(-1.0) - 1.0), "elu(-1,alpha=0.5)")
    -- celu -- max(0,x) + min(0, alpha*(e^(x/alpha)-1))
    close(item(F.celu{ cvec(3, 2.0) }, 1), 2.0, "celu(2) == 2")
    close(item(F.celu{ cvec(3, 0.5) }, 1), 0.5, "celu(0.5) == 0.5 (x>0)")
    close(item(F.celu{ x = cvec(3, -0.5), alpha = 0.5 }, 1),
          0.5 * (math.exp(-1.0) - 1.0), "celu(-0.5,alpha=0.5)")
    -- relu6 -- min(max(x,0),6)
    close(item(F.relu6{ cvec(3, 2.0) }, 1), 2.0, "relu6(2) == 2")
    close(item(F.relu6{ cvec(3, 8.0) }, 1), 6.0, "relu6(8) == 6")
    close(item(F.relu6{ cvec(3, -1.0) }, 1), 0.0, "relu6(-1) == 0")
    -- hardtanh -- clamp to [min,max] (defaults -1, 1)
    close(item(F.hardtanh{ cvec(3, 0.5) }, 1), 0.5, "hardtanh(0.5) == 0.5")
    close(item(F.hardtanh{ cvec(3, 5.0) }, 1), 1.0, "hardtanh(5) == 1")
    close(item(F.hardtanh{ x = cvec(3, 5.0), min = -2.0, max = 2.0 }, 1), 2.0,
          "hardtanh(5,[-2,2]) == 2")
    -- hardsigmoid -- clamp(slope*x+offset, 0, 1) (defaults 1/6, 0.5)
    close(item(F.hardsigmoid{ cvec(3, 0.0) }, 1), 0.5,
          "hardsigmoid(0) == 0.5")
    close(item(F.hardsigmoid{ cvec(3, -10.0) }, 1), 0.0,
          "hardsigmoid(-10) == 0")
    close(item(F.hardsigmoid{ cvec(3, 10.0) }, 1), 1.0,
          "hardsigmoid(10) == 1")
    -- thresholded_relu -- x>threshold ? x : value (defaults 1.0, 0.0)
    close(item(F.thresholded_relu{ cvec(3, 2.0) }, 1), 2.0,
          "thresholded_relu(2) == 2")
    close(item(F.thresholded_relu{ cvec(3, 0.5) }, 1), 0.0,
          "thresholded_relu(0.5) == 0")
    -- selu -- scale*(x>0 ? x : alpha*(e^x-1))
    close(item(F.selu{ cvec(3, 0.0) }, 1), 0.0, "selu(0) == 0")
    close(item(F.selu{ cvec(3, 2.0) }, 1), 1.0507009873554805 * 2.0,
          "selu(2) == scale*2")
  end)

  it("argrule gates (bad type / unknown key / inplace)", function()
    assert(not pcall(function() F.relu{ x = 42 } end),
           "relu{42} must raise (bad tensor type)")
    local okk, err = pcall(function() F.softmax{ cvec(3, 1.0), bogus = 1 } end)
    assert(not okk, "softmax{ bogus } must raise (unknown key)")
    assert(err ~= nil and err:find("bogus") ~= nil,
           "error mentions unknown key 'bogus', got: " .. tostring(err))
    -- in-place variants land with the generator (M2): clear error
    local oki, erri = pcall(function() F.relu{ x = cvec(3, 1.0), inplace = true } end)
    assert(not oki, "relu{inplace=true} must raise (M2)")
    assert(erri ~= nil and erri:find("inplace") ~= nil,
           "inplace error is explicit, got: " .. tostring(erri))
  end)
end)

describe("paddle.nn.functional second activation batch", function()
  it("softsign / tanhshrink / swish / log_sigmoid / mish / softshrink",
     function()
    close(item(F.softsign{ cvec(3, 2.0) }, 1), 2.0 / 3.0,
          "softsign(2) == 2/3")
    close(item(F.softsign{ cvec(3, -0.5) }, 1), -0.5 / 1.5,
          "softsign(-0.5)")
    close(item(F.tanhshrink{ cvec(3, 1.0) }, 1), 1.0 - math.tanh(1.0),
          "tanhshrink(1)")
    close(item(F.swish{ cvec(3, 2.0) }, 1), 2.0 / (1.0 + math.exp(-2.0)),
          "swish(2)")
    close(item(F.log_sigmoid{ cvec(3, 0.0) }, 1), -math.log(2.0),
          "log_sigmoid(0) == -ln2")
    close(item(F.log_sigmoid{ cvec(3, 1.0) }, 1),
          -math.log(1.0 + math.exp(-1.0)), "log_sigmoid(1)")
    local function softplus1(v) return math.log(1.0 + math.exp(v)) end
    close(item(F.mish{ cvec(3, 0.0) }, 1), 0.0, "mish(0) == 0")
    close(item(F.mish{ cvec(3, 1.0) }, 1), 1.0 * math.tanh(softplus1(1.0)),
          "mish(1)")
    -- softshrink: x>t? x-t : x<-t? x+t : 0 (t=0.5 default)
    close(item(F.softshrink{ cvec(3, 1.0) }, 1), 0.5,
          "softshrink(1,0.5) == 0.5")
    close(item(F.softshrink{ cvec(3, -1.0) }, 1), -0.5,
          "softshrink(-1,0.5) == -0.5")
    close(item(F.softshrink{ cvec(3, 0.2) }, 1), 0.0, "softshrink(0.2) == 0")
  end)

  it("maxout / prelu / rrelu / gumbel_softmax", function()
    -- maxout: [1,4,1,1] all-4, groups=2 -> [1,2,1,1], each group max 4
    local ymo = F.maxout{ x = ctensor({1, 4, 1, 1}, 4.0), groups = 2 }
    assert(ymo:shape()[1] == 1 and ymo:shape()[2] == 2,
           "maxout [1,4,1,1]/groups=2 -> [1,2,1,1]")
    close(item(ymo, 1), 4.0, "maxout all-4 group max == 4")
    -- prelu: x>0? x : weight*x (weight numel==1 -> mode=all)
    local w1 = ctensor({1}, 2.0)
    close(item(F.prelu{ x = cvec(3, 2.0), weight = w1 }, 1), 2.0,
          "prelu(2,w=2) == 2")
    close(item(F.prelu{ x = cvec(3, -2.0), weight = w1 }, 1), -4.0,
          "prelu(-2,w=2) == -4")
    -- rrelu: is_test path keeps x
    close(item(F.rrelu{ x = cvec(3, 2.0), training = false }, 1), 2.0,
          "rrelu(2,is_test) == 2")
    -- gumbel_softmax: random sampling, shape + range only
    local yg = F.gumbel_softmax{ x = cvec(3, 1.0) }
    assert(yg:shape()[1] == 3, "gumbel_softmax keeps shape")
    local okg = true
    for i = 1, 3 do
      local v = item(yg, i)
      if v < 0 or v > 1 or v ~= v then okg = false end
    end
    assert(okg, "gumbel_softmax outputs in [0,1]")
    -- maxout requires groups
    assert(not pcall(function() F.maxout{ x = cvec(3, 1.0) } end),
           "maxout without groups must raise")
  end)
end)

describe("paddle.nn.functional pooling", function()
  it("avg_pool2d: shape, padding, divisor_override, SAME", function()
    local x = ctensor({1, 1, 4, 4}, 1.0)
    local y = F.avg_pool2d{ x, kernel_size = 2, stride = 2 }
    local sh = y:shape()
    assert(sh[1] == 1 and sh[2] == 1 and sh[3] == 2 and sh[4] == 2,
           "avg_pool2d x[1,1,4,4] k2 s2 -> [1,1,2,2]")
    assert(all_equals(y, 1.0), "avg_pool2d all-1 k2 s2 -> all-1")
    assert(all_equals(F.avg_pool2d{ ctensor({1, 1, 4, 4}, 3.0),
                                    kernel_size = 2, stride = 2 }, 3.0),
           "avg_pool2d all-3 k2 s2 -> all-3")
    -- padding=1, exclusive=True: padding zeros do not join the average
    local yp = F.avg_pool2d{ x, kernel_size = 2, stride = 1, padding = 1 }
    local shp = yp:shape()
    assert(shp[3] == 5 and shp[4] == 5, "avg_pool2d padding=1 k2 s1 -> 5x5")
    assert(all_equals(yp, 1.0), "avg_pool2d padding=1 exclusive=True all-1")
    -- divisor_override: out * (k0*k1) / divisor (pooling.py:407-411)
    assert(all_equals(F.avg_pool2d{ x, kernel_size = 2, stride = 2,
                                    divisor_override = 2 }, 2.0),
           "avg_pool2d divisor_override=2 -> 2")
    local ys = F.avg_pool2d{ x, kernel_size = 2, stride = 1, padding = "SAME" }
    local shs = ys:shape()
    assert(shs[3] == 4 and shs[4] == 4,
           "avg_pool2d padding='SAME' keeps 4x4")
  end)

  it("max_pool2d: values, return_mask, dilation", function()
    local y = F.max_pool2d{ ctensor({1, 1, 4, 4}, 5.0), kernel_size = 2,
                            stride = 2 }
    local sh = y:shape()
    assert(sh[3] == 2 and sh[4] == 2, "max_pool2d k2 s2 -> [1,1,2,2]")
    assert(all_equals(y, 5.0), "max_pool2d all-5 k2 s2 -> all-5")
    -- return_mask: the flattened max index, 1-based (C4, pd_idx_plus1)
    local ym, m = F.max_pool2d{ ctensor({1, 1, 4, 4}, 5.0), kernel_size = 2,
                                stride = 2, return_mask = true }
    assert(all_equals(ym, 5.0), "max_pool2d return_mask out all-5")
    assert(m:numel() == 4 and item(m, 1) == 1 and item(m, 2) == 3
           and item(m, 3) == 9 and item(m, 4) == 11,
           "max_pool2d mask = {1,3,9,11} (1-based flat idx)")
    -- dilation=2 -> the with_index branch (pooling.py:1172)
    local yd = F.max_pool2d{ ctensor({1, 1, 8, 8}, 5.0), kernel_size = 3,
                             stride = 1, padding = 1, dilation = 2 }
    local shd = yd:shape()
    assert(shd[3] == 6 and shd[4] == 6, "max_pool2d dilation=2 k3 s1 -> 6x6")
  end)

  it("1d pooling + adaptive variants", function()
    local y = F.avg_pool1d{ ctensor({1, 1, 4}, 1.0), kernel_size = 2, stride = 2 }
    local sh = y:shape()
    assert(sh[1] == 1 and sh[2] == 1 and sh[3] == 2,
           "avg_pool1d k2 s2 -> [1,1,2]")
    assert(all_equals(y, 1.0), "avg_pool1d all-1 -> all-1")
    local ym, m = F.max_pool1d{ ctensor({1, 1, 4}, 4.0), kernel_size = 2,
                                stride = 2, return_mask = true }
    local shm = ym:shape()
    assert(shm[3] == 2 and m:shape()[3] == 2,
           "max_pool1d return_mask shapes [1,1,2]")
    assert(all_equals(ym, 4.0) and m:numel() == 2 and item(m, 1) == 1
           and item(m, 2) == 3, "max_pool1d mask = {1,3}")
    local x = ctensor({1, 1, 4, 4}, 1.0)
    local ya = F.adaptive_avg_pool2d{ x, output_size = 2 }
    local sha = ya:shape()
    assert(sha[3] == 2 and sha[4] == 2,
           "adaptive_avg_pool2d os=2 -> [1,1,2,2]")
    assert(all_equals(ya, 1.0), "adaptive_avg_pool2d all-1 -> all-1")
    assert(all_equals(F.adaptive_max_pool2d{ ctensor({1, 1, 4, 4}, 5.0),
                                             output_size = {2, 2} }, 5.0),
           "adaptive_max_pool2d all-5 -> all-5")
    assert(F.adaptive_avg_pool1d{ ctensor({1, 1, 6}, 2.0), output_size = 6 }
             :shape()[3] == 6, "adaptive_avg_pool1d os=6 -> L=6")
    local y3 = F.adaptive_max_pool3d{ ctensor({1, 1, 4, 4, 4}, 2.0),
                                      output_size = 2 }
    local sh3 = y3:shape()
    assert(sh3[3] == 2 and sh3[4] == 2 and sh3[5] == 2,
           "adaptive_max_pool3d os=2 -> [1,1,2,2,2]")
    local yp3 = F.avg_pool3d{ ctensor({1, 1, 2, 2, 2}, 1.0), kernel_size = 2 }
    local shp3 = yp3:shape()
    assert(shp3[3] == 1 and shp3[4] == 1 and shp3[5] == 1,
           "avg_pool3d k2 -> [1,1,1,1,1]")
    assert(all_equals(yp3, 1.0), "avg_pool3d all-1 -> all-1")
  end)

  it("pooling argrule gates", function()
    local x = ctensor({1, 1, 4, 4}, 1.0)
    assert(not pcall(function() F.avg_pool2d{ x, kernel_size = "wide" } end),
           "avg_pool2d kernel_size string must raise")
    assert(not pcall(function() F.avg_pool2d{ x, kernel_size = 2, bogus = 1 } end),
           "avg_pool2d unknown key must raise")
    assert(not pcall(function() F.avg_pool2d{ x, kernel_size = 2,
                                               padding = "UPPER" } end),
           "avg_pool2d padding='UPPER' must raise")
    -- NHWC + return_mask conflict (pooling.py:1212)
    assert(not pcall(function() F.max_pool2d{ x, kernel_size = 2,
                                              data_format = "NHWC",
                                              return_mask = true } end),
           "max_pool2d NHWC+return_mask must raise")
  end)
end)

describe("paddle.nn.functional normalisation + losses", function()
  it("layer_norm (1-based normalized_shape) and batch_norm is_test", function()
    local lnx = ctensor({2, 3}, 1.0)
    assert(all_equals(F.layer_norm{ lnx, normalized_shape = {2} }, 0.0),
           "layer_norm all-1 normalized_shape={2} -> all-0")
    assert(all_equals(F.layer_norm{ lnx, normalized_shape = {2},
                                    weight = ctensor({3}, 2.0),
                                    bias = ctensor({3}, 1.0) }, 1.0),
           "layer_norm w=2 b=1 -> all-1")
    assert(all_equals(F.layer_norm{ lnx, normalized_shape = 2 }, 0.0),
           "layer_norm normalized_shape=2 (int) -> all-0")
    -- batch_norm is_test: x all 5, rm=0, rv=4 -> 5/sqrt(4+1e-5) ~ 2.5
    local y = F.batch_norm{ ctensor({1, 1, 4}, 5.0), ctensor({1}, 0.0),
                            ctensor({1}, 4.0), ctensor({1}, 1.0),
                            ctensor({1}, 0.0) }
    assert(math.abs(item(y, 1) - 2.5) < 1e-3,
           "batch_norm is_test (5-0)/sqrt(4) ~ 2.5")
  end)

  it("losses: mse / l1 / smooth_l1 / bce / bce_with_logits", function()
    close(item(F.mse_loss{ ctensor({3}, 2.0), ctensor({3}, 1.0) }, 1), 1.0,
          "mse_loss mean (2-1)^2 = 1")
    close(item(F.mse_loss{ ctensor({3}, 2.0), ctensor({3}, 1.0),
                           reduction = "sum" }, 1), 3.0, "mse_loss sum = 3")
    local yn = F.mse_loss{ ctensor({3}, 2.0), ctensor({3}, 1.0),
                           reduction = "none" }
    assert(yn:shape()[1] == 3 and all_equals(yn, 1.0),
           "mse_loss none = [1,1,1]")
    close(item(F.l1_loss{ ctensor({3}, 2.0), ctensor({3}, 1.0) }, 1), 1.0,
          "l1_loss mean |2-1| = 1")
    close(item(F.l1_loss{ ctensor({3}, 2.0), ctensor({3}, 1.0),
                          reduction = "sum" }, 1), 3.0, "l1_loss sum = 3")
    -- smooth_l1 (huber, delta=1)
    close(item(F.smooth_l1_loss{ ctensor({2}, 0.5), ctensor({2}, 0.0) }, 1),
          0.125, "smooth_l1 |0.5|<1 -> 0.5*0.25")
    close(item(F.smooth_l1_loss{ ctensor({2}, 1.5), ctensor({2}, 0.0) }, 1),
          1.0, "smooth_l1 |1.5|>=1 -> 1.5-0.5")
    local ys = F.smooth_l1_loss{ ctensor({2, 1}, 1.5), ctensor({2, 1}, 0.0),
                                 reduction = "none" }
    local shs = ys:shape()
    assert(shs[1] == 2 and shs[2] == 1, "smooth_l1 none keeps shape")
    close(item(F.binary_cross_entropy{ ctensor({1}, 0.5), ctensor({1}, 1.0) }, 1),
          math.log(2.0), "bce(0.5,1) = ln2")
    close(item(F.binary_cross_entropy_with_logits{ ctensor({1}, 0.0),
                                                   ctensor({1}, 1.0) }, 1),
          math.log(2.0), "bce_with_logits(0,1) = ln2")
    close(item(F.binary_cross_entropy_with_logits{ ctensor({2}, 0.0),
                                                   ctensor({2}, 1.0),
                                                   reduction = "sum" }, 1),
          2.0 * math.log(2.0), "bce_with_logits sum = 2*ln2")
  end)

  it("normalisation/loss argrule gates", function()
    assert(not pcall(function() F.batch_norm{ ctensor({1, 1, 4}, 5.0),
                                               ctensor({1}, 0.0),
                                               ctensor({1}, 4.0),
                                               ctensor({1}, 1.0),
                                               ctensor({1}, 0.0),
                                               data_format = "BAD" } end),
           "batch_norm data_format='BAD' must raise")
    assert(not pcall(function() F.mse_loss{ ctensor({3}, 1.0),
                                             ctensor({3}, 1.0),
                                             reduction = "avg" } end),
           "mse_loss reduction='avg' must raise")
    assert(not pcall(function() F.layer_norm{ ctensor({2, 3}, 1.0),
                                               normalized_shape = {2},
                                               bogus = 1 } end),
           "layer_norm unknown key must raise")
  end)
end)
