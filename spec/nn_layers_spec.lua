-- busted port of tools/smoke/nn_layers_smoke.lua.
-- paddle.nn layer classes (M1 2.9.4/2.9.4.2/2.9.4.2b), mirroring the Python
-- test_* assertion logic: fixed inputs/weights -> hand-computed expectations
-- -> rtol comparison. The layer forward goes through functional (verified in
-- 2.9.3) or paddle_core directly; this spec verifies the LAYER-SHELL
-- correctness: constructor params landing, param registration, forward
-- forwarding semantics (incl. 1-based conversion, data_format passthrough).
--
-- NOTE: pd_op_arange's sol binding requires three LuaTensors (start/end/
-- step, gen_ops_a.cc:305); passing plain numbers is a 0xC0000005 --
-- non-constant tensors are always built via pd_op_concat (gen_ops_c.cc:254)
-- joining full-built ones.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local nn = paddle.nn

local F32 = core.PD_DTYPE_FLOAT32
local I64 = core.PD_DTYPE_INT64
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)

local function close(a, b, msg)
  local err = math.abs(a - b) / math.max(1.0, math.abs(b))
  assert(err < 1e-5,
         ("%s (got %.7g, want %.7g, rel %.2e)"):format(msg, a, b, err))
end

local function item(t, i)
  return t:item(i or 1)
end

-- fixed-value N-dim tensor (1-based shape table)
local function ctensor(shape, v, dtype)
  return core.pd_op_full(shape, v, dtype or F32, CPU)
end

-- non-constant 1-D tensor: per-element full + concat (arange needs
-- LuaTensors, unusable)
local function cvec(vals, dtype)
  local parts = {}
  for _, v in ipairs(vals) do
    parts[#parts + 1] = core.pd_op_full({1}, v, dtype or F32, CPU)
  end
  if #parts == 1 then return parts[1] end
  return core.pd_op_concat(parts, 0)
end

describe("paddle.nn layer classes (MNIST path)", function()
  it("exports and registers the 8 core layer classes", function()
    assert(nn.Conv2D ~= nil and nn.ReLU ~= nil and nn.MaxPool2D ~= nil
      and nn.Flatten ~= nil and nn.Dropout ~= nil and nn.BatchNorm2D ~= nil
      and nn.CrossEntropyLoss ~= nil and nn.Embedding ~= nil,
      "all 8 layer classes exported")
    local conv = nn.Conv2D{ 1, 1, 2 }
    local wsh = conv.weight:shape()
    assert(wsh[1] == 1 and wsh[2] == 1 and wsh[3] == 2 and wsh[4] == 2,
      "Conv2D weight shape [1,1,2,2]")
    assert(conv.bias ~= nil and conv.bias:shape()[1] == 1, "Conv2D bias [1]")
    assert(conv.weight:stop_gradient() == false, "Conv2D weight trainable")
    local sd = conv:state_dict()
    assert(sd["weight"] ~= nil and sd["bias"] ~= nil,
           "Conv2D state_dict keys")
  end)

  it("Conv2D numeric: hand-computed conv + SAME padding", function()
    local conv = nn.Conv2D{ 1, 1, 2 }
    conv:set_state_dict{
      weight = ctensor({1, 1, 2, 2}, 1.0),
      bias = ctensor({1}, 1.0),
    }
    local y2 = conv(ctensor({1, 1, 3, 3}, 1.0))
    local osh = y2:shape()
    assert(osh[1] == 1 and osh[2] == 1 and osh[3] == 2 and osh[4] == 2,
      "Conv2D output shape [1,1,2,2]")
    close(item(y2, 1), 5.0, "conv sum(W)=4 + bias=1 -> 5")
    close(item(y2, 4), 5.0, "conv last element also 5")
    local conv_s = nn.Conv2D{ 1, 1, 2, padding = "SAME" }
    local y_s = conv_s(ctensor({1, 1, 3, 3}, 1.0))
    assert(y_s:shape()[3] == 3 and y_s:shape()[4] == 3,
      "Conv2D SAME keeps spatial size")
  end)

  it("ReLU / MaxPool2D / Flatten / Dropout", function()
    local relu = nn.ReLU{}
    close(item(relu(ctensor({3}, -2.0)), 1), 0.0, "ReLU(-2) == 0")
    close(item(relu(ctensor({3}, 3.0)), 1), 3.0, "ReLU(3) == 3")
    -- fixed 4x4 max over each 2x2 window: [[6,8],[14,16]]
    local mp = nn.MaxPool2D{ kernel_size = 2, stride = 2 }
    local xm = core.pd_op_reshape(cvec{
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    }, { 1, 1, 4, 4 })
    local ym = mp(xm)
    local msh = ym:shape()
    assert(msh[1] == 1 and msh[2] == 1 and msh[3] == 2 and msh[4] == 2,
      "MaxPool2D output [1,1,2,2]")
    close(item(ym, 1), 6.0, "max of [1,2;5,6] == 6")
    close(item(ym, 2), 8.0, "max of [3,4;7,8] == 8")
    close(item(ym, 3), 14.0, "max of [9,10;13,14] == 14")
    close(item(ym, 4), 16.0, "max of [11,12;15,16] == 16")
    -- Flatten default (start_axis=2 1-based): [N,C,H,W] -> [N,C*H*W]
    local fl = nn.Flatten{}
    local fsh = fl(ctensor({2, 3, 4, 5}, 0.0)):shape()
    assert(fsh[1] == 2 and fsh[2] == 60, "Flatten [2,3,4,5] -> [2,60]")
    -- Dropout: eval identity; training values in {0, x/(1-p)}
    local dp = nn.Dropout{ p = 0.5 }
    dp:eval()
    local yd = dp(ctensor({4}, 2.0))
    close(item(yd, 1), 2.0, "Dropout eval keeps input")
    close(item(yd, 4), 2.0, "Dropout eval keeps input (last)")
    dp:train()
    local yt = dp(ctensor({4}, 2.0))
    assert(yt:shape()[1] == 4, "Dropout train keeps shape")
    for i = 1, 4 do
      local v = item(yt, i)
      assert(v == 0.0 or math.abs(v - 4.0) < 1e-6,
        ("Dropout train value %g in {0,4}"):format(v))
    end
  end)

  it("BatchNorm2D / Embedding / CrossEntropyLoss numerics", function()
    local bn = nn.BatchNorm2D{ num_features = 2 }
    bn:set_state_dict{
      weight = ctensor({2}, 1.0),
      bias = ctensor({2}, 0.0),
      _mean = ctensor({2}, 0.0),
      _variance = ctensor({2}, 1.0),
    }
    bn:eval()
    close(item(bn(ctensor({1, 2, 2, 2}, 1.0)), 1),
          1.0 / math.sqrt(1.0 + 1e-5),
          "BatchNorm2D eval x=1 -> 1/sqrt(1+eps)")
    -- Embedding: 1-based input ids (C ABI -1)
    local emb = nn.Embedding{ num_embeddings = 3, embedding_dim = 2 }
    local wrows = {}
    for _, rowvals in ipairs({ {0.1, 0.2}, {1.1, 1.2}, {2.1, 2.2} }) do
      wrows[#wrows + 1] = core.pd_op_reshape(cvec(rowvals), { 1, 2 })
    end
    emb:set_state_dict{ weight = core.pd_op_concat(wrows, 0) }
    local xe = core.pd_op_reshape(cvec({1, 2}, I64), { 2 })
    local ye = emb(xe)
    close(item(ye, 1), 0.1, "embed id1 -> row0[0]=0.1")
    close(item(ye, 2), 0.2, "embed id1 -> row0[1]=0.2")
    close(item(ye, 3), 1.1, "embed id2 -> row1[0]=1.1")
    close(item(ye, 4), 1.2, "embed id2 -> row1[1]=1.2")
    -- CrossEntropyLoss: logits [1,3] = [1,2,3], label=2 (1-based)
    local ce = nn.CrossEntropyLoss{}
    local xl = core.pd_op_reshape(cvec{1.0, 2.0, 3.0}, { 1, 3 })
    local lb = ctensor({1}, 2.0, I64)
    local ls = math.log(math.exp(1.0) + math.exp(2.0) + math.exp(3.0)) - 2.0
    close(item(ce(xl, lb), 1), ls, "CrossEntropyLoss logsumexp - logit2")
  end)

  it("argrule gates: bad type / unknown key / forward-validated params",
     function()
    assert(not pcall(function() nn.Conv2D{ 1, 1, 2, groups = "x" } end),
      "Conv2D groups='x' must raise")
    assert(not pcall(function() nn.Conv2D{ 1, 1, 2, bogus = 1 } end),
      "Conv2D unknown key must raise")
    assert(not pcall(function() nn.BatchNorm2D{ 2, data_format = "BAD" } end),
      "BatchNorm2D data_format='BAD' must raise")
    assert(not pcall(function() nn.MaxPool2D{ kernel_size = "x" } end),
      "MaxPool2D kernel_size='x' must raise")
    assert(not pcall(function() nn.Flatten{ start_axis = "x" } end),
      "Flatten start_axis='x' must raise")
    -- p is validated in F.dropout (common.py:1404): at forward, not ctor
    local dpbad = nn.Dropout{ p = -0.5 }
    assert(not pcall(function() dpbad(ctensor({4}, 1.0)) end),
      "Dropout p=-0.5 forward must raise")
    -- reduction is validated in F.cross_entropy (loss.py:3196): at forward
    local cebad = nn.CrossEntropyLoss{ reduction = "avg" }
    assert(not pcall(function() cebad(ctensor({1, 3}, 1.0),
                                      ctensor({1}, 1.0, I64)) end),
      "CrossEntropyLoss reduction='avg' forward must raise")
  end)

  it("pooling layer classes: 11 exports, shapes, numerics, gates", function()
    assert(nn.AvgPool1D ~= nil and nn.AvgPool2D ~= nil and nn.AvgPool3D ~= nil
      and nn.MaxPool1D ~= nil and nn.MaxPool3D ~= nil
      and nn.AdaptiveAvgPool1D ~= nil and nn.AdaptiveAvgPool2D ~= nil
      and nn.AdaptiveAvgPool3D ~= nil and nn.AdaptiveMaxPool1D ~= nil
      and nn.AdaptiveMaxPool2D ~= nil and nn.AdaptiveMaxPool3D ~= nil,
      "all 11 pooling layer classes exported")
    local y
    y = nn.AvgPool1D{ kernel_size = 2, stride = 2 }(ctensor({1, 1, 4}, 1.0))
    assert(y:shape()[3] == 2 and math.abs(item(y, 1) - 1.0) < 1e-6,
      "AvgPool1D k2 s2 -> [1,1,2] all-1")
    y = nn.AvgPool2D{ kernel_size = 2, stride = 2 }(ctensor({1, 1, 4, 4}, 1.0))
    assert(y:shape()[3] == 2 and math.abs(item(y, 1) - 1.0) < 1e-6,
      "AvgPool2D k2 s2 -> all-1")
    y = nn.AvgPool2D{ kernel_size = 2, stride = 2, divisor_override = 2 }(
           ctensor({1, 1, 4, 4}, 1.0))
    assert(math.abs(item(y, 1) - 2.0) < 1e-6,
      "AvgPool2D divisor_override=2 -> 2 (pooling.py:407)")
    y = nn.AvgPool3D{ kernel_size = 2 }(ctensor({1, 1, 2, 2, 2}, 1.0))
    local sh = y:shape()
    assert(sh[3] == 1 and sh[4] == 1 and sh[5] == 1
      and math.abs(item(y, 1) - 1.0) < 1e-6, "AvgPool3D k2 -> all-1")
    y = nn.MaxPool1D{ kernel_size = 2, stride = 2 }(ctensor({1, 1, 4}, 4.0))
    assert(y:shape()[3] == 2 and math.abs(item(y, 1) - 4.0) < 1e-6,
      "MaxPool1D all-4 k2 s2 -> all-4")
    y = nn.MaxPool3D{ kernel_size = 2 }(ctensor({1, 1, 2, 2, 2}, 5.0))
    sh = y:shape()
    assert(sh[3] == 1 and sh[4] == 1 and sh[5] == 1
      and math.abs(item(y, 1) - 5.0) < 1e-6, "MaxPool3D k2 -> all-5")
    -- adaptive family
    y = nn.AdaptiveAvgPool1D{ output_size = 2 }(ctensor({1, 1, 4}, 1.0))
    assert(y:shape()[3] == 2, "AdaptiveAvgPool1D os=2 -> L=2")
    y = nn.AdaptiveAvgPool2D{ output_size = 2 }(ctensor({1, 1, 4, 4}, 1.0))
    assert(y:shape()[3] == 2 and y:shape()[4] == 2,
      "AdaptiveAvgPool2D os=2 -> [1,1,2,2]")
    y = nn.AdaptiveAvgPool3D{ output_size = 2 }(ctensor({1, 1, 4, 4, 4}, 1.0))
    sh = y:shape()
    assert(sh[3] == 2 and sh[4] == 2 and sh[5] == 2,
      "AdaptiveAvgPool3D os=2 -> [1,1,2,2,2]")
    y = nn.AdaptiveMaxPool1D{ output_size = 2 }(ctensor({1, 1, 4}, 5.0))
    assert(y:shape()[3] == 2 and math.abs(item(y, 1) - 5.0) < 1e-6,
      "AdaptiveMaxPool1D os=2 all-5")
    y = nn.AdaptiveMaxPool2D{ output_size = 2 }(ctensor({1, 1, 4, 4}, 5.0))
    assert(y:shape()[3] == 2 and y:shape()[4] == 2,
      "AdaptiveMaxPool2D os=2 -> [1,1,2,2]")
    local am3 = nn.AdaptiveMaxPool3D{ output_size = 2, return_mask = true }
    local yo, m = am3(ctensor({1, 1, 4, 4, 4}, 5.0))
    assert(yo:shape()[3] == 2 and yo:shape()[4] == 2 and yo:shape()[5] == 2,
      "AdaptiveMaxPool3D os=2 return_mask -> [1,1,2,2,2]")
    assert(m ~= nil and m:shape()[3] == 2, "AdaptiveMaxPool3D mask output")
    -- gates
    assert(not pcall(function() nn.AvgPool1D{ kernel_size = "x" } end),
      "AvgPool1D kernel_size='x' must raise")
    assert(not pcall(function() nn.MaxPool3D{ kernel_size = 2, bogus = 1 } end),
      "MaxPool3D unknown key must raise")
    assert(not pcall(function() nn.AdaptiveAvgPool2D{ output_size = "x" } end),
      "AdaptiveAvgPool2D output_size='x' must raise")
  end)

  it("conv variants + norms numerics (fixed-value hand computation)",
     function()
    assert(nn.Conv1D ~= nil and nn.Conv3D ~= nil and nn.Conv1DTranspose ~= nil
      and nn.Conv2DTranspose ~= nil and nn.Conv3DTranspose ~= nil,
      "all 5 conv variants exported")
    local c1 = nn.Conv1D{ in_channels = 1, out_channels = 1, kernel_size = 2 }
    c1:set_state_dict{ weight = ctensor({1, 1, 2}, 1.0),
                        bias = ctensor({1}, 0.0) }
    local y = c1(ctensor({1, 1, 4}, 1.0))
    local sh = y:shape()
    assert(sh[1] == 1 and sh[2] == 1 and sh[3] == 3, "Conv1D k2 s1 -> [1,1,3]")
    close(item(y, 1), 2.0, "Conv1D sum(W)=2")
    local c3 = nn.Conv3D{ in_channels = 1, out_channels = 1, kernel_size = 2 }
    c3:set_state_dict{ weight = ctensor({1, 1, 2, 2, 2}, 1.0),
                        bias = ctensor({1}, 0.0) }
    y = c3(ctensor({1, 1, 2, 2, 2}, 1.0))
    sh = y:shape()
    assert(sh[1] == 1 and sh[2] == 1 and sh[5] == 1, "Conv3D k2 -> [1,1,1,1,1]")
    close(item(y, 1), 8.0, "Conv3D sum(W)=8")
    local ct = nn.Conv2DTranspose{ in_channels = 1, out_channels = 1,
                                   kernel_size = 2 }
    ct:set_state_dict{ weight = ctensor({1, 1, 2, 2}, 1.0),
                       bias = ctensor({1}, 0.0) }
    y = ct(ctensor({1, 1, 2, 2}, 1.0))
    sh = y:shape()
    assert(sh[3] == 3 and sh[4] == 3, "Conv2DTranspose k2 -> [1,1,3,3]")
    close(item(y, 5), 4.0, "Conv2DTranspose center overlaps 4")
    -- LayerNorm / GroupNorm
    local ln = nn.LayerNorm{ normalized_shape = 4 }
    y = ln(ctensor({1, 4}, 2.0))
    close(item(y, 1), 0.0, "LayerNorm all-2 -> 0")
    close(item(y, 4), 0.0, "LayerNorm last -> 0")
    y = nn.GroupNorm{ num_groups = 2, num_channels = 4 }(ctensor({1, 4}, 2.0))
    close(item(y, 1), 0.0, "GroupNorm g2 all-2 -> 0")
    close(item(y, 4), 0.0, "GroupNorm last -> 0")
    -- BatchNorm1D/3D eval running stats
    local bn1 = nn.BatchNorm1D{ num_features = 2 }
    bn1:set_state_dict{ weight = ctensor({2}, 1.0), bias = ctensor({2}, 0.0),
                         _mean = ctensor({2}, 0.0),
                         _variance = ctensor({2}, 1.0) }
    bn1:eval()
    close(item(bn1(ctensor({1, 2, 4}, 1.0)), 1), 1.0 / math.sqrt(1.0 + 1e-5),
          "BatchNorm1D eval x=1")
    local bn3 = nn.BatchNorm3D{ num_features = 2 }
    bn3:set_state_dict{ weight = ctensor({2}, 1.0), bias = ctensor({2}, 0.0),
                         _mean = ctensor({2}, 0.0),
                         _variance = ctensor({2}, 1.0) }
    bn3:eval()
    close(item(bn3(ctensor({1, 2, 2, 2, 2}, 1.0)), 1),
          1.0 / math.sqrt(1.0 + 1e-5), "BatchNorm3D eval x=1")
  end)

  it("activation/loss layer classes + Dropout2D/3D", function()
    close(item(nn.LeakyReLU{ negative_slope = 0.01 }(
      ctensor({2}, -2.0)), 1), -0.02, "LeakyReLU(-2) = -0.02")
    close(item(nn.Hardswish{}(ctensor({2}, 1.0)), 1), 1.0 * (1.0 + 3.0) / 6.0,
          "Hardswish(1) = x(x+3)/6")
    close(item(nn.Sigmoid{}(ctensor({2}, 0.0)), 1), 0.5, "Sigmoid(0) = 0.5")
    close(item(nn.Softplus{}(ctensor({2}, 10.0)), 1), 10.0,
          "Softplus(10) ~ x (threshold 20)")
    local y = nn.Softmax{ axis = -1 }(ctensor({1, 3}, 1.0))
    close(item(y, 1), math.exp(1.0) / (3.0 * math.exp(1.0)),
          "Softmax all-equal -> 1/3")
    close(item(nn.MSELoss{}(ctensor({2}, 2.0), ctensor({2}, 1.0)), 1), 1.0,
          "MSELoss(2,1) mean = 1")
    close(item(nn.L1Loss{}(ctensor({2}, 2.0), ctensor({2}, 1.0)), 1), 1.0,
          "L1Loss(2,1) mean = 1")
    close(item(nn.SmoothL1Loss{}(ctensor({2}, 0.5), ctensor({2}, 0.0)), 1),
          0.125, "SmoothL1Loss(|0.5|<1) = 0.5*0.25")
    close(item(nn.BCELoss{}(ctensor({2}, 0.5), ctensor({2}, 1.0)), 1),
          -math.log(0.5), "BCELoss(0.5,1) = -log0.5")
    close(item(nn.BCEWithLogitsLoss{}(ctensor({2}, 0.0), ctensor({2}, 1.0)), 1),
          math.log(2.0), "BCEWithLogits(0,1) = ln2")
    local d2 = nn.Dropout2D{ p = 0.5 }
    d2:eval()
    close(item(d2(ctensor({1, 1, 2, 2}, 3.0)), 1), 3.0,
          "Dropout2D eval keeps input")
    local d3 = nn.Dropout3D{ p = 0.5 }
    d3:eval()
    close(item(d3(ctensor({1, 1, 2, 2, 2}, 3.0)), 1), 3.0,
          "Dropout3D eval keeps input")
    assert(not pcall(function() nn.Dropout2D{ p = 0.5,
                                              data_format = "BAD" } end),
           "Dropout2D data_format='BAD' must raise")
  end)

  it("2.9.4.2b construction gates (bad types)", function()
    assert(not pcall(function() nn.Conv1D{ 1, 1, 2, groups = "x" } end),
      "Conv1D groups='x' must raise")
    assert(not pcall(function() nn.GroupNorm{ groups = 1 } end),
      "GroupNorm missing num_channels must raise")
  end)
end)
