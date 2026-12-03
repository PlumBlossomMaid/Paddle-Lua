-- busted port of tools/smoke/nn_linear_smoke.lua.
-- paddle.nn.Linear end to end (M1 2.9.2): auto-registration, state_dict
-- keys byte-identical to Python, forward numerics y = xW + b (common.py:121),
-- the no-bias branch, and backprop into the parameters.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
assert(paddle.nn ~= nil and paddle.nn.Linear ~= nil,
       "paddle.nn.Linear exported")

local F32 = core.PD_DTYPE_FLOAT32

local function item(t)
  if t:numel() == 1 then return t:item() end
  return t:item(1)
end

local function full(shape, v)
  return core.pd_op_full(shape, v, F32, core.pd_place_new(core.PD_PLACE_CPU, 0))
end

describe("paddle.nn.Linear", function()
  it("creates and auto-registers weight/bias", function()
    local lin = paddle.nn.Linear{ 2, 5 }
    assert(lin ~= nil, "Linear created")
    assert(lin.weight ~= nil and lin.bias ~= nil,
           "weight and bias auto-registered")
    local wshape = lin.weight:shape()
    assert(wshape[1] == 2 and wshape[2] == 5, "weight shape [2,5]")
    assert(lin.bias:shape()[1] == 5, "bias shape [5]")
    assert(lin.weight:stop_gradient() == false, "weight is trainable")
    assert(lin.bias:stop_gradient() == false, "bias is trainable")
  end)

  it("named_parameters / state_dict keys match Python", function()
    local lin = paddle.nn.Linear{ 2, 3 }
    local names = {}
    for name in lin:named_parameters() do names[#names + 1] = name end
    assert(names[1] == "weight" and names[2] == "bias",
           ("params == weight,bias got %s")
             :format(table.concat(names, ",")))
    local sd = lin:state_dict()
    assert(sd["weight"] ~= nil and sd["bias"] ~= nil,
           "state_dict has weight and bias")
  end)

  it("default init mirrors upstream (param_attr.py:163/175)", function()
    local lin = paddle.nn.Linear{ 2, 3 }
    -- weight = XavierUniform: fan_in=2, fan_out=3 -> limit = sqrt(6/5)
    -- bias = Constant(0)
    local wbound = math.sqrt(6.0 / (2 + 3))
    local win, wnonzero = true, false
    for i = 1, 2 * 3 do
      local v = lin.weight:item(i)
      if math.abs(v) > wbound + 1e-6 then win = false end
      if v ~= 0.0 then wnonzero = true end
    end
    assert(win, "default weight within XavierUniform bound sqrt(6/5)")
    assert(wnonzero, "default weight is not all zeros (XavierUniform)")
    local bzero = true
    for i = 1, 3 do
      if lin.bias:item(i) ~= 0.0 then bzero = false end
    end
    assert(bzero, "default bias is Constant(0)")
    -- forward == x @ W (bias is exactly 0), element-wise
    local x0 = full({1, 2}, 5.0)
    local y0 = lin(x0)
    assert(y0:shape()[1] == 1 and y0:shape()[2] == 3, "output [1,3]")
    local ref0 = core.pd_op_matmul(x0, lin.weight, 0, 0)
    for j = 1, 3 do
      assert(math.abs(y0:item(j) - ref0:item(j)) < 1e-6,
             "default forward == x @ W with zero bias")
    end
  end)

  it("no-bias branch (bias_attr=false) -> matmul, real numerics", function()
    -- NOTE: {2, 3, nil, false} would be a HOLY table -- the array part
    -- stops at the first nil, so argrule can never see the trailing
    -- false. Use the mixed named form (api/README.md sec.2.1.5).
    local lin2 = paddle.nn.Linear{ 2, 3, bias_attr = false }
    assert(lin2.bias == nil, "bias_attr=false -> no bias param")
    local n2 = 0
    for _ in lin2:named_parameters() do n2 = n2 + 1 end
    assert(n2 == 1, ("no-bias Linear has 1 param, got %d"):format(n2))
    -- W2 = all 2 (2x3); x = [1,1] -> y_j = 1*2 + 1*2 = 4 -> [4,4,4]
    lin2:set_state_dict{ weight = full({2, 3}, 2.0) }
    local y2 = lin2(full({1, 2}, 1.0))
    assert(y2:shape()[1] == 1 and y2:shape()[2] == 3, "output [1,3]")
    assert(math.abs(item(y2) - 4.0) < 1e-6,
           ("no-bias y == [4,4,4], got %s"):format(item(y2)))
  end)

  it("with-bias numerics (y = xW + b via pd_op_linear_v2)", function()
    local lin3 = paddle.nn.Linear{ 2, 3 }
    lin3:set_state_dict{
      weight = full({2, 3}, 2.0),
      bias   = full({3}, 1.0),
    }
    local y3 = lin3(full({1, 2}, 1.0))
    -- y_j = (1*2 + 1*2) + 1 = 5 -> [5,5,5]
    assert(math.abs(item(y3) - 5.0) < 1e-6,
           ("with-bias y == [5,5,5], got %s"):format(item(y3)))
  end)

  it("trainable parameters actually backprop", function()
    local lin4 = paddle.nn.Linear{ 2, 1 }
    lin4:set_state_dict{
      weight = full({2, 1}, 2.0),
      bias   = full({1}, 1.0),
    }
    local y4 = lin4(full({1, 2}, 3.0))
    -- y = (3*2 + 3*2) + 1 = 13
    assert(math.abs(item(y4) - 13.0) < 1e-6,
           ("forward y = xW+b = 13, got %s"):format(item(y4)))
    y4:backward()
    local gw, gb = lin4.weight:grad(), lin4.bias:grad()
    assert(gw ~= nil, "weight got grad")
    assert(gb ~= nil, "bias got grad")
    -- dy/dw_ij = x_i -> for x=[3,3], grad_w = [3,3]; dy/db = 1
    assert(math.abs(gw:item(1) - 3.0) < 1e-6, "grad_w[1] == 3")
    assert(math.abs(gw:item(2) - 3.0) < 1e-6, "grad_w[2] == 3")
    assert(math.abs(gb:item(1) - 1.0) < 1e-6, "grad_b == 1")
  end)
end)
