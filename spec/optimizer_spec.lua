-- busted port of tools/smoke/optimizer_smoke.lua.
-- paddle.optimizer (M1 2.10), mirroring the core assertions of Python
-- test/legacy_test/test_optimizer.py: SGD coupled-L2 weight_decay, forward->
-- backward->step, hand-computed Adam/Momentum steps, clear_grad, the argrule
-- gates, and a minimal Linear+MSELoss+Adam decreasing-loss loop.
--   SGD:      param -= lr * grad              (cpu/sgd_kernel.cc:39)
--   Adam:     betaN_pow starts at betaN (adam.py:311-335), *= betaN each
--             step (cpu/adam_kernel.cc:118-119)
--   Momentum: v = mu*v + grad; p -= lr*(v [+ mu*v for nesterov])

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local optimizer = paddle.optimizer

local F32 = core.PD_DTYPE_FLOAT32
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)

-- 0-d -> t:item(); multi-element -> Lua-side 1-based flat item(i)
local function item(t, i)
  if t:numel() == 1 then return t:item() end
  return t:item(i or 1)
end

local function close(a, b, msg)
  local err = math.abs(a - b) / math.max(1.0, math.abs(b))
  assert(err < 1e-5,
         ("%s (got %.7g, want %.7g, rel %.2e)"):format(msg, a, b, err))
end

-- param = [1,1] (grad-opted-in); loss = sum(param*param) -> grad == [2,2]
local function param_with_grad(v)
  local p = core.pd_op_full({ 2 }, v, F32, CPU)
  p:set_stop_gradient(false)
  core.pd_op_sum(core.pd_op_multiply(p, p), {}, 0, 0):backward()
  return p
end

describe("paddle.optimizer", function()
  it("SGD: p -= lr*grad, then clear_grad zeroes the grads", function()
    local p = param_with_grad(1.0)
    local g = p:grad()
    assert(item(g, 1) == 2.0 and item(g, 2) == 2.0, "grad == [2,2]")
    local sgd = optimizer.SGD{ parameters = { p }, learning_rate = 0.1 }
    assert(sgd:is_a(optimizer.Optimizer), "SGD is_a Optimizer")
    assert(sgd:get_parameters() ~= nil, "get_parameters returns list")
    sgd:step()
    close(item(p, 1), 0.8, "SGD step[1] = 1 - 0.1*2")
    close(item(p, 2), 0.8, "SGD step[2] = 1 - 0.1*2")
    sgd:clear_grad()
    local gc = p:grad()
    assert(gc ~= nil and item(gc, 1) == 0.0 and item(gc, 2) == 0.0,
           "clear_grad zeroes grads")
  end)

  it("SGD weight_decay couples L2 (grad' = grad + wd*param)", function()
    local p = param_with_grad(1.0)
    local sgd = optimizer.SGD{ parameters = { p }, learning_rate = 0.1,
                               weight_decay = 0.5 }
    sgd:step()
    close(item(p, 1), 0.75, "SGD+wd step = 1 - 0.1*(2+0.5)")
    close(item(p, 2), 0.75, "SGD+wd step[2]")
  end)

  it("Adam one step: delta == lr on the first step", function()
    local p = param_with_grad(1.0)
    local adam = optimizer.Adam{ parameters = { p }, learning_rate = 0.1 }
    adam:step()
    local lr_eff = 0.1 * math.sqrt(1 - 0.999) / (1 - 0.9)
    local mom1 = 0.1 * 2.0
    local mom2 = 0.001 * 4.0
    local delta = lr_eff * mom1 / (math.sqrt(mom2) + 1e-8 * math.sqrt(1 - 0.999))
    close(item(p, 1), 1.0 - delta, "Adam step[1] = 1 - delta")
    close(item(p, 2), 1.0 - delta, "Adam step[2] = 1 - delta")
    close(delta, 0.1, "Adam first-step delta == lr (identity check)")
  end)

  it("Adam second step: beta_pow advances (*= betaN each step)", function()
    local p = param_with_grad(1.0)
    local adam = optimizer.Adam{ parameters = { p }, learning_rate = 0.1 }
    adam:step()
    adam:clear_grad()
    core.pd_op_sum(core.pd_op_multiply(p, p), {}, 0, 0):backward()
    adam:step()
    local b1p2, b2p2 = 0.81, 0.998001
    local mom1_2 = 0.9 * 0.2 + 0.1 * 1.8
    local mom2_2 = 0.999 * 0.004 + 0.001 * 1.8 * 1.8
    local lr_eff2 = 0.1 * math.sqrt(1 - b2p2) / (1 - b1p2)
    local denom2 = math.sqrt(mom2_2) + 1e-8 * math.sqrt(1 - b2p2)
    local delta2 = lr_eff2 * mom1_2 / denom2
    close(item(p, 1), 0.9 - delta2, "Adam second step (beta_pow advanced)")
    close(item(p, 2), 0.9 - delta2, "Adam second step[2]")
  end)

  it("argrule gates: non-tensor param / non-nil grad_clip raise", function()
    assert(not pcall(function() optimizer.SGD{ parameters = { 42 },
                                               learning_rate = 0.1 } end),
           "SGD non-tensor param must raise")
    assert(not pcall(function() optimizer.Adam{ parameters = { param_with_grad(1.0) },
                                                grad_clip = 1.0 } end),
           "Adam grad_clip non-nil must raise (not implemented)")
  end)

  it("Linear + MSELoss + Adam: loss decreases over five steps", function()
    local nn = paddle.nn
    local net = nn.Linear{ 4, 2 }
    local mse = nn.MSELoss()
    local opt5 = optimizer.Adam{ parameters = net:parameters(),
                                 learning_rate = 0.05 }
    local x5 = core.pd_op_full({ 3, 4 }, 0.7, F32, CPU)
    local y5 = core.pd_op_full({ 3, 2 }, 0.1, F32, CPU)
    local losses = {}
    for i = 1, 5 do
      local out = net(x5)
      local loss5 = mse(out, y5)
      losses[i] = item(loss5)
      loss5:backward()
      opt5:step()
      opt5:clear_grad()
    end
    assert(losses[5] < losses[1], "5-step Linear+MSELoss+Adam loss decreases")
  end)

  it("Momentum: v = mu*v + grad; p -= lr*v (two steps)", function()
    local p = param_with_grad(1.0)
    local mom6 = optimizer.Momentum{ parameters = { p }, learning_rate = 0.1,
                                     momentum = 0.9 }
    assert(mom6:is_a(optimizer.Optimizer), "Momentum is_a Optimizer")
    mom6:step()
    close(item(p, 1), 0.8, "Momentum step[1] = 1 - 0.1*2 (velocity=2)")
    close(item(p, 2), 0.8, "Momentum step[2]")
    mom6:clear_grad()
    core.pd_op_sum(core.pd_op_multiply(p, p), {}, 0, 0):backward()
    mom6:step()
    close(item(p, 1), 0.46, "Momentum 2nd step v=0.9*2+1.6 -> p=0.46")
    close(item(p, 2), 0.46, "Momentum 2nd step[2]")
  end)

  it("Momentum nesterov: p -= lr*(grad + mu*velocity)", function()
    local p = param_with_grad(1.0)
    local mom7 = optimizer.Momentum{ parameters = { p }, learning_rate = 0.1,
                                     momentum = 0.9, use_nesterov = true }
    mom7:step()
    close(item(p, 1), 0.62, "Momentum nesterov step = 1 - 0.1*(2+1.8)")
    close(item(p, 2), 0.62, "Momentum nesterov step[2]")
  end)

  it("Momentum gate: non-number momentum raises (argrule)", function()
    assert(not pcall(function() optimizer.Momentum{ parameters = { param_with_grad(1.0) },
                                                     momentum = "x" } end),
           "Momentum momentum non-number must raise (argrule)")
  end)
end)
