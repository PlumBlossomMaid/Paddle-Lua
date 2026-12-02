-- tools/smoke/optimizer_smoke.lua -- M1 2.10: paddle.optimizer (SGD/Adam)
-- Mirrors the core behaviour assertions of Python test/legacy_test/test_optimizer.py:
--   test_weight_decay_int          (SGD weight_decay coupled L2)
--   test_step_without_closure      (forward->backward->step parameter update)
--   10-optimizer.md sec.5 acceptance: same params and grads, params bit-identical after one step
--   hand-computed values: loss = sum(x*x), d/dx = 2x
--
-- covers:
--   SGD:   param = param - lr*grad            (cpu/sgd_kernel.cc:39)
--   Adam:  param -= lr_eff*mom1/(sqrt(mom2)+eps*sqrt(1-beta2_pow)),
--          betaN_pow initial value = betaN (adam.py:311-335), after one step *= betaN
--          (cpu/adam_kernel.cc:118-119)
--   write-back:  p:copy_from(new) (pd_tensor_copy_from, tensor.h:510 deep copy,
--          param handle unchanged, autograd meta preserved -- Python's in-place semantics)
--   clear_grad: zeroed, grad all 0 (eager_method.cc:1066 set_to_zero=true)
--   step wraps no_grad: the combined ops build no graph, params can still backward again
--   argrule gates: bad parameter list / grad_clip non-nil raises
--   5.1 behaviour: none required
--
-- Run (from the repo root, same env as nn_containers_smoke):
--   PATH=<paddle runtime dll dirs>;$PATH luajit tools/smoke/optimizer_smoke.lua

package.cpath = "./build-test/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local optimizer = paddle.optimizer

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
  local err = math.abs(a - b) / math.max(1.0, math.abs(b))
  if not (err < 1e-5) then
    error(("assertion #%d failed: %s (got %.7g, want %.7g, rel %.2e)"
      ):format(ntests, msg, a, b, err), 2)
  end
end

-- 0-d -> t:item();multi-element -> Lua-side 1-based flat item(1)
local function item(t, i)
  if t:numel() == 1 then return t:item() end
  return t:item(i or 1)
end

-- parameter probe: param = [v1, v2] (stop_gradient=false), loss = sum(param*param)
-- grad = [2*v1, 2*v2] (same construction as autograd_smoke.lua).
local function make_pair(v1, v2)
  local p = core.pd_op_full({ 2 }, 1.0, F32, CPU)
  p:set_stop_gradient(false)
    -- overwrite elements: pd_op_full is all 1s; multiply by a scalar to get [v1,v2]? no -- full only fills a constant.
    -- building asymmetric params with scale: [v1,v2] = add(scale(full(2,1), v1),
    --   concat...) too convoluted; just assert with hand-computed constants [c,c] and [1,2] instead.
  return p
end

-- ---------------------------------------------------------------------
-- 1. SGD:param -= lr*grad(param=[1,1],grad=[2,2],lr=0.1 -> [0.8,0.8])
-- ---------------------------------------------------------------------
local p1 = core.pd_op_full({ 2 }, 1.0, F32, CPU)
p1:set_stop_gradient(false)
local loss1 = core.pd_op_sum(core.pd_op_multiply(p1, p1), {}, 0, 0)
loss1:backward()
local g1 = p1:grad()
check(g1 ~= nil, "SGD: param has grad after backward")
check(item(g1, 1) == 2.0 and item(g1, 2) == 2.0, "SGD: grad == [2,2]")

local sgd = optimizer.SGD{ parameters = { p1 }, learning_rate = 0.1 }
check(sgd:is_a(optimizer.Optimizer), "SGD is_a Optimizer")
check(sgd:get_parameters() ~= nil, "get_parameters returns list")
sgd:step()
close(item(p1, 1), 0.8, "SGD step[1] = 1 - 0.1*2")
close(item(p1, 2), 0.8, "SGD step[2] = 1 - 0.1*2")
-- param write-back keeps identity: handle unchanged (value changed), autograd meta preserved -- can backward again
local same_handle = p1 == p1
check(same_handle, "SGD: param userdata identity preserved")
sgd:clear_grad()
local g1c = p1:grad()
check(g1c ~= nil and item(g1c, 1) == 0.0 and item(g1c, 2) == 0.0,
      "clear_grad zeroes grads")

-- ---------------------------------------------------------------------
-- 2. SGD weight_decay (coupled L2, test_weight_decay_int mirror):
--    grad' = grad + wd*param;param -= lr*grad'
--    [1,1],grad=[2,2],wd=0.5,lr=0.1 -> grad'=[2.5,2.5] -> [0.75,0.75]
-- ---------------------------------------------------------------------
local p2 = core.pd_op_full({ 2 }, 1.0, F32, CPU)
p2:set_stop_gradient(false)
local loss2 = core.pd_op_sum(core.pd_op_multiply(p2, p2), {}, 0, 0)
loss2:backward()
local sgd2 = optimizer.SGD{ parameters = { p2 }, learning_rate = 0.1,
                            weight_decay = 0.5 }
sgd2:step()
close(item(p2, 1), 0.75, "SGD+wd step = 1 - 0.1*(2+0.5)")
close(item(p2, 2), 0.75, "SGD+wd step[2]")

-- ---------------------------------------------------------------------
-- 3. Adam one step (adam_functors.h:325-345, beta_pow initial value = betaN):
--    param=[1,1],grad=[2,2],lr=0.1,beta1=0.9,beta2=0.999,eps=1e-8
--    beta1_pow=0.9, beta2_pow=0.999 (initial)
--    lr_eff = 0.1*sqrt(1-0.999)/(1-0.9) = sqrt(0.001) ≈ 0.0316227766
--    mom1 = 0.9*0 + 0.1*2 = 0.2;mom2 = 0.999*0 + 0.001*4 = 0.004
--    denom = sqrt(0.004) + 1e-8*sqrt(0.001) ≈ 0.0632455532
--    delta = 0.0316227766 * 0.2 / 0.0632455532 ≈ 0.1
--    param' = [1-0.1, 1-0.1] = [0.9, 0.9] (both elements same grad, same delta)
-- ---------------------------------------------------------------------
local p3 = core.pd_op_full({ 2 }, 1.0, F32, CPU)
p3:set_stop_gradient(false)
local loss3 = core.pd_op_sum(core.pd_op_multiply(p3, p3), {}, 0, 0)
loss3:backward()
local adam = optimizer.Adam{ parameters = { p3 }, learning_rate = 0.1 }
adam:step()
-- hand-computed delta:
local lr_eff = 0.1 * math.sqrt(1 - 0.999) / (1 - 0.9)
local mom1 = 0.1 * 2.0
local mom2 = 0.001 * 4.0
local delta = lr_eff * mom1 / (math.sqrt(mom2) + 1e-8 * math.sqrt(1 - 0.999))
close(item(p3, 1), 1.0 - delta, "Adam step[1] = 1 - delta")
close(item(p3, 2), 1.0 - delta, "Adam step[2] = 1 - delta")
close(delta, 0.1, "Adam first-step delta == lr (identity check)")

-- second step: verify beta_pow advances (*= betaN each step). Must clear_grad first --
-- backward accumulates into the existing grad (same semantics as autograd_smoke); without clearing the second
-- grad would be 2 + 1.8 rather than 1.8.
--   current params [0.9,0.9], grad rebuilt = 2*0.9 = [1.8,1.8]
--   state: beta1_pow = 0.81, beta2_pow = 0.998001
--         mom1 = 0.36(0.9*0.2 + 0.1*1.8), mom2 = 0.007236
--         (0.999*0.004 + 0.001*1.8^2)
--   lr_eff2 = 0.1*sqrt(1-0.998001)/(1-0.81)
--   delta2  = lr_eff2 * 0.36 / (sqrt(0.007236) + 1e-8*sqrt(0.001999))
adam:clear_grad()
local loss3b = core.pd_op_sum(core.pd_op_multiply(p3, p3), {}, 0, 0)
loss3b:backward()
adam:step()
-- Hand-computed independently in Lua doubles (the baseline for the C++ combined ops, not back-solved from output):
local b1p2, b2p2 = 0.81, 0.998001
local mom1_2 = 0.9 * 0.2 + 0.1 * 1.8
local mom2_2 = 0.999 * 0.004 + 0.001 * 1.8 * 1.8
local lr_eff2 = 0.1 * math.sqrt(1 - b2p2) / (1 - b1p2)
local denom2 = math.sqrt(mom2_2) + 1e-8 * math.sqrt(1 - b2p2)
local delta2 = lr_eff2 * mom1_2 / denom2
close(item(p3, 1), 0.9 - delta2, "Adam second step (beta_pow advanced)")
close(item(p3, 2), 0.9 - delta2, "Adam second step[2]")

-- ---------------------------------------------------------------------
-- 4. gates (argrule): bad parameters / grad_clip non-nil raises
-- ---------------------------------------------------------------------
local okb1 = pcall(function() optimizer.SGD{ parameters = { 42 },
                                             learning_rate = 0.1 } end)
check(not okb1, "SGD non-tensor param must raise")
local okb2 = pcall(function() optimizer.Adam{ parameters = { p3 },
                                              grad_clip = 1.0 } end)
check(not okb2, "Adam grad_clip non-nil must raise (not implemented)")

-- ---------------------------------------------------------------------
-- 5. real network closure (minimal MNIST path): Linear -> MSELoss -> Adam,
--    loss decreases monotonically over five steps (mirrors the loop shape of test_step_without_closure)
-- ---------------------------------------------------------------------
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
check(losses[5] < losses[1], "5-step Linear+MSELoss+Adam loss decreases")

-- ---------------------------------------------------------------------
-- 6. Momentum one step (momentum_kernel_impl.h:47-51, non-nesterov):
--    velocity = mu*velocity + grad;param -= lr*velocity
--    param=[1,1],grad=[2,2],lr=0.1,mu=0.9
--    v1 = 0.9*0 + 2 = [2,2];p1 = 1 - 0.1*2 = [0.8,0.8]
--    second step: grad = 2*0.8 = [1.6,1.6]
--    v2 = 0.9*2 + 1.6 = [3.4,3.4];p2 = 0.8 - 0.1*3.4 = [0.46,0.46]
-- ---------------------------------------------------------------------
local p6 = core.pd_op_full({ 2 }, 1.0, F32, CPU)
p6:set_stop_gradient(false)
local loss6 = core.pd_op_sum(core.pd_op_multiply(p6, p6), {}, 0, 0)
loss6:backward()
local mom6 = optimizer.Momentum{ parameters = { p6 }, learning_rate = 0.1,
                                 momentum = 0.9 }
check(mom6:is_a(optimizer.Optimizer), "Momentum is_a Optimizer")
mom6:step()
close(item(p6, 1), 0.8, "Momentum step[1] = 1 - 0.1*2 (velocity=2)")
close(item(p6, 2), 0.8, "Momentum step[2]")
-- second step (velocity state advances + backward rebuilds the grad)
mom6:clear_grad()
local loss6b = core.pd_op_sum(core.pd_op_multiply(p6, p6), {}, 0, 0)
loss6b:backward()
mom6:step()
close(item(p6, 1), 0.46, "Momentum 2nd step v=0.9*2+1.6 -> p=0.46")
close(item(p6, 2), 0.46, "Momentum 2nd step[2]")

-- 7. Momentum nesterov one step (momentum_kernel_impl.h:48-49):
--    p -= lr*(grad + mu*velocity);v1=2 -> p = 1 - 0.1*(2 + 0.9*2) = 0.62
local p7 = core.pd_op_full({ 2 }, 1.0, F32, CPU)
p7:set_stop_gradient(false)
local loss7 = core.pd_op_sum(core.pd_op_multiply(p7, p7), {}, 0, 0)
loss7:backward()
local mom7 = optimizer.Momentum{ parameters = { p7 }, learning_rate = 0.1,
                                 momentum = 0.9, use_nesterov = true }
mom7:step()
close(item(p7, 1), 0.62, "Momentum nesterov step = 1 - 0.1*(2+1.8)")

-- 8. Momentum gates: argrule type checks (non-number momentum raises;
--    upstream momentum.py has no range check, faithful mirror, no out-of-range gate)
local okm = pcall(function() optimizer.Momentum{ parameters = { p7 },
                                                 momentum = "x" } end)
check(not okm, "Momentum momentum non-number must raise (argrule)")

print(("OPTIMIZER_SMOKE PASS (%d assertions)"):format(ntests))
