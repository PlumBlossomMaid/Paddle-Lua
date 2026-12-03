-- busted port of tools/smoke/autograd_smoke.lua.
-- paddle.autograd: backward / grad / no_grad / set_grad_enabled /
-- accumulation. Covers 06-autograd.md sec.5 acceptance: 2-layer hand-computed
-- grad to 1e-6, grad == backward, no_grad error-restore, no_grad
-- stop_gradient, accumulation without clear_grad.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local autograd = require "paddle.autograd"

local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)
local F32 = core.PD_DTYPE_FLOAT32

-- first element as scalar (0-d -> C++ item(); multi-element -> Lua-side
-- 1-based flat item(1); C++ item() rejects numel!=1, so the Lua path must
-- be used for gradient tensors which keep x's shape).
local function item(t)
  if t:numel() == 1 then
    return t:item()
  end
  return t:item(1)
end

-- loss = sum(x * x); for x = [3,3] -> 18, d loss/d x = 2x = [6,6]
local function sumsq(v)
  local x = core.pd_op_full({2}, v, F32, cpu)
  x:set_stop_gradient(false)
  local loss = core.pd_op_sum(core.pd_op_multiply(x, x), {}, 0, 0)
  return x, loss
end

describe("paddle.autograd", function()
  it("Tensor:backward with a hand-computed grad", function()
    local x, loss = sumsq(3.0)
    assert(loss:ndim() == 0, "loss is 0-d")
    assert(math.abs(item(loss) - 18.0) < 1e-6, "loss == 18")
    loss:backward()
    local gx = x:grad()
    assert(gx ~= nil, "x has grad after backward")
    assert(math.abs(item(gx) - 6.0) < 1e-6 and gx:numel() == 2,
           "d loss/d x = [6,6]")
  end)

  it("paddle.autograd.backward == Tensor:backward", function()
    local x, loss = sumsq(3.0)
    autograd.backward{ tensors = { loss } }
    assert(math.abs(item(x:grad()) - 6.0) < 1e-6,
           "autograd.backward == backward")
  end)

  it("paddle.autograd.grad does not accumulate onto .grad", function()
    local x, loss = sumsq(3.0)
    local grads = autograd.grad{ outputs = { loss }, inputs = { x } }
    assert(type(grads) == "table" and #grads == 1, "grad returns list")
    assert(math.abs(item(grads[1]) - 6.0) < 1e-6, "grad[1] == 6")
    assert(x:grad() == nil, "grad() does NOT accumulate onto .grad")
  end)

  it("no_grad: disabled inside, restored after, stop_gradient true", function()
    assert(autograd.is_grad_enabled(), "grad enabled by default")
    local x = core.pd_op_full({2}, 3.0, F32, cpu)
    x:set_stop_gradient(false)
    local inner_stop
    autograd.no_grad(function()
      assert(not autograd.is_grad_enabled(), "disabled inside no_grad")
      local z = core.pd_op_multiply(x, x)
      inner_stop = z:stop_gradient()
    end)
    assert(inner_stop, "no_grad result has stop_gradient == true")
    assert(autograd.is_grad_enabled(), "restored after no_grad exit")
  end)

  it("no_grad error path restores the grad state", function()
    local okerr = pcall(autograd.no_grad, function() error("boom") end)
    assert(not okerr, "error propagates")
    assert(autograd.is_grad_enabled(), "grad state restored after error")
  end)

  it("set_grad_enabled / is_grad_enabled round trip", function()
    autograd.set_grad_enabled(false)
    assert(not autograd.is_grad_enabled(), "disabled")
    autograd.set_grad_enabled(true)
    assert(autograd.is_grad_enabled(), "re-enabled")
  end)

  it("accumulation: two backward without clear_grad doubles the grad", function()
    local x = core.pd_op_full({2}, 2.0, F32, cpu)
    x:set_stop_gradient(false)
    local loss = core.pd_op_sum(core.pd_op_multiply(x, x), {}, 0, 0)
    loss:backward{ retain_graph = true }   -- d/dx = 2x = [4,4]
    assert(math.abs(item(x:grad()) - 4.0) < 1e-6, "first backward 4")
    loss:backward()                        -- no retain: graph freed, grad +=
    assert(math.abs(item(x:grad()) - 8.0) < 1e-6, "accumulated to 8")
  end)

  it("stop_gradient setter/getter surface", function()
    local xi = core.pd_op_full({2}, 1.0, F32, cpu)
    assert(xi:stop_gradient(), "fresh tensor stops gradient by default")
    xi:set_stop_gradient(false)
    assert(not xi:stop_gradient(), "set_stop_gradient(false) works")
    xi:set_stop_gradient(true)
    assert(xi:grad() == nil,
           "stop_gradient tensor has nil grad (06-autograd.md sec.4 4)")
  end)

  -- ③ (2026-12-04): the module functions are argrule contracts; misuse
  -- gets a Lua error + usage block instead of a silent wrong call.
  it("type-checks / rejects unknown keys across the module surface",
  function()
    local ok1, e1 = pcall(autograd.backward, 5)
    assert(not ok1 and tostring(e1):find("bad argument #1 'tensors'", 1, true),
      "backward(5): " .. tostring(e1))
    local x = core.pd_op_full({2}, 2.0, F32, cpu)
    x:set_stop_gradient(false)
    local loss = core.pd_op_sum(core.pd_op_multiply(x, x), {}, 0, 0)
    local ok2, e2 = pcall(autograd.backward,
                          { tensors = loss, junk = 1 })
    assert(not ok2 and tostring(e2):find("unknown argument 'junk'", 1, true),
      "unknown key rejected: " .. tostring(e2))
    local ok3, e3 = pcall(autograd.grad, { outputs = loss })
    assert(not ok3 and tostring(e3):find("missing argument 'inputs'", 1, true),
      "grad missing inputs: " .. tostring(e3))
    local ok4, e4 = pcall(autograd.no_grad, 5)
    assert(not ok4 and tostring(e4):find("bad argument #1 'fn'", 1, true),
      "no_grad(5): " .. tostring(e4))
    local ok5, e5 = pcall(autograd.is_grad_enabled, 1)
    assert(not ok5 and tostring(e5):find("too many arguments", 1, true),
      "is_grad_enabled(1): " .. tostring(e5))
  end)

  it("set_grad_enabled keeps Python truthiness for 0/1", function()
    autograd.set_grad_enabled(0)
    assert(not autograd.is_grad_enabled(), "0 disables (Python truthiness)")
    autograd.set_grad_enabled(1)
    assert(autograd.is_grad_enabled(), "1 enables")
  end)
end)
