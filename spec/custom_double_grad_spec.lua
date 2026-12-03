-- busted port of tools/smoke/custom_double_grad_smoke.lua.
-- P16 leftover (16-cpp-extension.md sec.6): the official
-- test/custom_op/custom_tanh_op.cc (zero changes: PD_BUILD_OP +
-- PD_BUILD_GRAD_OP + PD_BUILD_DOUBLE_GRAD_OP) serves as the double-grad
-- acceptance:
--   y = tanh(x); dy/dx = 1 - y^2; d2y/dx2 = -2 y (1 - y^2)
--   x = 0.5 -> y = 0.46211715726000974, d1 = 0.7864477329657501,
--   d2 = -0.7268622 (the chain term 1-y^2 multiplies once more -- the
--   official kernel's dout_new = -2*dout*y*ddx with dout on the graph
--   being exactly 1-y^2).
-- Mechanism: the first-order grad is built with create_graph=true ->
-- differentiating it again makes RunCustomOpNode::run
-- (custom_operator_node.cc:311) build the double-grad node and dispatch
-- the user's second-order kernel. Runs on the CPU build; the compiled
-- extension is hash-cached in build-test (fast on re-runs).

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"

local function setgrad(t)
  t:set_stop_gradient(false)
  return t
end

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

describe("custom_tanh double grad (P16 leftover)", function()
  it("loads the official op and runs forward + both grad orders", function()
    local OFFICIAL = "E:/code/Paddle/test/custom_op/custom_tanh_op.cc"
    local ops = paddle.utils.cpp_extension.load{
      name = "cpp_ext_tanh",
      sources = { OFFICIAL },
    }
    assert(type(ops.custom_tanh) == "function", "custom_tanh not registered")

    -- forward: y = tanh(0.5)
    local x = setgrad(paddle.full{ {1}, 0.5 })
    local y = ops.custom_tanh(x)
    local yv = f32_at(y:to_host_bytes(), 1)
    assert(math.abs(yv - 0.46211715726000974) < 1e-6,
           ("tanh(0.5) ~= 0.4621 (got %g)"):format(yv))

    -- first order: create_graph=true keeps the grad graph for the second
    local seed = paddle.full{ {1}, 1.0 }
    local g1 = paddle.autograd.grad{ outputs = y, inputs = { x },
                                     grad_outputs = seed,
                                     create_graph = true }
    assert(type(g1) == "table" and #g1 == 1, "first grad returns 1 grad")
    local g1v = f32_at(g1[1]:to_host_bytes(), 1)
    assert(math.abs(g1v - 0.7864477329657501) < 1e-6,
           ("dy/dx = 1-y^2 ~= 0.78645 (got %g)"):format(g1v))

    -- second order: differentiate the first-order result again (w.r.t. x);
    -- upstream builds the fwd/bwd map automatically and dispatches the
    -- double-grad kernel
    local g2 = paddle.autograd.grad{ outputs = g1[1], inputs = { x },
                                     grad_outputs = seed }
    assert(type(g2) == "table" and #g2 == 1, "second grad returns 1 grad")
    local g2v = f32_at(g2[1]:to_host_bytes(), 1)
    assert(math.abs(g2v - (-0.7268622)) < 1e-5,
           ("d2y/dx2 = -2y(1-y^2) ~= -0.7268622 (got %g)"):format(g2v))
  end)
end)
