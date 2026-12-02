-- tools/smoke/custom_double_grad_smoke.lua -- P16 leftover: double-grad map
-- 16-cpp-extension.md sec.6 "left for a smoke with a double-grad op" -- the official
-- test/custom_op/custom_tanh_op.cc (zero changes: PD_BUILD_OP + PD_BUILD_GRAD_OP +
-- PD_BUILD_DOUBLE_GRAD_OP) serves as the smoke here:
--
--   y = tanh(x);  dy/dx = 1 - y^2;  d2y/dx2 = -2 y (1 - y^2)
--   x = 0.5 -> y = 0.46211715726000974
--      first order  = 1 - y^2        = 0.7864477329657501
--      second order = -2 y (1 - y^2) = -0.7268622
--   (not -2y = -0.92423 -- the chain term 1-y^2 multiplies once more;
--    in the official kernel dout_new = -2*dout*y*ddx, and dout on the graph is exactly
--    1-y^2, so the measured -0.726862 matches the hand computation)
--
-- mechanism: the first-order grad builds a graph with create_graph=true -> the graph's RunCustomOpNode
-- backward; differentiating the first-order result again makes upstream RunCustomOpNode::run
-- (custom_operator_node.cc:311) call ConstructFwdAndBwdMap automatically and build a
-- RunCustomOpDoubleGradNode -> run_custom_op_impl(vec_map[2]) running the user's
-- second-order kernel. This smoke proves the whole C ABI path (pd_grad create_graph) works.
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path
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

local OFFICIAL = "E:/code/Paddle/test/custom_op/custom_tanh_op.cc"
local ops = paddle.utils.cpp_extension.load{
  name = "cpp_ext_tanh",
  sources = { OFFICIAL },
}
assert(type(ops.custom_tanh) == "function", "custom_tanh not registered")

local x = setgrad(paddle.full{ {1}, 0.5 })
local y = ops.custom_tanh(x)
local yv = f32_at(y:to_host_bytes(), 1)
assert(math.abs(yv - 0.46211715726000974) < 1e-6,
       ("tanh(0.5) ~= 0.4621 (got %g)"):format(yv))

local seed = paddle.full{ {1}, 1.0 }
-- first order: create_graph=true keeps the grad graph so the second order can differentiate
local g1 = paddle.autograd.grad{ outputs = y, inputs = { x },
                                 grad_outputs = seed, create_graph = true }
assert(type(g1) == "table" and #g1 == 1, "first grad returns 1 grad")
local g1v = f32_at(g1[1]:to_host_bytes(), 1)
assert(math.abs(g1v - 0.7864477329657501) < 1e-6,
       ("dy/dx = 1-y^2 ~= 0.78645 (got %g)"):format(g1v))

-- second order: differentiate the first-order result again (w.r.t. x itself); upstream should,
-- inside RunCustomOpNode::run, build the fwd/bwd map automatically and dispatch the double-grad kernel
local g2 = paddle.autograd.grad{ outputs = g1[1], inputs = { x },
                                 grad_outputs = seed }
assert(type(g2) == "table" and #g2 == 1, "second grad returns 1 grad")
local g2v = f32_at(g2[1]:to_host_bytes(), 1)
assert(math.abs(g2v - (-0.7268622)) < 1e-5,
       ("d2y/dx2 = -2y(1-y^2) ~= -0.7268622 (got %g)"):format(g2v))

print(("CUSTOM_DOUBLE_GRAD_SMOKE PASS (3 assertions: tanh=%.7f, "
  .. "dx=%.7f, ddx=%.7f) -- official custom_tanh_op.cc zero-modified")
  :format(yv, g1v, g2v))
