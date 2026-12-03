-- busted port of tools/smoke/smoke_custom_backward.lua.
-- P16 EAGER autograd acceptance (16-cpp-extension.md #2: "the same op's
-- backward is correct, can join backward()"): the official custom_linear
-- op (PD_BUILD_OP + PD_BUILD_GRAD_OP, source ZERO-modified):
--   out = custom_linear(X, W, B) = matmul(X, W) + B
--   dX = grad @ W^T, dW = X^T @ grad, dB = sum(grad, axis=0)
-- The Lua face routes custom ops through the EAGER C ABI
-- (pd_custom_op_eager_run) so setgrad inputs build a RunCustomOpNode;
-- paddle.autograd.grad{} then runs the user's kernel via egr::Backward.
-- Gated on the official source existing (the lanes SKIP pattern).

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local SRC = "E:/code/Paddle/test/custom_op/custom_linear_op.cc"
local SRC_OK = io.open(SRC, "rb") ~= nil
if not SRC_OK then
  print("custom_backward_spec SKIP: " .. SRC .. " not found")
end

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"
local cpp_extension = paddle.utils.cpp_extension
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)

local function setgrad(t)
  t:set_stop_gradient(false)
  return t
end

-- f32 LE decode, pure Lua 5.1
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

-- f32 tensor from Lua values: IEEE-754 encode LE by hand (5.1 has no
-- string.pack / bit lib)
local function from_lua(shape, vals)
  local bytes = {}
  for _, v in ipairs(vals) do
    local sign = v < 0 and 1 or 0
    if v < 0 then v = -v end
    local exp, mant
    if v == 0 then
      exp, mant = 0, 0
    else
      exp = math.floor(math.log(v) / math.log(2)) + 127
      local m = v / 2 ^ (exp - 127)
      mant = math.floor((m - 1) * 8388608 + 0.5)
      if mant >= 8388608 then
        mant = mant - 8388608
        exp = exp + 1
      end
    end
    if exp > 254 then exp = 254 end
    local bits = sign * 2147483648 + exp * 8388608 + mant
    bytes[#bytes + 1] = string.char(bits % 256,
                                    math.floor(bits / 256) % 256,
                                    math.floor(bits / 65536) % 256,
                                    math.floor(bits / 16777216) % 256)
  end
  return core.from_host_bytes(table.concat(bytes), shape,
                              core.PD_DTYPE_FLOAT32, CPU)
end

if SRC_OK then
describe("custom op eager backward (P16 acceptance #2)", function()
  it("custom_linear forward + hand-computed dX/dW/dB", function()
    local ops = cpp_extension.load{
      name = "cpp_ext_linear",
      sources = { SRC },
    }
    local fn = ops.custom_linear
    assert(type(fn) == "function", "custom_linear callable registered")
    -- X [2,3], W [3,2], B [2]
    local x = setgrad(from_lua({ 2, 3 }, { 1, 2, 3, 4, 5, 6 }))
    local w = setgrad(from_lua({ 3, 2 }, { 1, 0, 0, 1, 0.5, 0.5 }))
    local b = setgrad(from_lua({ 2 }, { 0.1, -0.1 }))
    local y = fn(x, w, b)
    assert(type(y) == "userdata", "eager forward returns a Tensor")
    -- y = X@W + B: row0 = [2.5, 3.5] + B => [2.6, 3.4]
    local yb = y:to_host_bytes()
    assert(math.abs(f32_at(yb, 1) - 2.6) < 1e-5, "y[0,0] ~ 2.6")
    assert(math.abs(f32_at(yb, 5) - 3.4) < 1e-5, "y[0,1] ~ 3.4")
    -- backward: seed grad = ones [2,2]
    local seed = core.pd_op_full({ 2, 2 }, 1.0, core.PD_DTYPE_FLOAT32, CPU)
    local grads = paddle.autograd.grad{ outputs = y, inputs = { x, w, b },
                                        grad_outputs = seed }
    assert(type(grads) == "table" and #grads == 3, "grad returns 3 grads")
    local gx, gw, gb = grads[1], grads[2], grads[3]
    -- dX = grad @ W^T = ones -> [1, 1, 1] per row
    local gxb = gx:to_host_bytes()
    assert(math.abs(f32_at(gxb, 1) - 1) < 1e-5, "gX[0,0] == 1")
    assert(math.abs(f32_at(gxb, 9) - 1) < 1e-5, "gX[0,2] == 1")
    -- dW = X^T @ grad: dW[0,0] = 1+4 = 5; dW[2,0] = 3+6 = 9
    local gwb = gw:to_host_bytes()
    assert(math.abs(f32_at(gwb, 1) - 5) < 1e-5, "gW[0,0] == 5")
    assert(math.abs(f32_at(gwb, 17) - 9) < 1e-5, "gW[2,0] == 9")
    -- dB = sum over rows of grad = [2, 2]
    local gbb = gb:to_host_bytes()
    assert(math.abs(f32_at(gbb, 1) - 2) < 1e-4, "gB[0] == 2")
    assert(math.abs(f32_at(gbb, 5) - 2) < 1e-4, "gB[1] == 2")
  end)
end)
end  -- SRC_OK gate
