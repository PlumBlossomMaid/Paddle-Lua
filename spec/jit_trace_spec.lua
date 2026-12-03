-- busted port of tools/smoke/jit_trace_smoke.lua.
-- paddle.jit.trace (P15-A, M3 4.1), the full Lua face over the generated
-- trace branches: recording an MLP (weights auto-fed as constants, the
-- declared input replaceable), bitwise replay on the example input and a
-- FRESH input, the item()-during-trace error + cleanup, the arity error,
-- the trace-off state after finish(), and save() writing the PIR
-- inference artifact (M3 gate: Python jit.load reads it back).

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
local paddle = require "paddle"

local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)
local function full(shape, v)
  return core.pd_op_full(shape, v, core.PD_DTYPE_FLOAT32, CPU)
end

-- matmul -> add -> relu; w/b captured by the closure (auto-feeds)
local w = core.pd_op_full({ 3, 4 }, 1, core.PD_DTYPE_FLOAT32, CPU)
local b = core.pd_op_full({ 4 }, -1, core.PD_DTYPE_FLOAT32, CPU)
local function mlp(x)
  local h = core.pd_op_matmul(x, w, 0, 0)
  local z = core.pd_op_add(h, b)
  return core.pd_op_relu(z)
end

local x1 = full({ 2, 3 }, 1)
local x2 = full({ 2, 3 }, 2)
-- eager references (no trace active yet)
local e1 = mlp(x1)
local e2 = mlp(x2)

describe("paddle.jit.trace", function()
  it("returns a callable table with save()", function()
    local traced = paddle.jit.trace(mlp, x1)
    local traced_mt = getmetatable(traced)
    assert(type(traced) == "table" and type(traced.save) == "function"
           and traced_mt ~= nil and traced_mt.__call ~= nil,
           "trace returns a callable table with save()")
  end)

  it("replays bitwise-equal on the example and a fresh input", function()
    local traced = paddle.jit.trace(mlp, x1)
    assert(traced(x1):to_host_bytes() == e1:to_host_bytes(),
           "traced(x1) == eager(x1)")
    local r2 = traced(x2)
    assert(r2:to_host_bytes() == e2:to_host_bytes(),
           "traced(x2) == eager(x2) (input substitution)")
    -- deterministic sanity: x2=2s -> matmul 6s -> add 5s -> relu 5
    assert(math.abs(r2:item(1) - 5.0) < 1e-6,
           ("expected 5.0, got %s"):format(tostring(r2:item(1))))
  end)

  it("errors on item() during recording and cleans the trace up", function()
    local ok, err = pcall(function()
      return paddle.jit.trace(function(x)
        if x:item() > 0 then return x end
        return core.pd_op_relu(x)
      end, x1)
    end)
    assert(not ok, "item() during trace did not error")
    assert(tostring(err):find("freeze") ~= nil,
           "item-during-trace error should name the freeze hazard, got: "
           .. tostring(err))
    assert(not core.trace_is_active(),
           "failed trace left the active-trace slot set")
  end)

  it("a wrong input arity raises a clean Lua error", function()
    local traced = paddle.jit.trace(mlp, x1)
    local ok2, err2 = pcall(traced, x1, x2)
    assert(not ok2 and tostring(err2):find("expects 1 input") ~= nil,
           "arity error missing, got: " .. tostring(err2))
  end)

  it("after finish(), eager ops do not record (second trace is clean)", function()
    local traced2 = paddle.jit.trace(mlp, x1)
    local r3 = traced2(x2)
    assert(r3:to_host_bytes() == e2:to_host_bytes(),
           "second trace disagrees with eager")
  end)

  it("save() writes the PIR artifact + the reference output", function()
    local traced = paddle.jit.trace(mlp, x1)
    traced.save("build-test/lua_mlp")
    local fjson = io.open("build-test/lua_mlp.json", "rb")
    local fparams = io.open("build-test/lua_mlp.pdiparams", "rb")
    assert(fjson ~= nil and fparams ~= nil,
           "save() did not write both files")
    if fjson then fjson:close() end
    if fparams then fparams:close() end
    -- reference output for the Python readback step (py_jit_readback.py)
    local out2 = traced(x2)
    local ref = io.open("build-test/lua_mlp.out.bin", "wb")
    ref:write(out2:to_host_bytes())
    ref:close()
  end)
end)
