-- busted port of tools/smoke/serialization_smoke.lua.
-- paddle.save / paddle.load -- single-tensor SaveTensor/LoadTensor wire
-- format (D19, 07-serialization.md sec.3.2/5). The acceptance demands a
-- RESTARTED-PROCESS read (a save may not depend on anything still in
-- memory), so this spec saves in-process and then verifies the round-trip
-- in a FRESH luajit child process launched via os.execute (the child
-- inherits the runner env: PATH/LUA_PATH/LUA_CPATH are already absolute).

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"

local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)
local F32 = core.PD_DTYPE_FLOAT32
local F64 = core.PD_DTYPE_FLOAT64

local TMP = ".qwen/tmp/serialization_spec"
local CHILD = TMP .. "_load_check.lua"

local function item(t)
  if t:numel() == 1 then
    return t:item()
  end
  return t:item(1)
end

-- the load half of the smoke, as a standalone process script
local LOAD_SCRIPT = [[
package.cpath = "./build-test/?.dll;" .. package.cpath
local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"
local F32 = core.PD_DTYPE_FLOAT32
local F64 = core.PD_DTYPE_FLOAT64
local TMP = ".qwen/tmp/serialization_spec"
local function item(t)
  if t:numel() == 1 then return t:item() end
  return t:item(1)
end
local a = paddle.load{ path = TMP .. "_a.tensor" }
assert(a:numel() == 6 and a.ndim == 2, "a numel/ndim")
assert(tostring(a.dtype) == "float32", "a dtype float32")
local shp = a:shape()
assert(shp[1] == 2 and shp[2] == 3, "a shape 2x3")
assert(math.abs(item(a) - 8.5) < 1e-6, "a value 8.5 (overwrite applied)")
local b = paddle.load{ path = TMP .. "_b.tensor" }
assert(b:numel() == 1 and tostring(b.dtype) == "float64", "b dtype float64")
assert(math.abs(item(b) - 3.25) < 1e-12, "b value exact")
print("SERIALIZATION_LOAD_PHASE PASS")
]]

describe("paddle.save / paddle.load", function()
  it("save phase: builds tensors, saves them, applies overwrite", function()
    local x = core.pd_op_full({2, 3}, 7.0, F32, cpu)
    paddle.save{ obj = x, path = TMP .. "_a.tensor" }
    local s = core.pd_op_full({1}, 3.25, F64, cpu)
    paddle.save{ obj = s, path = TMP .. "_b.tensor" }
    local x2 = core.pd_op_full({2, 3}, 8.5, F32, cpu)
    paddle.save{ obj = x2, path = TMP .. "_a.tensor", overwrite = true }
  end)

  it("a restarted process reads the saved file back", function()
    local f = assert(io.open(CHILD, "wb"))
    f:write(LOAD_SCRIPT)
    f:close()
    local rc = os.execute("luajit " .. CHILD)
    if type(rc) == "number" then
      assert(rc == 0, "restarted-process load phase exited " .. rc)
    else
      assert(rc == true, "restarted-process load phase failed")
    end
  end)

  it("error paths, then the error slot is clean afterwards", function()
    local okerr, err = pcall(paddle.load, { path = TMP .. "_nope.tensor" })
    assert(not okerr, "load of missing file errors")
    local msg1 = tostring(err)
    assert(msg1:find("open") ~= nil or msg1:find("Load") ~= nil,
           "missing-file message mentions the failing step")
    local okbad, errbad = pcall(paddle.save,
                                { obj = 42, path = TMP .. "_x.tensor" })
    assert(not okbad, "save of non-tensor errors")
    assert(tostring(errbad):find("tensor") ~= nil, "bad-save names tensors")
    local w = paddle.load{ path = TMP .. "_a.tensor" }
    assert(math.abs(item(w) - 8.5) < 1e-6, "load fine after errors")
  end)

  -- ③ (2026-12-04): the module-level save/load are argrule contracts; the
  -- state_dict hint survives as a Lua error, and the positional Python
  -- forms (save(obj, path) / load(path)) parse too.
  it("contracts: missing slots, unknown keys, and the state_dict hint",
  function()
    local x = core.pd_op_full({1}, 1.0, F32, cpu)
    local ok1, e1 = pcall(paddle.save, { obj = x })
    assert(not ok1 and tostring(e1):find("missing argument 'path'", 1, true),
      "save missing path: " .. tostring(e1))
    local ok2, e2 = pcall(paddle.load, {})
    assert(not ok2 and tostring(e2):find("missing argument 'path'", 1, true),
      "load missing path: " .. tostring(e2))
    local ok3, e3 = pcall(paddle.save, { obj = { 1 }, path = TMP .. "_t.tensor" })
    assert(not ok3 and tostring(e3):find("lua-pickle lands with P9/M2", 1, true),
      "state_dict hint kept: " .. tostring(e3))
    local ok4, e4 = pcall(paddle.load, 5)
    assert(not ok4 and tostring(e4):find("bad argument #1 'path'", 1, true),
      "load(5): " .. tostring(e4))
    local ok5, e5 = pcall(paddle.save,
                          { obj = x, path = TMP .. "_t.tensor", junk = 1 })
    assert(not ok5 and tostring(e5):find("unknown argument 'junk'", 1, true),
      "unknown key: " .. tostring(e5))
  end)
end)
