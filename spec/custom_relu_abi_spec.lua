-- busted port of tools/smoke/smoke_custom_relu.lua.
-- P16 custom-op core probe: verify a custom op DLL can be loaded
-- (core.load_custom_op -> the custom_op. prefixed PIR dialect + legacy
-- OpInfo) and executed forward through the raw C ABI
-- (core.custom_op_run, paddle_c.h Group 14). The DLL is prebuilt by the
-- repo-root build_test_custom_relu.cmd; if it is missing the describe is
-- not registered (the lanes SKIP pattern) -- run the cmd first.
--
-- PROCESS ISOLATION (why this runs in a child, like serialization_spec's
-- load phase): this DLL and the cpp_extension_spec's JIT-built DLL both
-- register the op name "custom_relu" into the process-global
-- OpMetaInfoMap. Loading both in ONE busted process makes the second
-- DLL's init fail (LoadLibrary error 1114). The standalone smokes never
-- met (one process each); the shared-process suite needs this split.

package.cpath = "./build-test/?.dll;" .. package.cpath

local DSO = "build-test/custom_relu.dll"
local DLL_OK = io.open(DSO, "rb") ~= nil
if not DLL_OK then
  print("custom_relu_abi_spec SKIP: " .. DSO
        .. " missing -- run build_test_custom_relu.cmd first")
end

-- the probe itself, as a standalone process script (inherits the runner
-- env: PATH/LUA_PATH/LUA_CPATH are absolute)
local CHILD_SCRIPT = [[
package.cpath = "./build-test/?.dll;" .. package.cpath
local core = require "paddle_core"
core.init()
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)
local function full(shape, v)
  return core.pd_op_full(shape, v, core.PD_DTYPE_FLOAT32, CPU)
end
local ops = core.load_custom_op("build-test/custom_relu.dll")
assert(ops.custom_relu ~= nil, "custom_relu registered")
local out = core.custom_op_run("custom_relu", { full({ 2, 3 }, -1.0) })
assert(type(out) == "table" and #out == 1,
       "custom_op_run did not return 1 output")
assert(out[1]:to_host_bytes():sub(1, 4) == string.char(0, 0, 0, 0),
       "relu(-1) == 0")
local out2 = core.custom_op_run("custom_relu", { full({ 2, 3 }, 0.5) })
assert(out2[1]:to_host_bytes():sub(1, 4) == string.char(0, 0, 0, 0x3f),
       "relu(0.5) == 0.5 (0x3f000000 LE)")
print("CUSTOM_RELU_ABI_PASS")
]]

if DLL_OK then
describe("custom op C ABI (pd_custom_op_run)", function()
  it("loads the prebuilt op DLL in a fresh process and runs it", function()
    local child = ".qwen/tmp/custom_relu_abi_check.lua"
    local f = assert(io.open(child, "wb"))
    f:write(CHILD_SCRIPT)
    f:close()
    local rc = os.execute("luajit " .. child)
    if type(rc) == "number" then
      assert(rc == 0, "custom_relu ABI probe exited " .. rc)
    else
      assert(rc == true, "custom_relu ABI probe failed")
    end
  end)
end)
end  -- DLL_OK gate
