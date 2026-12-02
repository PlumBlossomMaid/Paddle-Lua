-- tools/smoke/smoke_custom_relu.lua -- P16 custom-op core probe
-- goal: verify a custom op DLL can be loaded (pd_load_op_meta_info), registered into the
-- custom_op. prefixed PIR dialect, and executed forward through the C ABI
-- (pd_custom_op_run, paddle_c.h Group 14).
--
-- first compile custom_relu_op.cc externally into custom_relu.dll
-- (see build_test.cmd), then:
--   1. core.load_custom_op(dso)   -> {op_name -> true}
--   2. core.custom_op_run("custom_relu", {x}) -> {y}, compare with relu
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()

local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)
local function full(shape, v)
  return core.pd_op_full(shape, v, core.PD_DTYPE_FLOAT32, CPU)
end

local DSO = "build-test/custom_relu.dll"
local f = io.open(DSO, "rb")
if not f then
  print(("SMOKE SKIP: %s missing -- run the build step first"):format(DSO))
  os.exit(77)
end
f:close()

-- 1. load (registered into the custom_op. dialect + legacy OpInfo)
local ops = core.load_custom_op(DSO)
local opnames = {}
for k in pairs(ops) do opnames[#opnames + 1] = k end
table.sort(opnames)
print("loaded ops:", table.concat(opnames, ", "))
if not ops.custom_relu then
  print("SMOKE FAIL: custom_relu not registered")
  os.exit(1)
end

-- 2. relu numeric comparison: core.custom_op_run(op, {x}) -> {y}
local x = full({ 2, 3 }, -1.0)
local x2 = full({ 2, 3 }, 0.5)
local out = core.custom_op_run("custom_relu", { x })
if type(out) ~= "table" or #out ~= 1 then
  print("SMOKE FAIL: custom_op_run did not return 1 output")
  os.exit(1)
end
local y = out[1]
local out2 = core.custom_op_run("custom_relu", { x2 })
local y2 = out2[1]

-- expected: relu(-1) = 0, relu(0.5) = 0.5 (0x3f000000, little-endian 00 00 00 3f)
local fb = y:to_host_bytes():sub(1, 4)
local fb2 = y2:to_host_bytes():sub(1, 4)
local zero = string.char(0, 0, 0, 0)
local half = string.char(0, 0, 0, 0x3f) -- 0.5 = 0x3f000000, little-endian 00 00 00 3f
local ok1 = fb == zero
local ok2 = fb2 == half
print(("relu(-1)=0: %s  relu(0.5)=0.5: %s"):format(
  ok1 and "YES" or ("no got %02x %02x %02x %02x"):format(fb:byte(1), fb:byte(2), fb:byte(3), fb:byte(4)),
  ok2 and "YES" or ("no got %02x %02x %02x %02x"):format(fb2:byte(1), fb2:byte(2), fb2:byte(3), fb2:byte(4))))

if ok1 and ok2 then
  print("SMOKE PASS: custom_relu forward OK (2 assertions)")
  os.exit(0)
else
  print("SMOKE FAIL")
  os.exit(1)
end