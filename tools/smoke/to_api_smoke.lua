-- tools/smoke/to_api_smoke.lua
-- Tensor.to/cpu/cuda/pin_memory + device.get_device/set_device alignment
-- with Python paddle 3.5 (verified refs in tensor.lua header).
package.cpath = "./build-test/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local P = require "paddle"
local dtype_mod = require "paddle.dtype"

-- ---- place / dtype attributes --------------------------------------
local a = P.ones{2,2}
assert(dtype_mod.to_name(a:dtype()) == "float32",
  "a:dtype(): " .. tostring(dtype_mod.to_name(a:dtype())))
assert(tostring(a.place) == "Place(cpu)", "a.place: " .. tostring(a.place))

-- ---- to(device) same device -> self ---------------------------------
assert(a:to("cpu") == a, "to(cpu) returns self")

-- ---- to(dtype) --------------------------------------------------------
local c = a:to("float64")
assert(tostring(c):match("float64"), "to(float64): " .. tostring(c))
assert(dtype_mod.to_name(a:dtype()) == "float32", "source dtype unchanged")

-- ---- to(device, dtype) ----------------------------------------------
local d = a:to("cpu", "int32")
assert(tostring(d):match("int32"), "to(cpu,int32): " .. tostring(d))

-- ---- to(otherTensor) -------------------------------------------------
local e = c:to(a)   -- other's place=cpu dtype=float32
assert(tostring(e):match("float32"), "to(other): " .. tostring(e))

-- ---- cpu() on cpu -> self --------------------------------------------
assert(a:cpu() == a, "cpu() returns self on cpu tensor")

-- ---- cuda() on CPU build -> explicit error ---------------------------
local okc, errc = pcall(function() return a:cuda() end)
assert(not okc, "cuda() must fail on CPU build")
assert(tostring(errc):match("No available device found"),
  "cuda() err: " .. tostring(errc))

-- ---- pin_memory() on CPU build -> explicit error ---------------------
local okp = pcall(function() return a:pin_memory() end)
assert(not okp, "pin_memory() must fail on CPU build")

-- ---- device defaults --------------------------------------------------
assert(P.device.get_device() == "cpu", "default device: "
  .. tostring(P.device.get_device()))
assert(P.device.is_compiled_with_cuda() == false, "is_compiled_with_cuda")
-- top-level form (top-level export at python/paddle/__init__.py:323, dtype-device.md:63)
assert(P.is_compiled_with_cuda() == false, "top-level is_compiled_with_cuda")

-- ---- set_device("gpu") on CPU build -> not-compiled error ------------
local okg, errg = pcall(P.device.set_device, "gpu")
assert(not okg, "set_device('gpu') must fail on CPU build")
assert(tostring(errg):match("not compiled with CUDA"),
  "set_device err: " .. tostring(errg))

-- ---- set_device(invalid) -> format-list error -------------------------
local okb, errb = pcall(P.device.set_device, "bad_device")
assert(not okb, "set_device(bad) must fail")
assert(tostring(errb):match("The device must be a string"),
  "bad device err: " .. tostring(errb))

-- ---- set_device("cpu") ok, returns Place ------------------------------
local plc = P.device.set_device("cpu")
assert(tostring(plc) == "Place(cpu)", "set_device returns Place: "
  .. tostring(plc))
assert(P.device.get_device() == "cpu", "get_device after set")

-- ---- unknown attribute error: no slice hint --------------------------
local oko, erro = pcall(function() return a.nonsense_method end)
assert(not oko, "unknown attr must error")
assert(not tostring(erro):match("slice"), "no slice example in: "
  .. tostring(erro))
assert(tostring(erro):match("nonsense_method"), "error names the attr: "
  .. tostring(erro))

-- ---- creation APIs land on the default device ------------------------
local z = P.zeros{2,2}
assert(tostring(z):find("Place(cpu)", 1, true), "zeros on default device: "
  .. tostring(z):sub(1, 60))
P.device.set_device("cpu")
local o = P.ones{2,2}
assert(tostring(o):find("Place(cpu)", 1, true), "ones after set_device: "
  .. tostring(o):sub(1, 60))
local f = P.full({2,2}, 7)
assert(tostring(f):find("Place(cpu)", 1, true) and tostring(f):match("7"),
  "full on default device: " .. tostring(f):sub(1, 60))

print("TO_API_SMOKE PASS")
