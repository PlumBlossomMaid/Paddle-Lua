-- busted port of tools/smoke/to_api_smoke.lua.
-- Tensor.to/cpu/cuda/pin_memory + device.get_device/set_device alignment with
-- Python paddle 3.5 (refs in the tensor.lua header).

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local P = require "paddle"
local dtype_mod = require "paddle.dtype"

describe("paddle Tensor.to / device", function()
  it("exposes place/dtype attributes", function()
    local a = P.ones{ 2, 2 }
    assert(dtype_mod.to_name(a:dtype()) == "float32",
      "a:dtype(): " .. tostring(dtype_mod.to_name(a:dtype())))
    assert(tostring(a.place) == "Place(cpu)", "a.place: " .. tostring(a.place))
  end)

  it("converts with to(device) / to(dtype) / to(device,dtype) / to(other)", function()
    local a = P.ones{ 2, 2 }
    assert(a:to("cpu") == a, "to(cpu) returns self")
    local c = a:to("float64")
    assert(tostring(c):match("float64"), "to(float64): " .. tostring(c))
    assert(dtype_mod.to_name(a:dtype()) == "float32", "source dtype unchanged")
    local d = a:to("cpu", "int32")
    assert(tostring(d):match("int32"), "to(cpu,int32): " .. tostring(d))
    local e = c:to(a)   -- other's place=cpu dtype=float32
    assert(tostring(e):match("float32"), "to(other): " .. tostring(e))
  end)

  it("cpu() is self on a cpu tensor; cuda()/pin_memory() error on a CPU build", function()
    local a = P.ones{ 2, 2 }
    assert(a:cpu() == a, "cpu() returns self on cpu tensor")
    local okc, errc = pcall(function() return a:cuda() end)
    assert(not okc, "cuda() must fail on CPU build")
    assert(tostring(errc):match("No available device found"),
      "cuda() err: " .. tostring(errc))
    local okp = pcall(function() return a:pin_memory() end)
    assert(not okp, "pin_memory() must fail on CPU build")
  end)

  it("defaults the device to cpu and reports the CUDA build flag", function()
    assert(P.device.get_device() == "cpu",
      "default device: " .. tostring(P.device.get_device()))
    assert(P.device.is_compiled_with_cuda() == false, "is_compiled_with_cuda")
    -- top-level form (python/paddle/__init__.py:323, dtype-device.md:63)
    assert(P.is_compiled_with_cuda() == false,
      "top-level is_compiled_with_cuda")
  end)

  it("rejects set_device('gpu')/bad device on a CPU build and accepts cpu", function()
    local okg, errg = pcall(P.device.set_device, "gpu")
    assert(not okg, "set_device('gpu') must fail on CPU build")
    assert(tostring(errg):match("not compiled with CUDA"),
      "set_device err: " .. tostring(errg))
    local okb, errb = pcall(P.device.set_device, "bad_device")
    assert(not okb, "set_device(bad) must fail")
    assert(tostring(errb):match("The device must be a string"),
      "bad device err: " .. tostring(errb))
    local plc = P.device.set_device("cpu")
    assert(tostring(plc) == "Place(cpu)",
      "set_device returns Place: " .. tostring(plc))
    assert(P.device.get_device() == "cpu", "get_device after set")
  end)

  it("errors on an unknown attribute without a slice hint", function()
    local a = P.ones{ 2, 2 }
    local oko, erro = pcall(function() return a.nonsense_method end)
    assert(not oko, "unknown attr must error")
    assert(not tostring(erro):match("slice"),
      "no slice example in: " .. tostring(erro))
    assert(tostring(erro):match("nonsense_method"),
      "error names the attr: " .. tostring(erro))
  end)

  it("takes the named options table (argrule self form)", function()
    local a = P.ones{ 2, 2 }
    local c = a:to{ dtype = "float64" }
    assert(tostring(c):match("float64"), "to{dtype}: " .. tostring(c))
    local d = a:to{ device = "cpu", dtype = "int32" }
    assert(tostring(d):match("int32"), "to{device,dtype}: " .. tostring(d))
    assert(a:to{ device = "cpu" } == a, "to{device} on cpu is self")
    -- mixed table: positional target + named blocking
    local e = a:to{ "float32", blocking = false }
    assert(tostring(e):match("float32"), "mixed table: " .. tostring(e))
  end)

  it("type-checks to() slots and nudges ':' on a dot call", function()
    local a = P.ones{ 2, 2 }
    local ok1, e1 = pcall(function() return a:to(42) end)
    assert(not ok1 and tostring(e1):find("bad argument #2 'device'", 1, true),
      "to(42) type check: " .. tostring(e1))
    local ok2, e2 = pcall(function() return a:to("float64", "x") end)
    assert(not ok2 and tostring(e2):find("blocking (a bool)", 1, true),
      "to(dtype, 'x') blocking check: " .. tostring(e2))
    local ok3, e3 = pcall(function() return a.to("cpu") end)
    assert(not ok3 and tostring(e3):find("method calls use ':'", 1, true),
      "dot call nudges ':': " .. tostring(e3))
  end)

  it("creates zeros/ones/full on the default device", function()
    local z = P.zeros{ 2, 2 }
    assert(tostring(z):find("Place(cpu)", 1, true),
      "zeros on default device: " .. tostring(z):sub(1, 60))
    P.device.set_device("cpu")
    local o = P.ones{ 2, 2 }
    assert(tostring(o):find("Place(cpu)", 1, true),
      "ones after set_device: " .. tostring(o):sub(1, 60))
    local f = P.full({ 2, 2 }, 7)
    assert(tostring(f):find("Place(cpu)", 1, true) and tostring(f):match("7"),
      "full on default device: " .. tostring(f):sub(1, 60))
  end)
end)
