-- busted port of tools/smoke/dtype_device_smoke.lua.
-- paddle.dtype / paddle.device surface (P5, layout.md P5 step 1). Verifies:
--   - dtype constants are Paddle's OWN names; the VALUE is a dtype OBJECT
--     (Python: t.dtype is a paddle.dtype instance, and
--     t.dtype == "float32" is False -- 2026-12-09 measured); aliases
--     point to the primary object (dtype.py:77-126);
--   - finfo/iinfo numbers match pybind.cc:487-591 + IEEE-754;
--   - default dtype global state (framework.py:31/127);
--   - place is a VALUE with fieldwise equality (dtype-device.md sec.6.2);
--   - device global state + place -> C ABI handle boundary.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, P = pcall(require, "paddle")
assert(ok, "require paddle: " .. tostring(P))
local core = require "paddle_core"

describe("paddle.dtype / paddle.device", function()
  it("exposes Paddle's own dtype names + aliases (dtype OBJECTS)", function()
    -- Python parity: t.dtype is a paddle.dtype OBJECT, isinstance(...,str)
    -- is False and t.dtype == "float32" is False (2026-12-09 measured).
    assert(tostring(P.float32) == "float32", "float32 name")
    assert(P.float == P.float32, "float alias -> same object (dtype.py:89)")
    assert(P.float32 ~= "float32", "dtype object is not its name string")
    assert(tostring(P.int64) == "int64", "int64")
    assert(P.long == P.int64, "long alias")
    assert(tostring(P.bool) == "bool", "bool")
    assert(tostring(P.float16) == "float16", "float16")
    assert(P.half == P.float16, "half alias")
    assert(P.raw == P.pstring, "raw alias")
    -- bare numbers must be rejected (api/README.md sec.2.1.1), and an
    -- unknown name still errors instead of slipping through the predicate.
    assert(not pcall(P.to_pd_dtype, 5), "dtype enum rejects bare numbers")
    assert(not pcall(P.to_pd_dtype, "float33"), "unknown dtype name rejected")
    assert(P.to_pd_dtype(P.float32) == core.PD_DTYPE_FLOAT32,
           "object -> PD_DTYPE enum")
  end)

  it("finfo/iinfo numbers match IEEE-754 (pybind.cc:487-591)", function()
    local f32 = P.finfo(P.float32)
    assert(f32.max == 3.4028234663852886e+38, "f32 max")
    assert(f32.eps == 1.1920928955078125e-07, "f32 eps")
    assert(f32.bits == 32, "f32 bits")
    local f64 = P.finfo(P.float64)
    assert(f64.max == 1.7976931348623157e+308, "f64 max")
    assert(f64.bits == 64, "f64 bits")
    local f16 = P.finfo(P.float16)
    assert(f16.max == 65504.0, "f16 max (float16.h:0x7bff)")
    assert(f16.eps == 9.765625e-04, "f16 eps (2^-10)")

    local i8 = P.iinfo(P.int8)
    assert(i8.min == -128 and i8.max == 127 and i8.bits == 8, "iinfo int8")
    local u8 = P.iinfo(P.uint8)
    assert(u8.min == 0 and u8.max == 255, "iinfo uint8")
  end)

  it("keeps a process-global default dtype (framework.py:31/127)", function()
    assert(P.get_default_dtype() == P.float32, "default float32")
    P.set_default_dtype(P.float64)
    assert(P.get_default_dtype() == P.float64, "set_default float64")
    P.set_default_dtype("float32")  -- restore (shared process: no insulation)
    assert(P.get_default_dtype() == P.float32, "restored float32")
  end)

  it("place is a value with fieldwise equality (dtype-device.md sec.6.2)", function()
    local c1 = P.CPUPlace()
    local c2 = P.CPUPlace()
    assert(c1 == c2, "CPUPlace fieldwise eq")
    local g1 = P.CUDAPlace(0)
    local g2 = P.CUDAPlace(0)
    assert(g1 == g2, "CUDAPlace(0) eq")
    assert(c1 ~= g1, "CPU != CUDA")
    assert(g1 ~= P.CUDAPlace(1), "CUDAPlace(0) != (1)")
    assert(tostring(c1) == "Place(cpu)", "tostring CPU")
    assert(tostring(g1) == "Place(gpu:0)", "tostring GPU")
  end)

  it("device global state + place -> C ABI handle boundary", function()
    P.device.set_device("cpu")
    assert(P.device.get_device() == "cpu", "get_device cpu")
    local luaplace = P.device._to_core_place(P.CPUPlace())
    assert(type(luaplace) == "userdata", "place -> LuaPlace userdata")
  end)

  -- ③ (2026-12-04): the device module functions and place constructors
  -- are argrule contracts; the table form set_device{ "cpu" } parses too.
  it("device contracts: slots, arity, table form", function()
    local ok1, e1 = pcall(P.device.device, 5)
    assert(not ok1 and tostring(e1):find("bad argument #1 'spec'", 1, true),
      "device(5): " .. tostring(e1))
    local ok2, e2 = pcall(P.CPUPlace, 1)
    assert(not ok2 and tostring(e2):find("too many arguments", 1, true),
      "CPUPlace(1): " .. tostring(e2))
    local ok3, e3 = pcall(P.device.get_device, 1)
    assert(not ok3 and tostring(e3):find("too many arguments", 1, true),
      "get_device(1): " .. tostring(e3))
    local ok4, e4 = pcall(P.device.set_device, {})
    assert(not ok4 and tostring(e4):find("missing argument 'spec'", 1, true),
      "set_device{}: " .. tostring(e4))
    local p = P.device.set_device{ "cpu" }
    assert(tostring(p) == "Place(cpu)", "table-form set_device returns Place")
    assert(P.device.get_device() == "cpu", "set took effect")
    local ok5, e5 = pcall(P.heap_tracking, 1)
    assert(not ok5 and tostring(e5):find("too many arguments", 1, true),
      "heap_tracking(1): " .. tostring(e5))
    assert(type(P.heap_tracking()) == "boolean", "heap_tracking() -> bool")
  end)
end)
