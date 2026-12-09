-- busted port of tools/smoke/top_ops_smoke.lua.
-- lua/paddle/top_ops.lua (api/top.md contract first batch): the layer wraps
-- the generated _ops wrappers and adds what they lack:
--   dtype string -> pd enum (pd_op_cast("int32") crashes, enum works),
--   IntArray scalar -> table (pd_op_sum(0) crashes, {0} works),
--   argrule table-call contract (api/README.md sec2.1.5).
-- Covers creation/logic/reduction/unary/binary + the creation 2nd batch
-- (arange/range/linspace/logspace/eye/empty/random/*_like) + to_tensor.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core: " .. tostring(core))
core.init()
local paddle = require "paddle"

-- f32 LE decode (clone of the other smokes).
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

-- i64 LE decode (non-negative values: low 32 bits suffice; int64 tensor
-- stride is 8 bytes, so f32_at would decode the wrong width).
local function i64_at(s, idx)
  local b1, b2, b3, b4 = s:byte(idx, idx + 3)
  return b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
end

-- [[1,2,3],[4,5,6]] float32 (explicit f32 bytes), used by reduction cases
local X = core.from_host_bytes(
  string.char(0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40,
              0, 0, 0x80, 0x40, 0, 0, 0xa0, 0x40, 0, 0, 0xc0, 0x40),
  { 2, 3 }, core.PD_DTYPE_FLOAT32,
  core.pd_place_new(core.PD_PLACE_CPU, 0))

describe("paddle top-level operators", function()
  it("creates zeros/ones/full", function()
    local z = paddle.zeros{ 2, 2 }
    assert(type(z) == "userdata", "paddle.zeros returns a Tensor")
    assert(z:shape()[1] == 2 and z:shape()[2] == 2, "zeros shape {2,2}")
    assert(tostring(z.dtype) == "float32",
           "zeros default dtype float32 (pd enum)")
    local o = paddle.ones{ 3 }
    assert(o:to_host_bytes() == string.char(0, 0, 0x80, 0x3f)
           .. string.char(0, 0, 0x80, 0x3f) .. string.char(0, 0, 0x80, 0x3f),
           "ones {3} == 1.0 float32")
    assert(math.abs(f32_at(paddle.full{ { 2 }, 2.5 }:to_host_bytes(), 1) - 2.5)
           < 1e-6, "full fill_value 2.5")
  end)

  it("cast accepts a dtype string and a paddle.* dtype constant", function()
    local z = paddle.zeros{ 2, 2 }
    assert(tostring(paddle.cast{ z, dtype = "int32" }.dtype) == "int32",
           "cast{x,'int32'} dtype string accepted")
    assert(tostring(paddle.cast{ z, dtype = paddle.float64 }.dtype)
           == "float64", "cast accepts paddle.float64 constant")
  end)

  it("logic ops produce bool tensors", function()
    local a = paddle.full{ { 2 }, 1.0 }
    local b = paddle.full{ { 2 }, 1.0 }
    assert(tostring(paddle.equal{ a, b }.dtype) == "bool",
           "equal output dtype bool")
    assert(paddle.greater_than{ b, a }:to_host_bytes()
           == string.char(0) .. string.char(0),
           "greater_than B>A == false,false")
  end)

  it("reductions: scalar axis -> table, 1-based", function()
    -- 1-based axis=1 = C++ dim 0 -> reduce ROWS, result [5,7,9]
    local s = paddle.sum{ X, axis = 1 }
    assert(s:shape()[1] == 3, "sum axis=1 -> 3 columns")
    local sb = s:to_host_bytes()
    assert(math.abs(f32_at(sb, 1) - 5.0) < 1e-6, "sum col0 == 1+4 == 5")
    assert(math.abs(f32_at(sb, 5) - 7.0) < 1e-6, "sum col1 == 2+5 == 7")
    assert(math.abs(f32_at(sb, 9) - 9.0) < 1e-6, "sum col2 == 3+6 == 9")
    local sall = paddle.sum{ X }
    assert(sall.ndim == 0, "sum full reduce -> 0-d scalar")
    assert(math.abs(f32_at(sall:to_host_bytes(), 1) - 21.0) < 1e-6,
           "sum full == 21")
    local m = paddle.mean{ X, axis = { 1 } }
    local mb = m:to_host_bytes()
    assert(math.abs(f32_at(mb, 1) - 2.5) < 1e-6, "mean axis{1} col0 == 2.5")
    assert(math.abs(f32_at(mb, 9) - 4.5) < 1e-6, "mean axis{1} col2 == 4.5")
    -- positional form also works
    assert(pcall(paddle.sum, X, 2, nil, true), "positional sum(x,2,nil,true)")
  end)

  it("unary/binary basics", function()
    local y = paddle.full{ { 3 }, 4.0 }
    local function first(t) return f32_at(t:to_host_bytes(), 1) end
    assert(math.abs(first(paddle.square{ y }) - 16.0) < 1e-6, "square 4 == 16")
    assert(math.abs(first(paddle.sqrt{ y }) - 2.0) < 1e-6, "sqrt 4 == 2")
    assert(math.abs(first(paddle.subtract{ y, paddle.full{ { 3 }, 1.0 } }) - 3.0)
           < 1e-6, "subtract 4-1")
    assert(math.abs(first(paddle.divide{ y, paddle.full{ { 3 }, 2.0 } }) - 2.0)
           < 1e-6, "divide 4/2")
    assert(math.abs(first(paddle.maximum{ y, paddle.full{ { 3 }, 5.0 } }) - 5.0)
           < 1e-6, "maximum 4,5 -> 5")
    assert(math.abs(first(paddle.minimum{ y, paddle.full{ { 3 }, 5.0 } }) - 4.0)
           < 1e-6, "minimum 4,5 -> 4")
    assert(math.abs(first(paddle.abs{ paddle.full{ { 2 }, -3.0 } }) - 3.0)
           < 1e-6, "abs -3 -> 3")
  end)

  it("creation 2nd batch (arange/range/linspace/logspace/eye/empty/tril)",
     function()
    local ar = paddle.arange{ 5 }
    assert(ar:shape()[1] == 5, "arange(5) length 5")
    assert(tostring(ar.dtype) == "int64", "arange(5) int64 (all-int)")
    local arb = ar:to_host_bytes()
    assert(i64_at(arb, 1) == 0 and i64_at(arb, 9) == 1 and i64_at(arb, 33) == 4,
           "arange(5) == 0..4")
    local ar2 = paddle.arange{ 3, 9, 2 }
    assert(tostring(ar2.dtype) == "int64",
           "arange(3,9,2) int64 (integral bounds)")
    local ar2b = ar2:to_host_bytes()
    assert(i64_at(ar2b, 1) == 3 and i64_at(ar2b, 9) == 5 and i64_at(ar2b, 17) == 7,
           "arange(3,9,2) == 3,5,7")
    local ar3 = paddle.arange{ 0.5, 3, 1 }
    assert(tostring(ar3.dtype) == "float32", "arange(0.5,3,1) float32")
    assert(math.abs(f32_at(ar3:to_host_bytes(), 1) - 0.5) < 1e-6,
           "arange(0.5,3,1) starts 0.5")
    local rg = paddle.range{ 1, 5, 2 }
    assert(rg:shape()[1] == 3, "range(1,5,2) length 3 (closed interval)")
    assert(i64_at(rg:to_host_bytes(), 1) == 1 and i64_at(rg:to_host_bytes(), 17) == 5,
           "range(1,5,2) == 1..5 closed")
    local ls = paddle.linspace{ 2, 8, 4 }
    assert(ls:shape()[1] == 4, "linspace(2,8,4) length 4")
    assert(math.abs(f32_at(ls:to_host_bytes(), 1) - 2.0) < 1e-5
           and math.abs(f32_at(ls:to_host_bytes(), 13) - 8.0) < 1e-5,
           "linspace(2,8,4) == 2..8")
    local lg = paddle.logspace{ 0, 3, 4 }
    assert(math.abs(f32_at(lg:to_host_bytes(), 1) - 1.0) < 1e-5
           and math.abs(f32_at(lg:to_host_bytes(), 13) - 1000.0) < 1e-2,
           "logspace(0,3,4) == 1..1000")
    local eyb = paddle.eye{ 2 }:to_host_bytes()
    assert(math.abs(f32_at(eyb, 1) - 1.0) < 1e-6 and f32_at(eyb, 5) == 0.0
           and f32_at(eyb, 9) == 0.0
           and math.abs(f32_at(eyb, 13) - 1.0) < 1e-6, "eye(2) identity")
    assert(paddle.eye{ 2, 3 }:shape()[2] == 3, "eye(2,3) cols 3")
    local em = paddle.empty{ 3, 4 }
    assert(em:shape()[1] == 3 and em:shape()[2] == 4
           and tostring(em.dtype) == "float32", "empty(3,4) shape + f32")
    local ti = paddle.tril_indices{ 3 }
    assert(tostring(ti.dtype) == "int64", "tril_indices default int64")
    assert(ti:shape()[1] == 2, "tril_indices -> (2, k)")
  end)

  it("random family: shape/dtype contract (values are random)", function()
    local g = paddle.randn{ 2, 3 }
    assert(g:shape()[1] == 2 and g:shape()[2] == 3, "randn{2,3} shape")
    assert(tostring(g.dtype) == "float32", "randn default float32")
    local u = paddle.rand{ 4 }
    assert(u:shape()[1] == 4 and tostring(u.dtype) == "float32",
           "rand{4} shape + float32")
    local ri = paddle.randint{ 2, 10, { 2 } }
    assert(ri:shape()[1] == 2 and tostring(ri.dtype) == "int64",
           "randint(2,10,{2}) shape + int64")
    local rp = paddle.randperm{ 5 }
    assert(rp:shape()[1] == 5 and tostring(rp.dtype) == "int64",
           "randperm(5) length 5 + int64")
    assert(tostring(paddle.randperm{ 4, dtype = "int32" }.dtype) == "int32",
           "randperm dtype int32")
  end)

  it("creation honors set_default_dtype (creation.py:404)", function()
    paddle.set_default_dtype("float64")
    local z64 = paddle.zeros{ 2 }
    local ls64 = paddle.linspace{ 0, 1, 2 }
    paddle.set_default_dtype("float32")  -- restore (shared process)
    assert(tostring(z64.dtype) == "float64",
           "zeros honors set_default_dtype('float64')")
    assert(tostring(ls64.dtype) == "float64",
           "linspace honors set_default_dtype('float64')")
  end)

  it("*_like keeps the source tensor's shape/dtype/place", function()
    -- *_like output follows the SOURCE tensor (creation.py:1441)
    local z = paddle.zeros{ 2, 2 }
    assert(paddle.zeros_like{ z }:shape()[1] == 2
           and tostring(paddle.zeros_like{ z }.dtype) == "float32"
           and tostring(paddle.zeros_like{ z }.place) == "Place(cpu)",
           "zeros_like keeps x shape/dtype/place")
    assert(paddle.ones_like{ z }:to_host_bytes():sub(1, 4)
           == string.char(0, 0, 0x80, 0x3f), "ones_like fills 1.0")
    local flk = paddle.full_like{ z, 7.0, dtype = "int32" }
    assert(tostring(flk.dtype) == "int32"
           and flk:to_host_bytes():sub(1, 4) == string.char(7, 0, 0, 0),
           "full_like fill 7 int32")
    assert(tostring(paddle.full_like{ z, 2.0 }.dtype) == "float32",
           "full_like dtype omitted keeps x's float32")
    assert(paddle.empty_like{ z }:shape()[2] == 2
           and tostring(paddle.empty_like{ z }.place) == "Place(cpu)",
           "empty_like shape + x place")
  end)

  it("errors on an unknown dtype", function()
    local z = paddle.zeros{ 2, 2 }
    local ok, err = pcall(function() return paddle.cast{ z, dtype = "bogus" } end)
    assert(not ok and tostring(err):find("dtype", 1, true) ~= nil,
           "unknown dtype errors")
  end)

  it("add/subtract scale y by alpha (math.py:723/818)", function()
    local ax = paddle.full{ { 2 }, 1.0 }
    local ay = paddle.full{ { 2 }, 2.0 }
    local function first(t) return f32_at(t:to_host_bytes(), 1) end
    assert(math.abs(first(paddle.add{ ax, ay }) - 3.0) < 1e-6, "add{1,2} == 3")
    assert(math.abs(first(paddle.add{ x = ax, y = ay, alpha = 2.0 }) - 5.0)
           < 1e-6, "add alpha=2 -> 1 + 2*2 == 5")
    assert(math.abs(first(paddle.add(ax, ay)) - 3.0) < 1e-6,
           "add positional form")
    assert(not pcall(paddle.add, { ax }), "add without y errors")
    local sdiff = paddle.subtract{ x = ay, y = ax, alpha = 2.0 }
    assert(math.abs(first(sdiff) - 0.0) < 1e-6,
           "subtract alpha=2 -> 2 - 2*1 == 0")
  end)

  it("matmul multiplies, transpose flags honored (linalg.py:34)", function()
    local a = paddle.to_tensor{ { 1.0, 2.0 }, { 3.0, 4.0 } }
    local b = paddle.to_tensor{ { 5.0, 6.0 }, { 7.0, 8.0 } }
    local c = paddle.matmul(a, b)
    local l = c:tolist()
    assert(l[1][1] == 19 and l[1][2] == 22 and l[2][1] == 43
           and l[2][2] == 50, "matmul [[1,2],[3,4]]x[[5,6],[7,8]]")
    local ct = paddle.matmul{ a, b, transpose_y = true }
    local lt = ct:tolist()
    assert(lt[1][1] == 17 and lt[1][2] == 23 and lt[2][1] == 39
           and lt[2][2] == 53, "matmul transpose_y=b^T")
    assert(paddle.matmul{ a, b }:shape()[1] == 2, "matmul table form shape")
    assert(not pcall(paddle.matmul, a), "matmul without y errors")
    assert(not pcall(paddle.matmul, { a, b, bogus = 1 }),
           "matmul unknown key errors")
  end)

  it("to_tensor: Lua table -> tensor (creation.py:1675)", function()
    -- 2-D float table f32 byte by byte; all-int stays float32 (default
    -- dtype); ragged raises
    local tt = paddle.to_tensor{ { 1.5, -2.0 }, { 0.25, 4.0 } }
    assert(tt:shape()[1] == 2 and tt:shape()[2] == 2, "to_tensor 2x2 shape")
    assert(tostring(tt.dtype) == "float32", "to_tensor floats -> f32")
    local tb = tt:to_host_bytes()
    assert(f32_at(tb, 1) == 1.5 and f32_at(tb, 5) == -2.0
           and f32_at(tb, 9) == 0.25 and f32_at(tb, 13) == 4.0,
           "to_tensor float bytes 1.5/-2.0/0.25/4.0")
    assert(tt.stop_gradient == true, "to_tensor stop_gradient defaults true")
    assert(tostring(paddle.to_tensor{ { 1, 2, 3 } }.dtype) == "float32",
           "to_tensor all-int -> default float32")
    assert(tostring(paddle.to_tensor{ { 1, 2, 3 }, dtype = "int64" }.dtype)
           == "int64", "to_tensor explicit int64")
    local ti32 = paddle.to_tensor{ { 1, 2 }, dtype = "int32" }
    assert(tostring(ti32.dtype) == "int32"
           and ti32:to_host_bytes():sub(1, 4) == string.char(1, 0, 0, 0)
           and ti32:to_host_bytes():sub(5, 8) == string.char(2, 0, 0, 0),
           "to_tensor dtype=int32 keeps 1,2")
    assert(paddle.to_tensor{ 7.0 }:shape()[1] == 1, "to_tensor scalar -> {1}")
    local sg = paddle.to_tensor{ { 1, 2, 3 }, stop_gradient = false }
    assert(sg.stop_gradient == false, "to_tensor stop_gradient=false honored")
    assert(paddle.to_tensor{ data = tt } == tt,
           "to_tensor(tensor) returns the same tensor")
    assert(not pcall(paddle.to_tensor, { { 1, 2 }, { 3 } }),
           "to_tensor ragged nested table errors")
    assert(not pcall(paddle.to_tensor, { { 1 }, dtype = "float64" }),
           "to_tensor unsupported dtype errors")
  end)
end)
