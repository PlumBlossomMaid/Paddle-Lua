-- tools/smoke/top_ops_smoke.lua -- paddle top-level operator layer smoke (4.4 prerequisite)
-- Validates lua/paddle/top_ops.lua (api/top.md contract first batch):
--   paddle.zeros/ones/full{shape,...}, paddle.cast{x, "int32"},
--   paddle.equal/greater_than, paddle.sum/mean{axis=...},
--   paddle.abs/sqrt/square/subtract/divide/maximum/minimum
-- The layer wraps the generated _ops wrappers and adds what they lack:
--   dtype string -> pd enum (pd_op_cast("int32") crashes, enum works),
--   IntArray scalar -> table (pd_op_sum(0) crashes, {0} works),
--   argrule table-call contract (api/README.md sec2.1.5).
-- Run: repo root, x64 env (same PATH as the other smokes).
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
local paddle = require "paddle"

local ntests = 0
local function check(cond, msg)
  ntests = ntests + 1
  if not cond then
    error(("assertion #%d failed: %s"):format(ntests, msg), 2)
  end
end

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

-- ---- creation ----
local z = paddle.zeros{ 2, 2 }
check(type(z) == "userdata", "paddle.zeros returns a Tensor")
check(z:shape()[1] == 2 and z:shape()[2] == 2, "zeros shape {2,2}")
check(z:dtype() == core.PD_DTYPE_FLOAT32,
      "zeros default dtype float32 (pd enum)")
local o = paddle.ones{ 3 }
check(o:to_host_bytes() == string.char(0, 0, 0x80, 0x3f)
      .. string.char(0, 0, 0x80, 0x3f) .. string.char(0, 0, 0x80, 0x3f),
      "ones {3} == 1.0 float32")
local f = paddle.full{ { 2 }, 2.5 }
local fb = f:to_host_bytes()
check(math.abs(f32_at(fb, 1) - 2.5) < 1e-6, "full fill_value 2.5")

-- ---- cast: string dtype -> enum ----
local i32 = paddle.cast{ z, dtype = "int32" }
check(i32:dtype() == core.PD_DTYPE_INT32, "cast{x,'int32'} dtype string accepted")
local f64 = paddle.cast{ z, dtype = paddle.float64 }
check(f64:dtype() == core.PD_DTYPE_FLOAT64, "cast accepts paddle.float64 constant")

-- ---- logic ----
local a = paddle.full{ { 2 }, 1.0 }
local b = paddle.full{ { 2 }, 1.0 }
local eq = paddle.equal{ a, b }
check(eq:dtype() == core.PD_DTYPE_BOOL, "equal output dtype bool")
local gt = paddle.greater_than{ b, a }
local gtb = gt:to_host_bytes()
check(gtb == string.char(0) .. string.char(0), "greater_than B>A == false,false")

-- ---- reduction: scalar axis -> table, 1-based ----
-- x = [[1,2,3],[4,5,6]] ; 1-based axis=1 = C++ dim 0 -> reduce ROWS,
-- result [5,7,9] (column sums)
local x = require("paddle_core").from_host_bytes(
  string.char(0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40,
                0, 0, 0x80, 0x40, 0, 0, 0xa0, 0x40, 0, 0, 0xc0, 0x40),
  { 2, 3 }, core.PD_DTYPE_FLOAT32,
  core.pd_place_new(core.PD_PLACE_CPU, 0))
local s = paddle.sum{ x, axis = 1 }
local sb = s:to_host_bytes()
check(s:shape()[1] == 3, "sum axis=1 -> 3 columns")
check(math.abs(f32_at(sb, 1) - 5.0) < 1e-6, "sum col0 == 1+4 == 5")
check(math.abs(f32_at(sb, 5) - 7.0) < 1e-6, "sum col1 == 2+5 == 7")
check(math.abs(f32_at(sb, 9) - 9.0) < 1e-6, "sum col2 == 3+6 == 9")
local sall = paddle.sum{ x }
check(sall:ndim() == 0, "sum full reduce -> 0-d scalar")
check(math.abs(f32_at(sall:to_host_bytes(), 1) - 21.0) < 1e-6,
      "sum full == 21")
local m = paddle.mean{ x, axis = { 1 } }
local mb = m:to_host_bytes()
check(math.abs(f32_at(mb, 1) - 2.5) < 1e-6, "mean axis{1} col0 == 2.5")
check(math.abs(f32_at(mb, 9) - 4.5) < 1e-6, "mean axis{1} col2 == 4.5")

-- ---- unary/binary basics ----
local y = paddle.full{ { 3 }, 4.0 }
local sq = paddle.square{ y }
check(math.abs(f32_at(sq:to_host_bytes(), 1) - 16.0) < 1e-6, "square 4 == 16")
local rt = paddle.sqrt{ y }
check(math.abs(f32_at(rt:to_host_bytes(), 1) - 2.0) < 1e-6, "sqrt 4 == 2")
local sub = paddle.subtract{ y, paddle.full{ { 3 }, 1.0 } }
check(math.abs(f32_at(sub:to_host_bytes(), 1) - 3.0) < 1e-6, "subtract 4-1")
local div = paddle.divide{ y, paddle.full{ { 3 }, 2.0 } }
check(math.abs(f32_at(div:to_host_bytes(), 1) - 2.0) < 1e-6, "divide 4/2")
local mx = paddle.maximum{ y, paddle.full{ { 3 }, 5.0 } }
check(math.abs(f32_at(mx:to_host_bytes(), 1) - 5.0) < 1e-6, "maximum 4,5 -> 5")
local mn = paddle.minimum{ y, paddle.full{ { 3 }, 5.0 } }
check(math.abs(f32_at(mn:to_host_bytes(), 1) - 4.0) < 1e-6, "minimum 4,5 -> 4")
local ab = paddle.abs{ paddle.full{ { 2 }, -3.0 } }
check(math.abs(f32_at(ab:to_host_bytes(), 1) - 3.0) < 1e-6, "abs -3 -> 3")

-- i64 LE decode (non-negative values: low 32 bits suffice; int64 tensor
-- stride is 8 bytes, so f32_at would decode the wrong width).
local function i64_at(s, idx)
  local b1, b2, b3, b4 = s:byte(idx, idx + 3)
  return b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
end

-- ---- creation 2nd batch (top_ops.lua: arange/range/linspace/logspace/
-- eye/empty/random/*_like; refs creation.py:2206/2421/337/560/1957/3058/
-- 3792/3889, random.py:628/938/1486/2320/1748/2231) ----
local ar = paddle.arange{ 5 }
check(ar:shape()[1] == 5, "arange(5) length 5")
check(ar:dtype() == core.PD_DTYPE_INT64,
      "arange(5) int64 (all-integer bounds)")
local arb = ar:to_host_bytes()
check(i64_at(arb, 1) == 0 and i64_at(arb, 9) == 1 and i64_at(arb, 33) == 4,
      "arange(5) == 0..4")
local ar2 = paddle.arange{ 3, 9, 2 }
check(ar2:dtype() == core.PD_DTYPE_INT64,
      "arange(3,9,2) int64 (integral bounds; Lua numbers carry no int/float tag)")
local ar2b = ar2:to_host_bytes()
check(i64_at(ar2b, 1) == 3 and i64_at(ar2b, 9) == 5 and i64_at(ar2b, 17) == 7,
      "arange(3,9,2) == 3,5,7")
local ar3 = paddle.arange{ 0.5, 3, 1 }
check(ar3:dtype() == core.PD_DTYPE_FLOAT32,
      "arange(0.5,3,1) float32 (fractional bound)")
check(math.abs(f32_at(ar3:to_host_bytes(), 1) - 0.5) < 1e-6,
      "arange(0.5,3,1) starts 0.5")
local rg = paddle.range{ 1, 5, 2 }
check(rg:shape()[1] == 3, "range(1,5,2) length 3 (closed interval)")
check(i64_at(rg:to_host_bytes(), 1) == 1 and i64_at(rg:to_host_bytes(), 17) == 5,
      "range(1,5,2) == 1..5 closed")
local ls = paddle.linspace{ 2, 8, 4 }
check(ls:shape()[1] == 4, "linspace(2,8,4) length 4")
check(math.abs(f32_at(ls:to_host_bytes(), 1) - 2.0) < 1e-5
      and math.abs(f32_at(ls:to_host_bytes(), 13) - 8.0) < 1e-5,
      "linspace(2,8,4) == 2..8")
local lg = paddle.logspace{ 0, 3, 4 }
check(math.abs(f32_at(lg:to_host_bytes(), 1) - 1.0) < 1e-5
      and math.abs(f32_at(lg:to_host_bytes(), 13) - 1000.0) < 1e-2,
      "logspace(0,3,4) == 1..1000")
local ey = paddle.eye{ 2 }
local eyb = ey:to_host_bytes()
check(math.abs(f32_at(eyb, 1) - 1.0) < 1e-6 and f32_at(eyb, 5) == 0.0
      and f32_at(eyb, 9) == 0.0
      and math.abs(f32_at(eyb, 13) - 1.0) < 1e-6,
      "eye(2) identity")
check(paddle.eye{ 2, 3 }:shape()[2] == 3, "eye(2,3) cols 3")
local em = paddle.empty{ 3, 4 }
check(em:shape()[1] == 3 and em:shape()[2] == 4
      and em:dtype() == core.PD_DTYPE_FLOAT32, "empty(3,4) shape + float32")
local ti = paddle.tril_indices{ 3 }
check(ti:dtype() == core.PD_DTYPE_INT64, "tril_indices default int64")
check(ti:shape()[1] == 2, "tril_indices -> (2, k)")

-- random family: shape/dtype contract (values are random)
local g = paddle.randn{ 2, 3 }
check(g:shape()[1] == 2 and g:shape()[2] == 3, "randn{2,3} shape")
check(g:dtype() == core.PD_DTYPE_FLOAT32, "randn default float32")
local u = paddle.rand{ 4 }
check(u:shape()[1] == 4 and u:dtype() == core.PD_DTYPE_FLOAT32,
      "rand{4} shape + float32")
local ri = paddle.randint{ 2, 10, { 2 } }
check(ri:shape()[1] == 2 and ri:dtype() == core.PD_DTYPE_INT64,
      "randint(2,10,{2}) shape + int64")
local rp = paddle.randperm{ 5 }
check(rp:shape()[1] == 5 and rp:dtype() == core.PD_DTYPE_INT64,
      "randperm(5) length 5 + int64")
check(paddle.randperm{ 4, dtype = "int32" }:dtype() == core.PD_DTYPE_INT32,
      "randperm dtype int32")

-- default dtype follows set_default_dtype (creation.py:404 et al.)
paddle.set_default_dtype("float64")
local z64 = paddle.zeros{ 2 }
check(z64:dtype() == core.PD_DTYPE_FLOAT64,
      "zeros honors set_default_dtype('float64')")
local ls64 = paddle.linspace{ 0, 1, 2 }
check(ls64:dtype() == core.PD_DTYPE_FLOAT64,
      "linspace honors set_default_dtype('float64')")
paddle.set_default_dtype("float32")

-- *_like: output follows the SOURCE tensor (creation.py:1441), dtype kept
check(paddle.zeros_like{ z }:shape()[1] == 2
      and paddle.zeros_like{ z }:dtype() == core.PD_DTYPE_FLOAT32
      and tostring(paddle.zeros_like{ z }.place) == "Place(cpu)",
      "zeros_like keeps x shape/dtype/place")
local ol = paddle.ones_like{ z }
check(ol:to_host_bytes():sub(1, 4) == string.char(0, 0, 0x80, 0x3f),
      "ones_like fills 1.0")
local flk = paddle.full_like{ z, 7.0, dtype = "int32" }
check(flk:dtype() == core.PD_DTYPE_INT32
      and flk:to_host_bytes():sub(1, 4) == string.char(7, 0, 0, 0),
      "full_like fill 7 int32")
check(paddle.full_like{ z, 2.0 }:dtype() == core.PD_DTYPE_FLOAT32,
      "full_like dtype omitted keeps x's float32")
check(paddle.empty_like{ z }:shape()[2] == 2
      and tostring(paddle.empty_like{ z }.place) == "Place(cpu)",
      "empty_like shape + x place")

-- ---- error paths: bad dtype / positional form ----
local ok, err = pcall(function() return paddle.cast{ z, dtype = "bogus" } end)
check(not ok and tostring(err):find("dtype", 1, true) ~= nil,
      "unknown dtype errors")
local ok2 = pcall(function() return paddle.sum(x, 2, nil, true) end)
check(ok2, "positional form sum(x, 2, nil, true) works")

-- ---- add: alpha scaling of y (math.py:723/818, METRICS ecosystem gap) ----------
local ax = paddle.full{ { 2 }, 1.0 }
local ay = paddle.full{ { 2 }, 2.0 }
local asum = paddle.add{ ax, ay }
check(math.abs(f32_at(asum:to_host_bytes(), 1) - 3.0) < 1e-6,
      "add{1,2} == 3")
local ascaled = paddle.add{ x = ax, y = ay, alpha = 2.0 }
check(math.abs(f32_at(ascaled:to_host_bytes(), 1) - 5.0) < 1e-6,
      "add alpha=2 -> 1 + 2*2 == 5")
check(math.abs(f32_at(paddle.add(ax, ay):to_host_bytes(), 1) - 3.0) < 1e-6,
      "add positional form")
check(not pcall(paddle.add, { ax }), "add without y errors")
local sdiff = paddle.subtract{ x = ay, y = ax, alpha = 2.0 }
check(math.abs(f32_at(sdiff:to_host_bytes(), 1) - (2.0 - 2 * 1.0)) < 1e-6,
      "subtract alpha=2 -> 2 - 2*1 == 0")

-- ---- to_tensor: Lua table -> tensor (creation.py:1675) ----------------------
-- 2-D float table f32 byte by byte; integer default int64; ragged nesting raises
local tt = paddle.to_tensor{ { 1.5, -2.0 }, { 0.25, 4.0 } }
check(tt:shape()[1] == 2 and tt:shape()[2] == 2, "to_tensor 2x2 shape")
check(tt:dtype() == core.PD_DTYPE_FLOAT32, "to_tensor with floats → f32")
local tb = tt:to_host_bytes()
check(f32_at(tb, 1) == 1.5 and f32_at(tb, 5) == -2.0
      and f32_at(tb, 9) == 0.25 and f32_at(tb, 13) == 4.0,
      "to_tensor float bytes 1.5/-2.0/0.25/4.0")
check(tt:stop_gradient() == true, "to_tensor stop_gradient defaults true")
local ti = paddle.to_tensor{ { 1, 2, 3 } }
check(ti:dtype() == core.PD_DTYPE_INT64, "to_tensor all-int → int64")
local ti32 = paddle.to_tensor{ { 1, 2 }, dtype = "int32" }
check(ti32:dtype() == core.PD_DTYPE_INT32
      and ti32:to_host_bytes():sub(1, 4) == string.char(1, 0, 0, 0)
      and ti32:to_host_bytes():sub(5, 8) == string.char(2, 0, 0, 0),
      "to_tensor dtype=int32 keeps 1,2")
check(paddle.to_tensor{ 7.0 }:shape()[1] == 1,
      "to_tensor scalar → shape {1}")
check(paddle.to_tensor{ { 1, 2, 3 }, stop_gradient = false }
      :stop_gradient() == false, "to_tensor stop_gradient=false honored")
local same = paddle.to_tensor{ data = tt }
check(same == tt, "to_tensor(tensor) returns the same tensor")
local ok_r = pcall(paddle.to_tensor, { { 1, 2 }, { 3 } })
check(not ok_r, "to_tensor ragged nested table errors")
local ok_d = pcall(paddle.to_tensor, { { 1 }, dtype = "float64" })
check(not ok_d, "to_tensor unsupported dtype errors")

print(("SMOKE PASS: top_ops (paddle.zeros/cast/sum/...) OK "
       .. "(%d assertions)"):format(ntests))
os.exit(0)