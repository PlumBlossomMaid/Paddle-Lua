-- tools/smoke/to_tensor_smoke.lua
-- paddle.to_tensor brace-rank smoke (2026-12-01 rule): the outer braces ARE
-- part of the tensor while the table is a pure data array (brace depth ==
-- tensor rank); an option (named key / boolean / dtype string) turns the
-- outer table into the ARGUMENT wrapper with data as its first element.
--
-- Run (from the repo root, x64 env):
--   PATH=<paddle runtime dll dirs> luajit tools/smoke/to_tensor_smoke.lua
-- Lua 5.1 / LuaJIT compatible (C3).

package.cpath = "./build-test/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local okc, core = pcall(require, "paddle_core")
assert(okc, "require paddle_core failed: " .. tostring(core))
core.init()

local paddle = require "paddle"

local npass, nfail = 0, 0
local function ok(name, cond, detail)
  if cond then
    npass = npass + 1
  else
    nfail = nfail + 1
    print("FAIL " .. name .. (detail and (": " .. tostring(detail)) or ""))
  end
end

local function shape_str(t)
  local s = t:shape()
  if #s == 0 then return "{}" end
  local o = "{"
  for i = 1, #s do o = o .. tostring(s[i]) .. (i < #s and "," or "") end
  return o .. "}"
end

local function expect_shape(name, t, want)
  ok(name .. " shape", shape_str(t) == want, shape_str(t) .. " ~= " .. want)
end

-- (1) brace depth == rank
expect_shape("to_tensor{1,1}", paddle.to_tensor{1, 1}, "{2}")
expect_shape("to_tensor{{1,1}}", paddle.to_tensor{{1, 1}}, "{1,2}")
expect_shape("to_tensor{{1,2},{3,4}}", paddle.to_tensor{{1, 2}, {3, 4}}, "{2,2}")
expect_shape("to_tensor{{{1,2},{3,4}}}", paddle.to_tensor{{{1, 2}, {3, 4}}},
  "{1,2,2}")
expect_shape("to_tensor{1}", paddle.to_tensor{1}, "{1}")
expect_shape("to_tensor(1) scalar", paddle.to_tensor(1), "{1}")

-- (2) values survive the brace mapping
local v2 = paddle.to_tensor{{1, 2}, {3, 4}}
ok("2x2 values", v2:item(1) == 1 and v2:item(2) == 2
  and v2:item(3) == 3 and v2:item(4) == 4,
  ("item1=%s item2=%s item3=%s item4=%s"):format(v2:item(1), v2:item(2),
    v2:item(3), v2:item(4)))
local v3 = paddle.to_tensor{{{1, 2}, {3, 4}}}
ok("3-D values", v3:item(1) == 1 and v3:item(2) == 2
  and v3:item(3) == 3 and v3:item(4) == 4)

-- (3) dtype inference (creation.py:1729-1760): all ints -> int64
local ti = paddle.to_tensor{1, 1}
ok("all-int infers int64", ti:dtype() == core.PD_DTYPE_INT64)
local tf = paddle.to_tensor{1.5}
ok("float infers float32", tf:dtype() == core.PD_DTYPE_FLOAT32)

-- (4) the args form: an option makes the outer table the ARGUMENT wrapper
-- (data = first positional element)
expect_shape("to_tensor{{1,1},sg=false}", paddle.to_tensor{{1, 1},
  stop_gradient = false}, "{2}")
local sg = paddle.to_tensor{{1, 1}, stop_gradient = false}
ok("named stop_gradient=false lands", sg:stop_gradient() == false,
  tostring(sg:stop_gradient()))
expect_shape("scalar+dtype {2,'float32'}", paddle.to_tensor{2, "float32"},
  "{1}")
local tsd = paddle.to_tensor{2, "float32"}
ok("dtype string lands float32", tsd:dtype() == core.PD_DTYPE_FLOAT32)
expect_shape("2D-data+dtype args", paddle.to_tensor{{{1, 2}, {3, 4}},
  "float32"}, "{2,2}")
local t2d = paddle.to_tensor{{{1, 2}, {3, 4}}, "float32"}
ok("2D-data+dtype lands float32", t2d:dtype() == core.PD_DTYPE_FLOAT32)

-- (5) a positional boolean is an ERROR -- Python to_tensor(data, False) is
-- a TypeError too; stop_gradient must be passed by NAME, and the error
-- points at that named form instead of an opaque flatten complaint
local okb, eb = pcall(function() return paddle.to_tensor{{1, 1}, false} end)
ok("positional boolean rejected", not okb, tostring(eb))
ok("positional boolean hints stop_gradient",
  okb or tostring(eb):find("stop_gradient", 1, true) ~= nil, tostring(eb))

-- (6) Tensor passthrough: same tensor back (no copy), cast only on demand
local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)
local src = core.pd_op_full({2, 2}, 7.0, core.PD_DTYPE_FLOAT32, cpu)
local pass = paddle.to_tensor(src)
ok("Tensor passthrough", pass == src)
local casted = paddle.to_tensor(src, "float32")
ok("Tensor passthrough same-dtype no-op", casted == src)

-- (7) ragged nested table rejected with the dim
local okr, er = pcall(function() return paddle.to_tensor{{1, 2}, {3}} end)
ok("ragged rejected", not okr
  and tostring(er):find("ragged", 1, true) ~= nil, tostring(er))

-- (8) default stop_gradient is true (creation.py:1690)
local dg = paddle.to_tensor{1, 1}
ok("default stop_gradient=true", dg:stop_gradient() == true)

print(("to_tensor: %d checks, %d fail"):format(npass + nfail, nfail))
if nfail == 0 then
  print("TO_TENSOR_SMOKE PASS")
end
