-- tools/smoke/tensor_smoke.lua
-- M1 2.5: tensor.lua Lua-face smoke -- metatable augmentation (__index /
-- __tostring / arithmetic) + 1-based indexing (number / table / string).
--
-- Build first:  cmake -S . -B build-test
--               cmake --build build-test --target paddle_core -j 6
-- Run (from the repo root):
--   PATH=<paddle runtime dll dirs>;$PATH luajit tools/smoke/tensor_smoke.lua
--
-- Lua 5.1 / LuaJIT compatible; matches the 5.1 subset (C3).

package.cpath = "./build-test/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

local tensor_mod = require "paddle.tensor"

-- base tensors: 0-d scalar + 2x3 all-2.0
local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)
local z = core.pd_op_full({}, 2.5, core.PD_DTYPE_FLOAT32, cpu)
local x = core.pd_op_full({2, 3}, 2.0, core.PD_DTYPE_FLOAT32, cpu)

-- --- item(): 0-d scalar via C++ binding
assert(z:item() == 2.5, "item() 0-d")

-- --- number index: x[1] = first row (rank 1, size 3)
local r1 = x[1]
assert(#r1:shape() == 1 and r1:shape()[1] == 3, "x[1] first row")
assert(r1:item(2) == 2.0, "row element value")

-- x[-1] = last row (negative stays from-the-end)
local rn = x[-1]
assert(#rn:shape() == 1 and rn:shape()[1] == 3, "x[-1] last row")

-- --- table index: x[{2,1}] -> 0-d element (both axes decrease)
local el = x[{2, 1}]
assert(#el:shape() == 0, "x[{2,1}] is 0-d")
assert(el:item() == 2.0, "x[{2,1}] value")
local el2 = x[{2, 3}]
assert(#el2:shape() == 0 and el2:item() == 2.0, "x[{2,3}] 0-d value")

-- --- string slice: x["1:3, :"] = whole rows (half-open: 1-based [1,3)
-- becomes 0-based [0,2)); x["1:2, :"] = first row
local all = x["1:3, :"]
assert(#all:shape() == 2 and all:shape()[1] == 2 and all:shape()[2] == 3,
       "x[\"1:3, :\"] = whole {2,3}")
local s1 = x["1:2, :"]
assert(#s1:shape() == 2 and s1:shape()[1] == 1 and s1:shape()[2] == 3,
       "x[\"1:2, :\"] first row")

-- x[":"] is the identity (whole dim dropped)
local ident = x[":"]
assert(ident:shape()[1] == 2 and ident:shape()[2] == 3, "x[\":\"]")

-- x["::-1"] reverses axis 0 (shape unchanged; all-2 so value-blind)
local rev = x["::-1"]
assert(rev:shape()[1] == 2 and rev:shape()[2] == 3, "x[\"::-1\"] shape")

-- step slicing: x["1:3:2, :"] = odd rows (1-based rows 1..2 step 2 -> row 1)
local odd = x["1:3:2, :"]
assert(#odd:shape() == 2 and odd:shape()[1] == 1 and odd:shape()[2] == 3,
       "x[\"1:3:2, :\"] one row")

-- open ends: x["2:, :"] = rows 2..end; x[":2, :"] = rows 1..1
local tail = x["2:, :"]
assert(#tail:shape() == 2 and tail:shape()[1] == 1 and tail:shape()[2] == 3,
       "x[\"2:, :\"] last row")
local head = x[":2, :"]
assert(#head:shape() == 2 and head:shape()[1] == 1 and head:shape()[2] == 3,
       "x[\":2, :\"] first row")

-- step=2 on axis 0 (size 2): every-other -> 1 row; ":3" on size-2 axis
-- clamps to all rows (kernel normalize_interval authority)
local step2 = x["::2, :"]
assert(#step2:shape() == 2 and step2:shape()[1] == 1 and step2:shape()[2] == 3,
       "x[\"::2, :\"] one row")
local up3 = x[":3, :"]
assert(#up3:shape() == 2 and up3:shape()[1] == 2 and up3:shape()[2] == 3,
       "x[\":3, :\"] clamps to all rows")

-- --- mixed spec table (2026-12-01 max-freedom rule): a table containing a
-- STRING element is a concatenation of spec pieces -- numbers become
-- literal text, strings pass verbatim, joined by ",". Removing the quotes
-- must give a valid Python index, and a{4, "3:5,2"} == a["4,3:5,2"].
-- A table with NO string element keeps the older closed-interval form.
local mixed1 = x[{1, "1:3"}]
local str1 = x["1,1:3"]
assert(#mixed1:shape() == #str1:shape()
   and mixed1:shape()[1] == str1:shape()[1]
   and mixed1:shape()[2] == str1:shape()[2],
       "x[{1, '1:3'}] == x['1,1:3'] shape")
assert(mixed1:item(1) == str1:item(1), "x[{1, '1:3'}] value")

-- two string pieces concatenate in order
local mixed2 = x[{"1:2", "1:3"}]
assert(#mixed2:shape() == 2 and mixed2:shape()[1] == 1
   and mixed2:shape()[2] == 2,
       "x[{'1:2', '1:3'}] shape {1,2}")

-- 3-D: the comma-holding string piece contributes the dims it covers
-- (the user's exact example form: a{4, "3:5,2"} == a["4,3:5,2"])
local x3 = core.pd_op_full({3, 4, 5}, 7.0, core.PD_DTYPE_FLOAT32, cpu)
local ma = x3[{2, "2:4,3"}]
local sa = x3["2,2:4,3"]
assert(#ma:shape() == 3 and ma:shape()[1] == sa:shape()[1]
   and ma:shape()[2] == sa:shape()[2] and ma:shape()[3] == sa:shape()[3],
       "x3[{2, '2:4,3'}] == x3['2,2:4,3'] shape")
assert(ma:shape()[1] == 1 and ma:shape()[2] == 2 and ma:shape()[3] == 1,
       "x3 mixed bare-int keeps the dim (string-form semantics)")
assert(ma:item(1) == sa:item(1) and ma:item(2) == sa:item(2),
       "x3 mixed values equal")
-- all-string-piece table with commas interleaved: same canonical spec
local mb = x3[{"2", "2:4", "3"}]
assert(mb:shape()[1] == ma:shape()[1] and mb:shape()[2] == ma:shape()[2]
   and mb:shape()[3] == ma:shape()[3],
       "x3[{'2','2:4','3'}] == x3['2,2:4,3']")

-- a closed {lo,hi} interval CANNOT mix with string pieces (rejected with a
-- hint: its closed semantics has no sound dimension-agnostic text form for
-- negative bounds)
local okm, em = pcall(function() return x[{ {1, 2}, "1:3" }] end)
assert(not okm and tostring(em):find("mixed index table", 1, true),
       "closed interval + string rejected with hint")

-- a pure number table is untouched by the new path (still squeezes)
local pnum = x[{1, 2}]
assert(#pnum:shape() == 0, "x[{1,2}] pure-number table still 0-d")

-- --- Tensor index (bool mask / integer index): x[tensor], the Python
-- __getitem__ tensor branches (base/variable_index.py:116). Index
-- CONTENTS are 1-based (C4): nonzero returns +1, gather_nd/index_select
-- subtract 1 (measured).
local paddle = require "paddle"
local xv = paddle.to_tensor{ {1.5, 2.5, 3.5}, {4.5, 5.5, 6.5} }
local F32, BOOL = core.PD_DTYPE_FLOAT32, core.PD_DTYPE_BOOL
local function full(shape, v, dt) return core.pd_op_full(shape, v, dt, cpu) end

-- bool mask, same rank: true where xv == 5.5 -> element (2,2)
local bm = core.pd_op_equal(xv, full({2, 3}, 5.5, F32))
local sel = xv[bm]
assert(#sel:shape() == 1 and sel:shape()[1] == 1 and sel:item(1) == 5.5,
       "x[bool mask] same-rank -> masked_select 5.5")

-- bool mask, lower rank (row mask) [true,false] picks row 1
local rowmask = core.pd_op_equal(paddle.to_tensor{ 1, 0 },
                                 paddle.to_tensor{ 1, 1 })
local rsel = xv[rowmask]
assert(#rsel:shape() == 2 and rsel:shape()[1] == 1 and rsel:shape()[2] == 3,
       "x[1-D bool mask] shape {1,3}")
assert(rsel:item(1) == 1.5 and rsel:item(3) == 3.5,
       "x[1-D bool mask] -> gather_nd(nonzero) picks row 1")

-- integer 1-D index, 1-based contents: {2} picks row 2 (value 4.5) --
-- a 0-based reading would be out of range, so the value proves the offset
local picked = xv[paddle.to_tensor{ 2 }]
assert(#picked:shape() == 2 and picked:shape()[1] == 1
   and picked:item(1) == 4.5, "x[tensor{2}] is 1-based -> row 2")
local both = xv[paddle.to_tensor{ 1, 2 }]
assert(both:shape()[1] == 2 and both:item(1) == 1.5 and both:item(4) == 4.5,
       "x[tensor{1,2}] keeps 1-based order")

-- integer 0-d index behaves like a plain integer row pick
local zidx = core.pd_op_full({}, 1, core.PD_DTYPE_INT64, cpu)  -- 0-d value 1
local zsel = xv[zidx]
assert(#zsel:shape() == 1 and zsel:shape()[1] == 3 and zsel:item(1) == 1.5,
       "x[0-d int tensor] -> row 1")

-- integer N-D index: result shape = idx.shape + x.shape[2..]
local nd = paddle.to_tensor{ { 1, 2 }, { 2, 1 } }
local ndsel = xv[nd]
assert(#ndsel:shape() == 3 and ndsel:shape()[1] == 2
   and ndsel:shape()[2] == 2 and ndsel:shape()[3] == 3,
       "x[2-D int index] shape {2,2,3}")
assert(ndsel:item(1) == 1.5 and ndsel:item(4) == 4.5,
       "x[2-D int index] values follow the 1-based coords")

-- guards: a float index tensor and a bool mask with a mismatched dim
local okf, ef = pcall(function() return xv[full({1}, 0, F32)] end)
assert(not okf and tostring(ef):find("must be a bool mask", 1, true),
       "float index tensor rejected")
local okb, eb = pcall(function() return xv[full({3}, 1, BOOL)] end)
assert(not okb and tostring(eb):find("bool mask dim", 1, true),
       "bool mask dim mismatch rejected")

-- insight.Array as an index (soft dep D26): converted via DLPack, then the
-- same tensor path. An int64 Array {1,2} picks both rows.
local ok_ins, ins = pcall(require, "insight")
if ok_ins then
  local b = string.char(1, 0, 0, 0, 0, 0, 0, 0)
         .. string.char(2, 0, 0, 0, 0, 0, 0, 0)
  local arr = ins.from_dlpack({ 2 }, "i8", b)
  local asel = xv[arr]
  assert(#asel:shape() == 2 and asel:shape()[1] == 2
     and asel:item(1) == 1.5 and asel:item(4) == 4.5,
         "x[insight.Array int64 {1,2}] -> both rows")
end

-- --- arithmetic operators
local sum = x + x
assert(sum:numel() == 6 and sum[1]:item(1) == 4.0, "x+x element 4.0")
local prod = x * x
assert(prod[1]:item(1) == 4.0, "x*x element 4.0")
local neg = -x
assert(neg[1]:item(1) == -2.0, "-x element -2.0")

-- --- sol2 methods still reachable (orig_index lookup wins)
assert(x:ndim() == 2, "ndim")
assert(x:numel() == 6, "numel")
assert(x:dtype() == core.PD_DTYPE_FLOAT32, "dtype")
assert(x:is_contiguous() == 1, "is_contiguous")

-- --- __tostring does not crash and mentions shape
local ts = tostring(x)
assert(type(ts) == "string" and ts:find("shape=", 1, true) ~= nil,
       "tostring mentions shape")

-- --- Python-style repr ([] -> {}): header + nested values (2026-11-26)
local o2 = core.pd_op_full({2, 2}, 1.0, core.PD_DTYPE_FLOAT32, cpu)
local ts2 = tostring(o2)
assert(ts2:find("Tensor(shape={2, 2}, dtype=float32, place=Place(cpu)",
                1, true) ~= nil, "repr header matches Python form")
assert(ts2:find("stop_gradient=") ~= nil, "repr carries stop_gradient")
assert(ts2:find("{{1., 1.},\n        {1., 1.}})", 1, true) ~= nil,
       "repr nested values, numpy layout")

-- deeper nesting: each level indents one more space past the 7-wide base
local t3 = core.pd_op_full({2, 2, 2}, 1.0, core.PD_DTYPE_FLOAT32, cpu)
local ts3 = tostring(t3)
assert(ts3:find("{1., 1.},\n         {1., 1.}},", 1, true) ~= nil,
       "repr 3-d indent aligns inner rows (base 7 + two levels)")

-- --- scalar arithmetic: t + 5 / 5 + t promote the number to a full
-- tensor of the partner's shape and dtype (Python tensor math.py)
local s1 = o2 + 5
assert(s1:item(1) == 6.0 and s1:dtype() == core.PD_DTYPE_FLOAT32,
       "t + 5 scalar promote")
local s2 = 5 + o2
assert(s2:item(4) == 6.0, "5 + t scalar promote")
local s3 = o2 * 2 - 1
assert(s3:item(1) == 1.0, "chained scalar arithmetic")
local i64 = core.pd_op_full({3}, 2, core.PD_DTYPE_INT64, cpu)
assert((i64 + 1):dtype() == core.PD_DTYPE_INT64, "int64 + 1 stays int64")
local oke, erre = pcall(function() return "a" + o2 end)
assert(not oke, "string operand rejected")

-- --- unknown-attribute guard (no ':' / ',' -> spelling error, not slice)
local ok2, err = pcall(function() return x.shpae end)
assert(not ok2 and tostring(err):find("shpae", 1, true) ~= nil,
       "spelling guard for shpae")

-- --- out-of-range guard reports the 1-based index the user wrote
local ok3, err3 = pcall(function() return x[5] end)
assert(not ok3 and tostring(err3):find("5", 1, true) ~= nil,
       "out-of-range guard reports 1-based 5")

-- --- shape() takes no arguments: x:shape() == x:shape{} == the Size-like
-- 1-based dim sequence (hot-path bare table, api/README.md sec.2.3); a spec
-- form or positional arg is rejected (index the RESULT instead)
local sh1 = x:shape()
assert(#sh1 == 2 and sh1[1] == 2 and sh1[2] == 3, "x:shape() {2,3}")
local sh2 = x:shape{}
assert(#sh2 == 2 and sh2[1] == 2 and sh2[2] == 3, "x:shape{} == x:shape()")
local oks, es = pcall(function() return x:shape{ 1 } end)
assert(not oks and tostring(es):find("takes no arguments", 1, true),
       "x:shape{spec} rejected")
local okn, en = pcall(function() return x:shape(1) end)
assert(not okn and tostring(en):find("takes no arguments", 1, true),
       "x:shape(n) rejected")

print("TENSOR_SMOKE PASS")