-- busted port of tools/smoke/tensor_smoke.lua.
-- tensor.lua Lua face: metatable augmentation (__index / __tostring /
-- arithmetic) + 1-based indexing (number / table / string / Tensor) and the
-- shape() no-arg contract.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

local tensor_mod = require "paddle.tensor"
local paddle = require "paddle"

-- base tensors: 0-d scalar + 2x3 all-2.0
local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)
local z = core.pd_op_full({}, 2.5, core.PD_DTYPE_FLOAT32, cpu)
local x = core.pd_op_full({2, 3}, 2.0, core.PD_DTYPE_FLOAT32, cpu)
-- distinct-value 2x3 float32 (tensor-index cases need distinguishable rows)
local xv = paddle.to_tensor{ {1.5, 2.5, 3.5}, {4.5, 5.5, 6.5} }
local F32, BOOL = core.PD_DTYPE_FLOAT32, core.PD_DTYPE_BOOL
local function full(shape, v, dt) return core.pd_op_full(shape, v, dt, cpu) end

describe("paddle.Tensor lua face", function()
  it("item(): 0-d scalar via the C++ binding", function()
    assert(z:item() == 2.5, "item() 0-d")
  end)

  it("indexes by number (first / last row, 1-based)", function()
    local r1 = x[1]
    assert(#r1:shape() == 1 and r1:shape()[1] == 3, "x[1] first row")
    assert(r1:item(2) == 2.0, "row element value")
    local rn = x[-1]
    assert(#rn:shape() == 1 and rn:shape()[1] == 3, "x[-1] last row")
  end)

  it("indexes by table (both axes decrease -> 0-d)", function()
    local el = x[{2, 1}]
    assert(#el:shape() == 0, "x[{2,1}] is 0-d")
    assert(el:item() == 2.0, "x[{2,1}] value")
    local el2 = x[{2, 3}]
    assert(#el2:shape() == 0 and el2:item() == 2.0, "x[{2,3}] 0-d value")
  end)

  it("indexes by string slice (half-open 1-based, steps, clamps)", function()
    local all = x["1:3, :"]
    assert(#all:shape() == 2 and all:shape()[1] == 2 and all:shape()[2] == 3,
      "x[\"1:3, :\"] = whole {2,3}")
    local s1 = x["1:2, :"]
    assert(#s1:shape() == 2 and s1:shape()[1] == 1 and s1:shape()[2] == 3,
      "x[\"1:2, :\"] first row")
    local ident = x[":"]
    assert(ident:shape()[1] == 2 and ident:shape()[2] == 3, "x[\":\"] identity")
    local rev = x["::-1"]
    assert(rev:shape()[1] == 2 and rev:shape()[2] == 3, "x[\"::-1\"] shape")
    local odd = x["1:3:2, :"]
    assert(#odd:shape() == 2 and odd:shape()[1] == 1 and odd:shape()[2] == 3,
      "x[\"1:3:2, :\"] one row")
    local tail = x["2:, :"]
    assert(#tail:shape() == 2 and tail:shape()[1] == 1
      and tail:shape()[2] == 3, "x[\"2:, :\"] last row")
    local head = x[":2, :"]
    assert(#head:shape() == 2 and head:shape()[1] == 1
      and head:shape()[2] == 3, "x[\":2, :\"] first row")
    local step2 = x["::2, :"]
    assert(#step2:shape() == 2 and step2:shape()[1] == 1
      and step2:shape()[2] == 3, "x[\"::2, :\"] one row")
    local up3 = x[":3, :"]
    assert(#up3:shape() == 2 and up3:shape()[1] == 2
      and up3:shape()[2] == 3, "x[\":3, :\"] clamps to all rows")
  end)

  it("out-of-range element indices error with 1-based axis and index",
    function()
    -- Reference: all out-of-range integer indices raise (no empty tensor),
    -- and the numbers a user sees are 1-based (C4). Verified against the
    -- reference implementation: both the first and a later axis raise.
    local ok1, e1 = pcall(function() return x[3] end)   -- x is 2x3
    assert(not ok1 and tostring(e1):find("index 3 out of range for axis 1",
      1, true), "x[3]: " .. tostring(e1))
    local ok2, e2 = pcall(function() return x["2,44"] end)
    assert(not ok2 and tostring(e2):find("index 44 out of range for axis 2",
      1, true), "x['2,44']: " .. tostring(e2))
    local ok3, e3 = pcall(function() return x["444,44"] end)
    assert(not ok3 and tostring(e3):find("index 444 out of range for axis 1",
      1, true), "x['444,44']: " .. tostring(e3))
    local ok4, e4 = pcall(function() return x["1,-4"] end)
    assert(not ok4 and tostring(e4):find("index -4 out of range for axis 2",
      1, true), "x['1,-4']: " .. tostring(e4))
    -- a slice is lenient (out-of-range clamps to empty, like the reference)
    local s = x["2,44:45"]
    assert(#s:shape() == 2 and s:shape()[1] == 1 and s:shape()[2] == 0,
      "out-of-range slice clamps to empty")
     -- negative bare index in a string spec resolves from the end
    local last = x["2,-1"]
    assert(last:shape()[1] == 1 and last:item(1) == 2.0,
      "x['2,-1'] last column of row 2")
  end)

  it("indexes by a mixed spec table (max-freedom rule)", function()    -- a table containing a STRING element concatenates spec pieces: numbers
    -- become literal text, strings pass verbatim, joined by ",".
    local mixed1 = x[{1, "1:3"}]
    local str1 = x["1,1:3"]
    assert(#mixed1:shape() == #str1:shape()
      and mixed1:shape()[1] == str1:shape()[1]
      and mixed1:shape()[2] == str1:shape()[2],
      "x[{1, '1:3'}] == x['1,1:3'] shape")
    assert(mixed1:item(1) == str1:item(1), "x[{1, '1:3'}] value")

    local mixed2 = x[{"1:2", "1:3"}]
    assert(#mixed2:shape() == 2 and mixed2:shape()[1] == 1
      and mixed2:shape()[2] == 2, "x[{'1:2', '1:3'}] shape {1,2}")

    -- 3-D: a comma-holding string piece contributes the dims it covers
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
    local mb = x3[{"2", "2:4", "3"}]
    assert(mb:shape()[1] == ma:shape()[1] and mb:shape()[2] == ma:shape()[2]
      and mb:shape()[3] == ma:shape()[3],
      "x3[{'2','2:4','3'}] == x3['2,2:4,3']")

    -- a closed {lo,hi} interval cannot mix with string pieces
    local okm, em = pcall(function() return x[{ {1, 2}, "1:3" }] end)
    assert(not okm and tostring(em):find("mixed index table", 1, true),
      "closed interval + string rejected with hint")

    -- a pure number table still squeezes
    local pnum = x[{1, 2}]
    assert(#pnum:shape() == 0, "x[{1,2}] pure-number table still 0-d")
  end)

  it("indexes by Tensor (bool mask / integer index, 1-based contents)", function()
    -- bool mask, same rank: true where xv == 5.5 -> element (2,2)
    local bm = core.pd_op_equal(xv, full({2, 3}, 5.5, F32))
    local sel = xv[bm]
    assert(#sel:shape() == 1 and sel:shape()[1] == 1 and sel:item(1) == 5.5,
      "x[bool mask] same-rank -> masked_select 5.5")

    -- bool mask, lower rank (row mask) [true,false] picks row 1
    local rowmask = core.pd_op_equal(
      paddle.to_tensor{ { 1, 0 }, dtype = paddle.int64 },
      paddle.to_tensor{ { 1, 1 }, dtype = paddle.int64 })
    local rsel = xv[rowmask]
    assert(#rsel:shape() == 2 and rsel:shape()[1] == 1
      and rsel:shape()[2] == 3, "x[1-D bool mask] shape {1,3}")
    assert(rsel:item(1) == 1.5 and rsel:item(3) == 3.5,
      "x[1-D bool mask] -> gather_nd(nonzero) picks row 1")

    -- integer 1-D index, 1-based contents: {2} picks row 2 (value 4.5).
    -- Index tensors carry INTEGER semantics, so they say dtype = paddle.int64
    -- (to_tensor's default is the default dtype, float32).
    local picked = xv[paddle.to_tensor{ { 2 }, dtype = paddle.int64 }]
    assert(#picked:shape() == 2 and picked:shape()[1] == 1
      and picked:item(1) == 4.5, "x[tensor{2}] is 1-based -> row 2")
    local both = xv[paddle.to_tensor{ { 1, 2 }, dtype = paddle.int64 }]
    assert(both:shape()[1] == 2 and both:item(1) == 1.5
      and both:item(4) == 4.5, "x[tensor{1,2}] keeps 1-based order")

    -- integer 0-d index behaves like a plain integer row pick
    local zidx = core.pd_op_full({}, 1, core.PD_DTYPE_INT64, cpu)
    local zsel = xv[zidx]
    assert(#zsel:shape() == 1 and zsel:shape()[1] == 3
      and zsel:item(1) == 1.5, "x[0-d int tensor] -> row 1")

    -- integer N-D index: result shape = idx.shape + x.shape[2..]
    local nd = paddle.to_tensor{ { { 1, 2 }, { 2, 1 } }, dtype = paddle.int64 }
    local ndsel = xv[nd]
    assert(#ndsel:shape() == 3 and ndsel:shape()[1] == 2
      and ndsel:shape()[2] == 2 and ndsel:shape()[3] == 3,
      "x[2-D int index] shape {2,2,3}")
    assert(ndsel:item(1) == 1.5 and ndsel:item(4) == 4.5,
      "x[2-D int index] values follow the 1-based coords")

    -- guards: a float index tensor, a bool mask with a mismatched dim
    local okf, ef = pcall(function() return xv[full({1}, 0, F32)] end)
    assert(not okf and tostring(ef):find("must be a bool mask", 1, true),
      "float index tensor rejected")
    local okb, eb = pcall(function() return xv[full({3}, 1, BOOL)] end)
    assert(not okb and tostring(eb):find("bool mask dim", 1, true),
      "bool mask dim mismatch rejected")

    -- insight.Array as an index (soft dep D26): an int64 Array {1,2}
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
  end)

  it("supports the arithmetic operators", function()
    local sum = x + x
    assert(sum:numel() == 6 and sum[1]:item(1) == 4.0, "x+x element 4.0")
    local prod = x * x
    assert(prod[1]:item(1) == 4.0, "x*x element 4.0")
    local neg = -x
    assert(neg[1]:item(1) == -2.0, "-x element -2.0")
  end)

  it("keeps the sol2 methods reachable (orig_index lookup wins)", function()
    assert(x.ndim == 2, "ndim")
    assert(x:numel() == 6, "numel")
    assert(tostring(x.dtype) == "float32", "dtype")
    assert(x:is_contiguous() == true, "is_contiguous (bool, Python-aligned)")
  end)

  it("stringifies as the Python repr (braces swapped)", function()
    local ts = tostring(x)
    assert(type(ts) == "string" and ts:find("shape=", 1, true) ~= nil,
      "tostring mentions shape")
    local o2 = core.pd_op_full({2, 2}, 1.0, core.PD_DTYPE_FLOAT32, cpu)
    local ts2 = tostring(o2)
    assert(ts2:find("Tensor(shape={2, 2}, dtype=float32, place=Place(cpu)",
      1, true) ~= nil, "repr header matches Python form")
    assert(ts2:find("stop_gradient=") ~= nil, "repr carries stop_gradient")
    assert(ts2:find("{{1., 1.},\n        {1., 1.}})", 1, true) ~= nil,
      "repr nested values, numpy layout")
    local t3 = core.pd_op_full({2, 2, 2}, 1.0, core.PD_DTYPE_FLOAT32, cpu)
    local ts3 = tostring(t3)
    assert(ts3:find("{1., 1.},\n         {1., 1.}},", 1, true) ~= nil,
      "repr 3-d indent aligns inner rows (base 7 + two levels)")
  end)

  it("promotes a number operand to the partner's shape and dtype", function()
    local o2 = core.pd_op_full({2, 2}, 1.0, core.PD_DTYPE_FLOAT32, cpu)
    local s1 = o2 + 5
    assert(s1:item(1) == 6.0 and tostring(s1.dtype) == "float32",
      "t + 5 scalar promote")
    local s2 = 5 + o2
    assert(s2:item(4) == 6.0, "5 + t scalar promote")
    local s3 = o2 * 2 - 1
    assert(s3:item(1) == 1.0, "chained scalar arithmetic")
    local i64 = core.pd_op_full({3}, 2, core.PD_DTYPE_INT64, cpu)
    assert(tostring((i64 + 1).dtype) == "int64", "int64 + 1 stays int64")
    local oke = pcall(function() return "a" + o2 end)
    assert(not oke, "string operand rejected")
  end)

  it("guards unknown attributes and out-of-range indices", function()
    -- no ':' / ',' in the key -> a spelling error, not a slice
    local ok2, err = pcall(function() return x.shpae end)
    assert(not ok2 and tostring(err):find("shpae", 1, true) ~= nil,
      "spelling guard for shpae")
    -- reports the 1-based index the user wrote
    local ok3, err3 = pcall(function() return x[5] end)
    assert(not ok3 and tostring(err3):find("5", 1, true) ~= nil,
      "out-of-range guard reports 1-based 5")
  end)

  it("exposes shape as a property AND a callable (Python getter, Lua idiom)",
    function()
    local sh1 = x.shape
    assert(#sh1 == 2 and sh1[1] == 2 and sh1[2] == 3, "x.shape {2,3}")
    assert(x.shape() == sh1, "x.shape() same Size")
    assert(x:shape() == sh1, "x:shape() method sugar, same Size")
    assert(x.shape[2] == 3, "index the property directly")
  end)
end)

-- ③ (2026-12-04): every public Tensor method is an argrule contract with
-- the `self` rule, so misuse gets a Lua error + usage block instead of a
-- sol2 stack-index message, and extra arguments are no longer ignored.
describe("Tensor method contracts (argrule self rule)", function()
  it("rejects extra arguments on zero-parameter methods", function()
    local ok1, e1 = pcall(function() return x:numel(1) end)
    assert(not ok1 and tostring(e1):find("too many arguments", 1, true),
      "x:numel(1) rejected (was silently ignored): " .. tostring(e1))
  end)

  it("nudges ':' when '.' drops self", function()
    local ok1, e1 = pcall(function() return x.numel(1) end)
    assert(not ok1 and tostring(e1):find("method calls use ':'", 1, true),
      "dot call nudges ':' : " .. tostring(e1))
  end)

  it("type-checks the argument slots before any C++ call", function()
    local ok1, e1 = pcall(function() return x:set_stop_gradient("x") end)
    assert(not ok1 and tostring(e1):find("bad argument #2 'value'", 1, true),
      "set_stop_gradient type: " .. tostring(e1))
    local ok2, e2 = pcall(function() return x:copy_from(1) end)
    assert(not ok2 and tostring(e2):find("bad argument #2 'src'", 1, true),
      "copy_from type: " .. tostring(e2))
    local ok3, e3 = pcall(function() return x:item(1.5) end)
    assert(not ok3 and tostring(e3):find("bad argument #2 'index'", 1, true),
      "item integer check: " .. tostring(e3))
  end)

  it("exposes the metadata getters as properties", function()
    assert(x.ndim == 2, "x.ndim")
    assert(tostring(x.dtype) == "float32", "x.dtype")
    assert(type(x.name) == "string", "x.name")
    assert(x.grad == nil, "x.grad nil before backward")
    x:set_stop_gradient{ value = true }
    assert(x.stop_gradient == true, "set via the named table")
    x:set_stop_gradient{ value = false }
    assert(x.stop_gradient == false, "restored")
  end)

  it("retain_grads populates t.grad of a NON-LEAF (Python eager_method.cc:978)",
    function()
    -- without retain: a non-leaf's grad stays nil, exactly like Python None
    local a = paddle.to_tensor{ 1.5, 2.5 }
    a:set_stop_gradient(false)
    local out = paddle.add(a, a)
    out:backward()
    assert(out.grad == nil, "non-leaf grad nil without retain")
    -- with retain_grads the per-node hook copies the incoming grad in
    local c = paddle.to_tensor{ 2.5, 3.5 }
    c:set_stop_gradient(false)
    local o2 = paddle.multiply(c, c)
    o2:retain_grads()
    o2:backward()
    local g = o2.grad
    assert(g ~= nil, "retain_grads populated out.grad")
    assert(g:shape()[1] == 2, "grad shape {2}")
    -- the retained value is the gradient flowing AT o2 (the backward seed
    -- ones), exactly like Python: out2.retain_grads(); out2.backward()
    -- gives out2.grad == [1.]
    assert(g:item(1) == 1.0 and g:item(2) == 1.0, "retained grad is the seed ones")
  end)

  it("keeps Python truthiness for 0/1 bool arguments", function()
    x:set_stop_gradient(0)
    assert(x.stop_gradient == false, "0 is false (Python), not Lua-true")
    x:set_stop_gradient(1)
    assert(x.stop_gradient == true, "1 is true")
    x:set_stop_gradient(false)
  end)

  it("copy_from copies data into the existing storage", function()
    local a = paddle.full{ { 2, 2 }, 1.0 }     -- float32, matches zeros
    local b = paddle.zeros{ 2, 2 }
    assert(b:item(1) == 0.0, "zeros start at 0")
    b:copy_from(a)
    assert(b:item(1) == 1.0 and b:item(4) == 1.0, "data copied")
  end)
end)

-- 2026-12-04 (clone batch): Python's Tensor.clone IS assign_ad_func
-- (eager_method.cc:917), and pd_op_assign is the same function, so the copy
-- is deep (own storage) and gradient-propagating (the Python doc's
-- clone_x**2 -> both grads == 2x example flows through untouched).
describe("Tensor clone (== assign, stays in the graph)", function()
  it("is a deep copy with independent storage", function()
    local a = paddle.full{ { 2, 2 }, 4.0 }     -- float32
    local c = a:clone()
    assert(tostring(c) == tostring(a), "same contents: " .. tostring(c))
    local one = paddle.full{ { 2, 2 }, 9.0 }   -- float32, matches
    c:copy_from(one)
    assert(a:item(1) == 4.0, "source unchanged after mutating the clone")
    assert(c:item(1) == 9.0, "clone took the new data")
  end)

  it("keeps gradient propagation (Python doc example)", function()
    local x0 = core.pd_op_full({2}, 1.0, F32, cpu)
    x0:set_stop_gradient(false)
    local cx = x0:clone()
    assert(cx.stop_gradient == false, "clone inherits stop_gradient=false")
    -- y = cx^2 -> y.backward() -> the gradient must flow THROUGH the clone
    -- back to the source (x0.grad == 2x, creation.py). cx.grad stays nil
    -- because retain_grads is not ported (intermediates need it in Paddle);
    -- the source's populated grad is the proof the clone is in the graph.
    local y = core.pd_op_sum(core.pd_op_multiply(cx, cx), {}, 0, 0)
    y:backward()
    local gx = x0.grad
    assert(gx ~= nil and gx:item(1) == 2.0, "source grad flows: " ..
      tostring(gx and gx:item(1)))
  end)

  it("top-level paddle.clone(x) and the to(copy=true) path", function()
    local a = paddle.to_tensor{ { 5.0, 6.0 } }
    local c = paddle.clone(a)
    assert(tostring(c) == tostring(a), "paddle.clone mirrors x:clone()")
    local d = a:to{ copy = true }
    assert(d ~= a, "to{copy=true} returns a fresh tensor")
    assert(d:item(1) == 5.0 and d:item(2) == 6.0, "same values")
    local e = a:to{ dtype = "float32", copy = true }
    assert(e ~= a, "copy=true with matching dtype still clones")
  end)

  it("keeps the zero-argument contract", function()
    local ok1, e1 = pcall(function() return x:clone(1) end)
    assert(not ok1 and tostring(e1):find("too many arguments", 1, true),
      "clone(1) rejected: " .. tostring(e1))
    local ok2, e2 = pcall(paddle.clone, 5)
    assert(not ok2 and tostring(e2):find("bad argument #1 'x'", 1, true),
      "paddle.clone(5): " .. tostring(e2))
  end)

  it("to() propagates stop_gradient across the cast/move", function()
    local a = paddle.full{ { 2, 2 }, 3.0 }
    a:set_stop_gradient(false)
    local c = a:to{ dtype = "float64" }          -- cast path
    assert(c.dtype ~= a.dtype, "dtype changed")
    assert(c.stop_gradient == false,
      "cast keeps stop_gradient=false (tensor_patch_methods.py:738)")
    assert(a:to{}.stop_gradient == false, "no-op to() keeps it too")
  end)

  it("to() accepts a dtype OBJECT as the positional target (Python parity)",
  function()
    local a = paddle.full{ { 2, 2 }, 3.0 }
    local c = a:to(paddle.float64)
    assert(c.dtype == paddle.float64, "positional dtype object casts")
    assert(tostring(c.dtype) == "float64", "canonical name via tostring")
    local d = a:to{ dtype = paddle.float32 }
    assert(d.dtype == paddle.float32, "named dtype object casts")
  end)
end)

-- 2026-12-05: x.T -- reversed-dimension transpose (framework.py:2589; 1-D
-- returns itself), served as a Tensor ATTRIBUTE, not a method.
describe("Tensor.T (reversed dims)", function()
  it("transposes shape and values", function()
    local a = paddle.to_tensor{ { 1.5, 2.5, 3.5 }, { 4.5, 5.5, 6.5 } }
    local at = a.T
    assert(at:shape()[1] == 3 and at:shape()[2] == 2,
      "shape reversed: " .. tostring(at))
    assert(at:item(1) == 1.5 and at:item(2) == 4.5 and at:item(4) == 5.5,
      "values transposed")
  end)

  it("3-D reverses all dims", function()
    local a = paddle.to_tensor{ { { 1.0, 2.0 } }, { { 3.0, 4.0 } } } -- {2,1,2}
    local at = a.T
    assert(at:shape()[1] == 2 and at:shape()[2] == 1 and at:shape()[3] == 2,
      "3-D dims reversed: " .. tostring(at))
  end)

  it("1-D returns itself", function()
    local a = paddle.to_tensor{ 1.0, 2.0, 3.0 }
    assert(a.T == a, "1-D T returns the same tensor")
  end)

  it("double transpose recovers the original values", function()
    local a = paddle.to_tensor{ { 1.0, 2.0 }, { 3.0, 4.0 } }
    local at = a.T.T
    assert(at:shape()[1] == 2 and at:shape()[2] == 2, "back to {2,2}")
    assert(at:item(1) == 1.0 and at:item(2) == 2.0 and at:item(3) == 3.0
      and at:item(4) == 4.0, "values back in original order")
  end)
end)

-- Q-30 regression anchors: strided views carry the right data (strides are
-- correct); only the read layer (to_host_buffer) is stride-blind. These
-- assert the CORRECT values through clone (which materializes strides), so
-- they hold today AND after the Q-30 C fix removes the materialization.
describe("strided views carry correct data (Q-30 anchors)", function()
  local a = paddle.to_tensor{ { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } }

  it("reverse-row slice holds the reversed rows", function()
    local r = a["::-1"]:clone()          -- clone materializes the strides
    assert(r:shape()[1] == 2 and r:shape()[2] == 3, "shape kept")
    assert(r:item(1) == 4.0 and r:item(2) == 5.0 and r:item(3) == 6.0,
      "row 0 is the source row 1")
    assert(r:item(4) == 1.0 and r:item(6) == 3.0,
      "row 1 is the source row 0 (not OOB zeros)")
  end)

  it("column slice holds the picked column", function()
    local s = a[{ "1:2, 2:3" }]:clone()
    assert(s:shape()[1] == 1 and s:shape()[2] == 1, "shape {1,1}")
    assert(s:item(1) == 2.0, "element at row 0, col 1")
  end)

  it("reverse-column slice holds reversed columns", function()
    local s = a[{ "1:2, ::-1" }]:clone()
    assert(s:item(1) == 3.0 and s:item(2) == 2.0 and s:item(3) == 1.0,
      "reversed columns: " .. tostring(s))
  end)
end)

-- 2026-12-05: the remaining P5 core-method face -- detach / clear_gradient
-- (+ clear_grad alias) / name / set_name / element_size / tolist.
-- Upstream refs: eager_method.cc:1441 tensor_method_detach, :1066
-- tensor_clear_gradient; framework.py:2306/2435/2479; tensor_patch_methods.py:838.
describe("Tensor detach / clear_gradient / name / element_size / tolist",
  function()
  it("detach() shares storage and cuts the graph", function()
    local w = full({ 2 }, 3.0, F32)
    w:set_stop_gradient(false)
    w:set_name("leaf_w")
    local d = w:detach()
    assert(d ~= w, "detach returns a new tensor")
    assert(d:item(1) == 3.0 and d:shape()[1] == 2,
      "same storage and shape")
    assert(d.stop_gradient == true,
      "fresh autograd meta reports stop_gradient=true")
    assert(w.stop_gradient == false, "source keeps its grad state")
    assert(d.name == "leaf_w", "detach keeps the name")
  end)

  it("clear_gradient() zeroes an accumulated leaf grad in place", function()
    local w = full({ 2 }, 3.0, F32)
    w:set_stop_gradient(false)
    local y = core.pd_op_sum(core.pd_op_multiply(w, w), {}, 0, 0)
    y:backward()                       -- w.grad = 2w = 6.0 per element
    local g = w.grad
    assert(g ~= nil and g:item(1) == 6.0, "grad accumulated first")
    w:clear_gradient()
    g = w.grad
    assert(g ~= nil and g:item(1) == 0.0 and g:item(2) == 0.0,
      "grad zeroed in place (same shell)")
  end)

  it("clear_gradient{set_to_zero=false} releases the grad buffer", function()
    local w = full({ 2 }, 3.0, F32)
    w:set_stop_gradient(false)
    local y = core.pd_op_sum(core.pd_op_multiply(w, w), {}, 0, 0)
    y:backward()
    assert(w.grad ~= nil, "grad accumulated first")
    w:clear_gradient{ set_to_zero = false }
    assert(w.grad == nil, "grad memory holder released")
  end)

  it("clear_grad() is the alias spelling", function()
    local w = full({ 2 }, 3.0, F32)
    w:set_stop_gradient(false)
    local y = core.pd_op_sum(core.pd_op_multiply(w, w), {}, 0, 0)
    y:backward()
    w:clear_grad()
    local g = w.grad
    assert(g ~= nil and g:item(2) == 0.0, "alias zeroes like clear_gradient")
  end)

  it("name() / set_name() round-trip", function()
    local t = full({ 2 }, 1.0, F32)
    assert(type(t.name) == "string", "name is a string")
    t:set_name("weights/0")
    assert(t.name == "weights/0", "set_name round-trips")
  end)

  it("element_size() reports the dtype's element bytes", function()
    assert(full({ 2 }, 1.0, F32):element_size() == 4, "float32 -> 4")
    assert(full({ 2 }, 1.0, core.PD_DTYPE_FLOAT64):element_size() == 8,
      "float64 -> 8")
    assert(full({ 2 }, 1.0, core.PD_DTYPE_BOOL):element_size() == 1,
      "bool -> 1")
  end)

  it("len() == shape[0]; 0-D rejected", function()
    assert(x:len() == 2, "len == first dim")
    assert(paddle.to_tensor{ 1, 2, 3 }:len() == 3, "1-D len == 3")
    local ok, e = pcall(function() return z:len() end)
    assert(not ok and tostring(e):find("0-D", 1, true),
      "0-D len rejected: " .. tostring(e))
  end)

  it("x.place is a Place value (attribute)", function()
    assert(x.place == paddle.CPUPlace(), "x.place == CPUPlace()")
    assert(tostring(x.place) == "Place(cpu)", "repr: " .. tostring(x.place))
  end)

  it("register_hook observes the incoming gradient (nil keeps it)", function()
    local w = full({ 2 }, 2.0, F32)
    w:set_stop_gradient(false)
    local seen = {}
    local h = w:register_hook(function(grad)
      seen[1] = grad:item(1)
      return nil                        -- Python None: keep the gradient
    end)
    local y = core.pd_op_sum(core.pd_op_multiply(w, w), {}, 0, 0)
    y:backward()                        -- dw = 2w = 4.0
    assert(seen[1] == 4.0, "hook saw the incoming gradient")
    assert(w.grad:item(1) == 4.0, "nil return keeps the gradient")
    h:remove()
  end)

  it("a hook's return value replaces the gradient", function()
    local w = full({ 2 }, 2.0, F32)
    w:set_stop_gradient(false)
    local hh = w:register_hook(function(grad) return grad * 2 end)
    local y = core.pd_op_sum(core.pd_op_multiply(w, w), {}, 0, 0)
    y:backward()                        -- dw would be 4.0; hook doubles -> 8.0
    assert(w.grad:item(1) == 8.0, "replaced gradient: " ..
      tostring(w.grad:item(1)))
    hh:remove()
  end)

  it("hooks fire on non-leaf tensors (the loss sees the seed)", function()
    local x = full({ 2 }, 1.0, F32)
    x:set_stop_gradient(false)
    local y = core.pd_op_sum(core.pd_op_multiply(x, x), {}, 0, 0)
    local seen = {}
    local h = y:register_hook(function(grad)
      seen[1] = grad:item()             -- 0-d seed gradient = 1.0
      return nil
    end)
    y:backward()
    assert(seen[1] == 1.0, "non-leaf hook saw the seed: " .. tostring(seen[1]))
    assert(x.grad:item(1) == 2.0, "x.grad == 2x")
    h:remove()
  end)

  it("register_hook rejects stop_gradient; remove stops firing", function()    local s = full({ 2 }, 1.0, F32)     -- fresh: stop_gradient=true by default
    local ok1, e1 = pcall(function()
      return s:register_hook(function() end)
    end)
    assert(not ok1 and tostring(e1):find("stop gradient", 1, true),
      "stop_gradient tensor rejected: " .. tostring(e1))
    local w = full({ 2 }, 2.0, F32)
    w:set_stop_gradient(false)
    local n = 0
    local h = w:register_hook(function() n = n + 1; return nil end)
    local function run()
      local y = core.pd_op_sum(core.pd_op_multiply(w, w), {}, 0, 0)
      y:backward()
    end
    run()
    assert(n == 1, "hook fired once")
    h:remove()
    run()
    assert(n == 1, "hook did not fire after remove")
  end)

  it("tolist() nests the values (0-d unwraps to scalar)", function()
    assert(z:tolist() == 2.5, "0-d -> scalar")
    local a = paddle.to_tensor{ { 1.5, 2.5 }, { 3.5, 4.5 } }
    local l = a:tolist()
    assert(l[1][1] == 1.5 and l[1][2] == 2.5 and l[2][1] == 3.5
      and l[2][2] == 4.5, "nested row-major values")
    local flat = paddle.to_tensor{ 7, 8, 9 }:tolist()
    assert(#flat == 3 and flat[1] == 7 and flat[3] == 9, "1-D -> flat table")
  end)

  it("tolist() reads a strided view through the materialized layout", function()
    local a = paddle.to_tensor{ { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } }
    local l = a.T:tolist()   -- Q-30: to_host_buffer materializes strides
    assert(l[1][1] == 1.0 and l[1][2] == 4.0 and l[3][1] == 3.0
      and l[3][2] == 6.0, "transposed values nested correctly")
  end)

  it("keeps the argument contracts", function()
    local ok1, e1 = pcall(function() return x:detach(1) end)
    assert(not ok1 and tostring(e1):find("too many arguments", 1, true),
      "detach(1) rejected: " .. tostring(e1))
    local ok2, e2 = pcall(function() return x:clear_gradient(1, 2) end)
    assert(not ok2, "clear_gradient(1, 2) rejected: " .. tostring(e2))
    local ok3, e3 = pcall(function() return x:set_name(5) end)
    assert(not ok3, "set_name(5) rejected: " .. tostring(e3))
    local ok4, e4 = pcall(function() return x:tolist(1) end)
    assert(not ok4, "tolist(1) rejected: " .. tostring(e4))
  end)
end)

-- operator method face (api/tensor.md sec.1.4): x:abs() / x:sum{axis=1}
-- are the curated argrule functions with the tensor bound to the x slot.
describe("Tensor operator methods", function()
  it("unary methods match the top-level call", function()
    local a = paddle.ones{ 2, 2 }
    assert(a:abs():tolist()[1][1] == 1.0, "x:abs()")
    assert(a:sqrt():tolist()[1][1] == 1.0, "x:sqrt()")
    assert(a:log10():tolist()[1][1] == 0.0, "x:log10()")
  end)

  it("binary methods bind self as x (positional and named)", function()
    local a = paddle.ones{ 2, 2 }
    local b = paddle.ones{ 2, 2 }
    assert(a:add(b):item(1) == 2.0, "x:add(y)")
    assert(a:add{ y = b, alpha = 2.0 }:item(1) == 3.0,
      "x:add{y=, alpha=} scales y")
    assert(a:maximum(b):item(1) == 1.0, "x:maximum(y)")
    assert(a:subtract(b):item(1) == 0.0, "x:subtract(y)")
  end)

  it("reduction methods default to full reduce; axis form works", function()
    local a = paddle.to_tensor{ { 1.5, 2.5 }, { 3.5, 4.5 } }  -- float32
    assert(a:sum():item() == 12.0, "x:sum() full reduce")
    local s = a:sum{ axis = 1 }
    assert(s:tolist()[1] == 5.0 and s:tolist()[2] == 7.0,
      "x:sum{axis=1} reduces dim 1: " .. tostring(s))
    assert(a:mean():item() == 3.0, "x:mean()")
  end)

  it("argmax is 1-based; topk returns values and indices; cast", function()
    local a = paddle.to_tensor{ 1.0, 5.0, 2.0 }
    assert(a:argmax{ axis = 1 }:item() == 2,
      "x:argmax{axis=1} 1-based: " .. tostring(a:argmax{ axis = 1 }:item()))
    local v, idx = a:topk(1)
    assert(v:item(1) == 5.0 and idx:item(1) == 2, "x:topk(1)")
    assert(a:cast{ dtype = "float64" }:element_size() == 8, "x:cast{}")
  end)

  it("typo keys are still rejected by argrule", function()
    local a = paddle.to_tensor{ { 1.0, 2.0 } }
    local ok1, e1 = pcall(function() return a:sum{ axes = 1 } end)
    assert(not ok1, "x:sum{axes=} must be rejected: " .. tostring(e1))
    local ok2, e2 = pcall(function() return a:abs(1) end)
    assert(not ok2, "x:abs(1) rejected: " .. tostring(e2))
  end)
end)

-- Insight7 interop (D26): x:to_insight() -> insight.Array; paddle.from_insight
-- (plan/api/tensor.md sec.2.4; upstream face is x.numpy(), framework.py:1981).
-- COPY-based over host bytes (to_host_bytes materializes strides, Q-30);
-- zero-copy DLPack crossing is Q-22. Insight7 is a SOFT dependency -- the
-- requires are pcall'd, so these cases SKIP (count as pass) when absent.
describe("Tensor <-> Insight7", function()
  local ok_ins = pcall(require, "insight")
  if not ok_ins then
    print("SKIP Insight7 interop: insight module not loadable")
    return
  end

  it("to_insight() -> Array with shape preserved", function()
    local a = paddle.to_tensor{ { 1.5, 2.5 }, { 3.5, 4.5 } }
    local arr = a:to_insight()
    assert(type(arr) == "userdata", "Array is a userdata")
    assert(arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[2] == 2,
      "shape preserved")
  end)

  it("paddle.from_insight() -> Tensor round-trip", function()
    local a = paddle.to_tensor{ { 1.5, 2.5 }, { 3.5, 4.5 } }   -- float32
    local back = paddle.from_insight(a:to_insight())
    assert(back:shape()[1] == 2 and back:shape()[2] == 2, "shape back")
    assert(back.dtype == a.dtype, "dtype preserved")
    assert(back:item(1) == 1.5 and back:item(2) == 2.5
      and back:item(4) == 4.5, "values back")
  end)

  it("int64 and 0-d round-trip", function()
    local i = paddle.to_tensor{ { 7, 8 }, dtype = paddle.int64 }
    local ib = paddle.from_insight(i:to_insight())
    assert(ib.dtype == i.dtype and ib:item(1) == 7 and ib:item(2) == 8,
      "int64 round-trip")
    local s = full({}, 2.5, F32)                      -- 0-d float32
    local sb = paddle.from_insight(s:to_insight())
    assert(#sb:shape() == 0 and sb:item() == 2.5, "0-d round-trip")
  end)

  it("to_insight() on a strided view reads materialized strides", function()
    local a = paddle.to_tensor{ { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } }
    local arr = a.T:to_insight()          -- Q-30 materialization
    assert(arr.shape[1] == 3 and arr.shape[2] == 2, "transposed shape")
    local back = paddle.from_insight(arr)
    assert(back:item(1) == 1.0 and back:item(2) == 4.0
      and back:item(3) == 2.0, "transposed values")
  end)

  it("keeps the argument contracts", function()
    local ok1, e1 = pcall(function() return x:to_insight(1) end)
    assert(not ok1 and tostring(e1):find("too many arguments", 1, true),
      "to_insight(1) rejected: " .. tostring(e1))
    local ok2, e2 = pcall(paddle.from_insight, 5)
    assert(not ok2, "from_insight(5) rejected: " .. tostring(e2))
  end)
end)
