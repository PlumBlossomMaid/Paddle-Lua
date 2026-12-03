-- spec/size_spec.lua -- paddle.Size (size.lua) + tensor:shape() integration.
-- Python ground truth was probed against real paddle (2026-12-04):
--   type=Size, repr "paddle.Size([2, 3])", s[-1] wraps negative, len(s),
--   element-wise ==, iteration, slices return a Size, t.shape IS a Size.
-- Deviations forced by the platform (documented in size.lua):
--   * indexing is 1-BASED (C4; Python s[0] is our s[1]);
--   * out-of-range / fractional indexes are NIL, not Python's IndexError
--     -- sol2's table -> std::vector conversion (every op's shape arg)
--     probes index 0 and n+1 and requires both to be nil (probed:
--     pd_op_zeros on a len-2 Size makes exactly two __index calls,
--     keys 0 and 3);
--   * slices are not ported (no slice literal in Lua);
--   * Size == plain-table is not asserted: Lua 5.1/LuaJIT only consult
--     __eq when BOTH operands carry the metamethod, so only Size == Size
--     is portable (Python's s == [2,3] has no portable Lua equivalent).

package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, P = pcall(require, "paddle")
assert(ok, "require paddle: " .. tostring(P))
local helper = require "spec_helper"
local unpack = table.unpack or unpack

local function assert_is_size(v, msg)
  assert(type(v) == "table", (msg or "value") .. ": not a table")
  assert(getmetatable(v) == getmetatable(P.Size{}),
         (msg or "value") .. ": not a paddle.Size")
end

describe("paddle.Size construction", function()
  it("builds from a list, an empty call and an empty list", function()
    local s = P.Size{ 2, 3 }
    assert(#s == 2 and s[1] == 2 and s[2] == 3, "Size{2,3} dims")
    local e1 = P.Size()
    assert(#e1 == 0, "Size() empty")
    local e2 = P.Size{}
    assert(#e2 == 0, "Size{} empty")
    assert(tostring(e1) == "paddle.Size([])", "empty repr: " .. tostring(e1))
  end)

  it("copies from another Size (decoupled from the source)", function()
    local t = P.to_tensor{ { 1, 2 }, { 3, 4 } }
    local s1 = t:shape()
    local s2 = P.Size(s1)
    assert_is_size(s2, "Size(shape())")
    assert(s2 == s1, "copy is element-equal")
    assert(#s2 == 2 and s2[1] == 2 and s2[2] == 2, "copied dims")
  end)

  it("rejects the non-Python forms with a clear error", function()
    helper.error_containing(function() return P.Size(2, 3) end,
      "ONE list")
    helper.error_containing(function() return P.Size(5) end,
      "expects a list")
    helper.error_containing(function() return P.Size{ "a" } end,
      "expected a number")
  end)
end)

describe("paddle.Size indexing (1-based, C4)", function()
  it("indexes 1..n and wraps negatives from the tail", function()
    local s = P.Size{ 2, 3, 5 }
    assert(s[1] == 2 and s[2] == 3 and s[3] == 5, "positive 1-based")
    assert(s[-1] == 5, "s[-1] last")
    assert(s[-3] == 2, "s[-3] first")
  end)

  it("s[0] / s[n+1] are nil, never errors (sol2 probes them on shape args)",
  function()
    local s = P.Size{ 2, 3 }
    assert(s[0] == nil, "s[0] -> nil")
    assert(s[3] == nil, "s[n+1] -> nil")
    assert(s[99] == nil, "far out of range -> nil")
    assert(s[1.5] == nil, "fractional -> nil")
    assert(s[-3] == nil, "negative out of range -> nil")
  end)

  it("errors on non-number keys only (Python's AttributeError)", function()
    local s = P.Size{ 2, 3 }
    helper.error_containing(function() return s.foo end, "no field")
  end)

  it("is an honest physical array: # / ipairs / pairs / concat / unpack",
  function()
    local s = P.Size{ 2, 3 }
    assert(#s == 2, "#")
    local via_ipairs = {}
    for _, d in ipairs(s) do via_ipairs[#via_ipairs + 1] = d end
    assert(#via_ipairs == 2 and via_ipairs[1] == 2 and via_ipairs[2] == 3,
           "ipairs walks the dims")
    local via_pairs = {}
    for _, d in pairs(s) do via_pairs[#via_pairs + 1] = d end
    assert(#via_pairs == 2, "pairs sees only the dims")
    assert(table.concat(s, ", ") == "2, 3", "table.concat")
    local a, b = unpack(s)
    assert(a == 2 and b == 3, "unpack")
  end)
end)

describe("paddle.Size repr and equality", function()
  it("tostring is Paddle's repr", function()
    assert(tostring(P.Size{ 2, 3 }) == "paddle.Size([2, 3])",
           "got " .. tostring(P.Size{ 2, 3 }))
  end)

  it("== is element-wise between Sizes", function()
    assert(P.Size{ 2, 3 } == P.Size{ 2, 3 }, "equal dims -> true")
    assert(not (P.Size{ 2, 3 } == P.Size{ 4 }), "different dims -> false")
    assert(not (P.Size{ 2, 3 } == P.Size{ 2, 3, 4 }), "different len -> false")
    assert(P.Size{ 2, 3 } ~= P.Size{ 4 }, "~= mirrors ==")
  end)
end)

describe("tensor:shape() returns a paddle.Size", function()
  local t
  before_each(function()
    t = P.to_tensor{ { 1, 2 }, { 3, 4 } }
  end)

  it("yields a Size with the same sequence surface as before", function()
    local s = t:shape()
    assert_is_size(s, "t:shape()")
    assert(#s == 2 and s[1] == 2 and s[2] == 2, "dims unchanged")
    assert(s[-1] == 2, "negative wrap")
    assert(tostring(s) == "paddle.Size([2, 2])", "repr: " .. tostring(s))
    assert(t:shape() == t:shape(),
           "two shape() calls compare element-wise (old bare tables "
           .. "compared by identity and were never equal)")
  end)

  it("keeps the zero-argument contract: t:shape() == t:shape{}", function()
    assert_is_size(t:shape{}, "t:shape{}")
    assert(t:shape{} == t:shape(), "same result")
    helper.error_containing(function() return t:shape{ 2 } end,
      "too many positional table arguments")
    helper.error_containing(function() return t:shape(1) end,
      "too many arguments")
  end)

  it("keeps the tensor __tostring header unchanged", function()
    local r = tostring(t)
    assert(r:find("Tensor(shape={2, 2}, dtype=", 1, true) ~= nil,
           "repr header intact: " .. r)
  end)

  it("0-d tensors give an empty Size", function()
    local z = t[{ 2, 1 }]            -- coordinate index -> 0-d (tensor_spec)
    assert(#z:shape() == 0, "0-d rank 0")
    assert(tostring(z:shape()) == "paddle.Size([])", "empty repr")
    assert(tostring(z):find("Tensor(shape={}, dtype=", 1, true) ~= nil,
           "0-d tensor repr intact: " .. tostring(z))
  end)
end)

describe("paddle.Size flows into shape-consuming C / argrule paths", function()
  it("passes as an argrule List shape (paddle.zeros{shape})", function()
    local t = P.to_tensor{ { 1, 2 }, { 3, 4 } }
    local z = P.zeros{ t:shape() }
    assert(z:shape() == t:shape(), "zeros{x:shape()} keeps the dims")
  end)

  it("passes through the raw C ABI vector conversion (pd_op_full)",
  function()
    local t = P.to_tensor{ { 1, 2 }, { 3, 4 } }
    local s = t:shape()
    local core = P._core
    local place = require("paddle.device")._default_core_place()
    local one = core.pd_op_full(s, 1.0, core.PD_DTYPE_FLOAT32, place)
    assert(one:shape() == s, "pd_op_full(Size) keeps the dims")
    assert(one:item(1) == 1.0 and one:item(4) == 1.0, "filled value")
  end)

  it("rides the scalar-operand promotion path (x + 5)", function()
    local t = P.to_tensor{ { 1, 2 }, { 3, 4 } }
    local u = t + 5
    assert(u:shape() == t:shape(), "promotion keeps the shape")
    assert(u:item(1) == 6.0 and u:item(4) == 9.0, "values")
  end)
end)
