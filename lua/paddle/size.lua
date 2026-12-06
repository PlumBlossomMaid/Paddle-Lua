-- lua/paddle/size.lua -- paddle.Size: the int sequence a tensor's :shape()
-- returns, aligned with Python paddle.Size (the list subclass that Python's
-- Tensor.shape yields).
--
-- Python Size is a list subclass: repr() == "paddle.Size([2, 3])", len(s),
-- s[i] / s[-1], element-wise ==, iteration, `2 in s`, slices. Lua cannot
-- override print() for a plain table, so a Size here is an HONEST PHYSICAL
-- ARRAY (dims at [1..n]) wearing a metatable:
--   * the physical array part keeps #s, ipairs, pairs, table.concat,
--     table.unpack and the C-side sol table -> std::vector<int64_t>
--     conversion (the shape argument of pd_op_full etc.) working unchanged
--     -- every existing `#x:shape()` / `x:shape()[i]` / shape-as-C-arg site
--     keeps its meaning;
--   * __index serves explicit integer indexing with NEGATIVE wrap
--     (s[-1] == last dim). Indices are 1-BASED (C4: the whole paddle-lua
--     surface is 1-based, so Python's s[0] is our s[1], matching x[1] on
--     a tensor). An out-of-range or fractional index is nil (plain-table
--     semantics -- sol2's conversion probes index 0 and n+1, see the
--     note in __index; Python's IndexError cannot be reproduced). A
--     non-number key (s.foo) raises, matching Python's AttributeError.
--   * __tostring is Paddle's repr with Lua-brace containers:
--     "paddle.Size({2, 3})" (C12, the same [] -> {} swap the Tensor repr
--     got).
--   * __eq is element-wise. NOTE: Lua 5.1 / LuaJIT only consult __eq when
--     BOTH operands are tables carrying the same metamethod, so
--     Size == Size works on every target; Size == plain-tab only fires on
--     5.2+ (either-operand rule). Compare against another Size (or another
--     x:shape()) for portable code.
--
-- slices are not ported (Lua has no slice literal): index the dims you need.
-- paddle.Size{...} constructs one; paddle.Size() is the empty size.

local M = {}

local SIZE_MT = {}

local function index(self, k)
  if type(k) ~= "number" then
    error(("paddle.Size has no field '%s' -- it is an int sequence, "
      .. "index it with a number"):format(tostring(k)), 2)
  end
  -- An out-of-range index MUST be nil, never an error (the one place we
  -- can't copy Python's IndexError): sol2's table -> std::vector<int64_t>
  -- conversion -- EVERY op's shape argument -- decides "plain 1..n array"
  -- by probing index 0 and index n+1 through the metamethod-aware
  -- gettable and requires both to be nil (probed 2026-12-04,
  -- pd_op_zeros: exactly two __index calls, keys 0 and 3 on a len-2
  -- table; raising on either breaks every op call that gets a Size).
  if k % 1 ~= 0 then return nil end
  local n = #self
  local i = k
  if i < 0 then i = n + i + 1 end          -- s[-1] == last dim
  if i < 1 or i > n then return nil end
  return rawget(self, i)
end

SIZE_MT.__index = index

-- x.shape -- the attribute access (Python Tensor.shape is a C getter
-- property, eager_properties.cc:597) hands out a Size that is ALSO
-- callable, so the old method form x:shape() and the new x.shape()
-- (both sugar for calling this Size) keep working next to x.shape itself.
SIZE_MT.__call = function(self) return self end

SIZE_MT.__tostring = function(self)
  -- Lua-brace containers (the same [] -> {} swap the Tensor repr got,
  -- C12 repr alignment): "paddle.Size({2, 3})".
  return "paddle.Size({" .. table.concat(self, ", ") .. "})"
end

SIZE_MT.__eq = function(a, b)
  local na, nb = #a, #b
  if na ~= nb then return false end
  for i = 1, na do
    if rawget(a, i) ~= rawget(b, i) then return false end
  end
  return true
end

M.metatable = SIZE_MT

-- wrap a FRESH dims table (the C binding hands one out per :shape() call,
-- tensor_binding.cc:192-195) -- no copy, just the metatable.
function M.wrap(t)
  return setmetatable(t, SIZE_MT)
end

-- paddle.Size{2, 3} / paddle.Size{} / paddle.Size(x:shape()) /
-- paddle.Size() -- ONE list argument (Python Size(__list)); paddle.Size(2, 3)
-- has no Python counterpart and is rejected rather than silently guessed.
function M.new(...)
  local n = select("#", ...)
  local dims = {}
  if n == 0 then
    return setmetatable(dims, SIZE_MT)
  end
  if n > 1 then
    error("paddle.Size takes ONE list of ints, e.g. paddle.Size{2, 3} "
      .. "(there is no multi-argument form)", 2)
  end
  local v = select(1, ...)
  if type(v) ~= "table" then
    error("paddle.Size expects a list of ints, got " .. type(v), 2)
  end
  for i = 1, #v do
    local d = v[i]
    if type(d) ~= "number" then
      error(("paddle.Size element %d is %s, expected a number")
        :format(i, type(d)), 2)
    end
    dims[i] = d
  end
  return setmetatable(dims, SIZE_MT)
end

function M.is_size(v)
  return type(v) == "table" and getmetatable(v) == SIZE_MT
end

return M
