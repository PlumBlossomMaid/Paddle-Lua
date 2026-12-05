-- tests/parity/run_lua.lua -- operator parity, Lua side (2.3 acceptance).
--
-- Runs the GENERATED wrappers (lua/paddle/_ops/*.lua, emit_lua products)
-- over fixed float32 inputs and writes canonical lines for compare.lua:
--
--     <case>|<dims,comma,separated>|<values,comma,separated>
--
-- Values are printed with %.17g: a double holds an f32 exactly, so two
-- bit-identical f32 results MUST produce identical text. A 0-d result has
-- an empty dims field. Inputs are decimal literals that are exactly
-- representable in f32 (1.5, -2.0, 0.25, ...), so both sides start from
-- bit-identical data -- paddle.to_tensor infers float32 for decimals,
-- exactly like Python's paddle.to_tensor (creation.py:1729-1760).
--
-- Cases marked "default" omit optional attributes; their yaml defaults
-- live in ops.yaml (max/mean/sum axis={} keepdim=false, concat axis=0,
-- argmax keepdims/flatten/dtype) or the op has no attributes at all.
-- softmax/transpose have NO op-level axis/perm default (dygraph_ops.yaml
-- :359 / ops.yaml:5679) -- Python fills those in its API layer -- so the
-- harness passes them explicitly.
--
-- Usage: luajit tests/parity/run_lua.lua <out.txt>

package.cpath = "./build-test/?.dll;" .. package.cpath
local core = require "paddle_core"
core.init()
local paddle = require "paddle"

local function f32(tbl)
  return paddle.to_tensor(tbl)
end

local function flatten(t, out)
  if type(t) ~= "table" then    -- a 0-d result unwraps to a scalar
    out[#out + 1] = t
    return
  end
  for i = 1, #t do
    local v = t[i]
    if type(v) == "table" then
      flatten(v, out)
    else
      out[#out + 1] = v
    end
  end
end

local function emit(f, name, t)
  local vals = {}
  flatten(t:tolist(), vals)
  local dims = {}
  for i = 1, t:ndim() do
    dims[i] = tostring(t:shape()[i])
  end
  local parts = {}
  for i = 1, #vals do
    parts[i] = string.format("%.17g", vals[i])
  end
  f:write(name, "|", table.concat(dims, ","), "|",
          table.concat(parts, ","), "\n")
end

-- the generated wrapper layer (one module per op)
local mods = {}
local function op(name)
  local m = mods[name]
  if m == nil then
    m = require("paddle._ops." .. name)
    mods[name] = m
  end
  return m[name]
end

local X = f32({ { 1.5, -2.0, 0.25 }, { 4.0, 5.5, -6.0 } })   -- 2x3
local Y = f32({ { 0.5, 2.0, -1.5 }, { -0.25, 3.0, 1.0 } })   -- 2x3
local F64 = core.PD_DTYPE_FLOAT64

local cases = {
  { "abs", function() return op("abs")(X) end },
  { "sqrt", function() return op("sqrt")(op("abs")(X)) end },
  { "log", function() return op("log")(op("abs")(X)) end },
  { "exp", function() return op("exp")(Y) end },
  { "sin", function() return op("sin")(X) end },
  { "add", function() return op("add")(X, Y) end },
  { "subtract", function() return op("subtract")(X, Y) end },
  { "multiply", function() return op("multiply")(X, Y) end },
  { "divide", function() return op("divide")(X, Y) end },
  { "maximum", function() return op("maximum")(X, Y) end },
  -- sum with only `axis` given: dtype/keepdim defaults (default)
  { "sum_axis", function() return op("sum")(X, { 2 }) end },
  -- full reductions: axis={} keepdim=false defaults (default)
  { "mean_default", function() return op("mean")(X) end },
  { "max_default", function() return op("max")(X) end },
  { "min_axis", function() return op("min")(X, { 1 }) end },
  { "reshape", function() return op("reshape")(X, { 3, 2 }) end },
  { "transpose", function() return op("transpose")(X, { 2, 1 }) end },
  -- concat with axis omitted: yaml axis=0 -> Lua default 1 (default)
  { "concat_default", function() return op("concat")({ X, Y }) end },
  { "concat_axis2", function() return op("concat")({ X, Y }, 2) end },
  { "stack", function() return op("stack")({ X, Y }, 1) end },
  { "unsqueeze", function() return op("unsqueeze")(X, { 2 }) end },
  { "squeeze", function()
      return op("squeeze")(op("unsqueeze")(X, { 1 }), { 1 })
    end },
  -- no attributes at all (default)
  { "relu", function() return op("relu")(X) end },
  { "sigmoid", function() return op("sigmoid")(X) end },
  { "softmax_axis", function() return op("softmax")(X, 1) end },
  -- argmax with keepdims/flatten/dtype defaulted (default); the C ABI
  -- returns 1-based indices (emit_capi returns_index), compare.lua shifts
  { "argmax_axis", function() return op("argmax")(X, 1) end },
  { "cast_f64", function() return op("cast")(X, F64) end },
}

local out_path = arg[1] or "tests/parity/_out/lua.txt"
local f = assert(io.open(out_path, "w"))
for _, c in ipairs(cases) do
  emit(f, c[1], c[2]())
end
f:close()
print("run_lua: " .. #cases .. " cases -> " .. out_path)
