-- lua/paddle/top_ops.lua -- paddle top op layer (api/top.md contract, first batch)
-- Stage: M3 / 4.4 prerequisite. metrics-lua only calls paddle-lua's public API
-- (overview.md sec.1: "metrics-lua may only call paddle-lua's public API"), yet top.md
-- sec.2 contract paddle.zeros/cast/sum/... were never wired in init.lua -- measured
-- top-level all nil, only paddle_core.pd_op_* internal C ABI available. This file wraps
-- the generated output (_ops/<op>.lua, 529 thin wrappers) into the public contract, covering the two things the output misses:
--   * dtype: string/constant -> enum (paddle.dtype.to_pd_dtype). pd_op_* only takes
--     enums; measured paddle_core.pd_op_cast(t, "int32") crashes, PD_DTYPE_INT32 works;
--     top.md sec.2 dtype param contract is a string (paddle.float32).
--   * IntArray axis: scalar -> {v}. pd_op_sum's sol binding takes
--     std::vector<int64_t>; measured passing a number crashes (gen_ops_s.cc:509).
-- the output is responsible for the 1-based->0-based axis conversion and defaults (emit_lua does it); this layer only does
-- the contract. Calling convention: one param table paddle.f{x, opt=...} (api/README.md sec.2.1.5),
-- positional form also supported (argrule).

local argrule = require "argrule"
local rule = require "argrule.rule"
local dtype = require "paddle.dtype"
local device_mod = require "paddle.device"

-- Shared LuaTensor usertype metatable (tensor.lua augments the same one).
local probe = require("paddle_core").tensor{1}
local TENSOR_MT = getmetatable(probe)
probe = nil
local function is_tensor(v)
  return type(v) == "userdata" and getmetatable(v) == TENSOR_MT
end
local Tensor = argrule.alias { function(v) return is_tensor(v) end }

local M = {}

-- dtype name/constant -> pd_dtype enum (nil stays nil: the generated
-- wrapper then applies its own default).
local function pd_dtype(v)
  if v == nil then return nil end
  return dtype.to_pd_dtype(v)
end

-- Creation default dtype is paddle.get_default_dtype(), not a hardcoded
-- float32 (creation.py:404/619/2021/3154; random.py:678/1582): the
-- generated wrappers either hardcode FLOAT32 (zeros/ones/eye/empty) or
-- pass nil straight to the C ABI (linspace/gaussian/uniform), so the
-- contract layer resolves the real default here.
local function default_dtype_name(v)
  return v or dtype.get_default_dtype()
end
local function default_dtype(v)
  return pd_dtype(default_dtype_name(v))
end

-- IntArray axis: scalar -> {v}; a table passes through. nil stays nil.
local function intarray(v)
  if v == nil or type(v) == "table" then return v end
  return { v }
end

-- Generated wrapper lookup: require "paddle._ops.<op>" -> M.<op>.
local function gen(opname)
  local mod = require("paddle._ops." .. opname)
  return mod[opname]
end

-- ---------------------------------------------------------------------
-- creation (top.md sec.2.1): zeros / ones / full
-- ---------------------------------------------------------------------
-- Creation APIs carry no user place argument in Paddle's signature
-- (creation.py:1807/2118/2160); the output lands on the CURRENT default
-- device, i.e. whatever device.set_device() last wrote
-- (device/__init__.py:605-664). Pass that place to the generated
-- wrappers, whose trailing place defaults to CPU.

-- zeros{shape, dtype} -- creation.py:1807, size_args not ported (D35);
-- default float32 (generated default).
M.zeros = rule {
  { name = "shape", type = argrule.List { argrule.number },
    doc = "output shape (1-based, e.g. {2,3})" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name), default float32" },
}(function(shape, d)
  return gen("zeros")(shape, default_dtype(d), device_mod._default_core_place())
end)

-- ones{shape, dtype} -- creation.py:2118
M.ones = rule {
  { name = "shape", type = argrule.List { argrule.number },
    doc = "output shape" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name), default float32" },
}(function(shape, d)
  return gen("ones")(shape, default_dtype(d), device_mod._default_core_place())
end)

-- full{shape, fill_value, dtype} -- creation.py:2160; top.md sec.2.1.5 criterion
-- full{{2,3}, 1.0} is a legal in-table positional form.
M.full = rule {
  { name = "shape", type = argrule.List { argrule.number },
    doc = "output shape" },
  { name = "fill_value", type = argrule.number,
    doc = "constant fill value" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name), default float32" },
}(function(shape, fill, d)
  return gen("full")(shape, fill, default_dtype(d),
                     device_mod._default_core_place())
end)

-- ---------------------------------------------------------------------
-- creation second batch (top.md sec.2.1): arange / range / linspace / logspace / eye /
-- empty / random family / *_like. Two different place rules:
--   * shape family: the upstream signature has no user place (creation.py:2206 etc.; the device=
--     keyword is the torch-compat shell we do not port for the whole layer, D35), output lands on the
--     CURRENT DEFAULT DEVICE -- same source as zeros/ones/full.
--   * *_like family: output follows the SOURCE TENSOR's place (creation.py:1441
--     if device is None: device = x.place), not the default device.
-- the output only filled part of the upstream defaults (empty/eye fill dtype, tril_indices did not),
-- upstream defaults are filled uniformly at this wrapper layer.
-- ---------------------------------------------------------------------

-- the source tensor's own place (core handle), used by the *_like family.
local function tensor_place(x)
  local kind, idx = x:place_kind_index()
  return device_mod._to_core_place(device_mod.from_kind(kind, idx))
end

-- arange/range dtype inference: if both bounds are whole NUMBERS -> int64, else the default dtype
-- (creation.py:2273-2285). Lua has one number type and cannot tell Python's
-- 2 from 2.0, so judge by whether the value is whole: arange{3, 9, 2} gives int64, while
-- Python's arange(3, 9, 2.0) (float literal) gives float32 -- a language difference;
-- pass dtype explicitly when a float result is needed.
local function arange_dtype(d, bounds)
  if d ~= nil then return pd_dtype(d) end
  for i = 1, #bounds do
    local n = tonumber(bounds[i])
    if n == nil or n % 1 ~= 0 then
      return pd_dtype(dtype.get_default_dtype())
    end
  end
  return pd_dtype("int64")
end

-- scalar -> a 1-element CPU tensor (upstream does the same creation.py:2340
-- fill_constant([1], ..., force_cpu=True)).
local function cpu_core_place()
  return device_mod._to_core_place(device_mod.CPUPlace())
end

local function scalar_tensor(v, dtname, place)
  return gen("full")({ 1 }, v, pd_dtype(dtname), place)
end

-- arange/range bound scalars take width by value (whole -> int64, with decimals -> float64):
-- arange_kernel.cc's Scalar branch is lenient for both int/float.
local function arange_scalar(v, place)
  return scalar_tensor(v, (v % 1 == 0) and "int64" or "float64", place)
end

-- arange{start, end, step, dtype} -- creation.py:2206; omitted end =>
-- end=start, start=0 (creation.py:2270-2272), half-open [start, end).
M.arange = rule {
  { name = "start", type = argrule.number,
    doc = "start (used as end when end is omitted)" },
  { name = "end", type = argrule.number, opt = true, default = nil,
    doc = "end (exclusive); omit for [0, start)" },
  { name = "step", type = argrule.number, opt = true, default = 1,
    doc = "step" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name); int64 for all-integer bounds" },
}(function(start, stop, step, d)
  local s, e = start, stop
  if e == nil then s, e = 0, start end
  local cp = cpu_core_place()
  return gen("arange")(arange_scalar(s, cp), arange_scalar(e, cp),
                       arange_scalar(step, cp),
                       arange_dtype(d, { s, e, step }),
                       device_mod._default_core_place())
end)

-- range{start, end, step, dtype} -- creation.py:2421; closed interval [start, end]
-- (one endpoint off from arange; generated name range_v2).
M.range = rule {
  { name = "start", type = argrule.number, doc = "start" },
  { name = "end", type = argrule.number, opt = true, default = nil,
    doc = "end (inclusive); omit for [0, start]" },
  { name = "step", type = argrule.number, opt = true, default = 1,
    doc = "step" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name); int64 for all-integer bounds" },
}(function(start, stop, step, d)
  local s, e = start, stop
  if e == nil then s, e = 0, start end
  local cp = cpu_core_place()
  return gen("range_v2")(arange_scalar(s, cp), arange_scalar(e, cp),
                         arange_scalar(step, cp),
                         arange_dtype(d, { s, e, step }),
                         device_mod._default_core_place())
end)

-- linspace{start, stop, num, dtype} -- creation.py:337
M.linspace = rule {
  { name = "start", type = argrule.number, doc = "start of range" },
  { name = "stop", type = argrule.number, doc = "end of range" },
  { name = "num", type = argrule.number, doc = "number of values" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name)" },
}(function(a, b, num, d)
  local cp = cpu_core_place()
  local dtname = default_dtype_name(d)
  -- creation.py:420-426: start/stop ride the OUTPUT dtype, num is int32
  -- (linspace_kernel.cc reads number.data<int32_t>()).
  return gen("linspace")(scalar_tensor(a, dtname, cp),
                         scalar_tensor(b, dtname, cp),
                         scalar_tensor(num, "int32", cp),
                         pd_dtype(dtname),
                         device_mod._default_core_place())
end)

-- logspace{start, stop, num, base, dtype} -- creation.py:560; base defaults 10.
M.logspace = rule {
  { name = "start", type = argrule.number, doc = "start exponent" },
  { name = "stop", type = argrule.number, doc = "end exponent" },
  { name = "num", type = argrule.number, doc = "number of values" },
  { name = "base", type = argrule.number, opt = true, default = 10.0,
    doc = "log base" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name)" },
}(function(a, b, num, base, d)
  local cp = cpu_core_place()
  local dtname = default_dtype_name(d)
  -- creation.py:631-640: start/stop/base ride the OUTPUT dtype, num int32.
  return gen("logspace")(scalar_tensor(a, dtname, cp),
                         scalar_tensor(b, dtname, cp),
                         scalar_tensor(num, "int32", cp),
                         scalar_tensor(base, dtname, cp),
                         pd_dtype(dtname),
                         device_mod._default_core_place())
end)

-- eye{num_rows, num_columns, dtype} -- creation.py:1957; omitted num_columns
-- => num_rows (the output does not fill it; passing nil would hit the C ABI int param).
M.eye = rule {
  { name = "num_rows", type = argrule.number, doc = "rows" },
  { name = "num_columns", type = argrule.number, opt = true, default = nil,
    doc = "columns; default = num_rows" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name), default float32" },
}(function(rows, cols, d)
  if cols == nil then cols = rows end
  return gen("eye")(rows, cols, default_dtype(d),
                    device_mod._default_core_place())
end)

-- empty{shape, dtype} -- creation.py:3058
M.empty = rule {
  { name = "shape", type = argrule.List { argrule.number },
    doc = "output shape" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name), default float32" },
}(function(shape, d)
  return gen("empty")(shape, default_dtype(d),
                      device_mod._default_core_place())
end)

-- tril_indices{rows, cols, offset, dtype} -- creation.py:3792; omitted cols =>
-- rows, offset defaults 0, dtype defaults int64 (the output filled none).
M.tril_indices = rule {
  { name = "rows", type = argrule.number, doc = "matrix rows" },
  { name = "cols", type = argrule.number, opt = true, default = nil,
    doc = "matrix cols; default = rows" },
  { name = "offset", type = argrule.number, opt = true, default = 0,
    doc = "diagonal offset" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "index dtype (object or name), default int64" },
}(function(rows, cols, offset, d)
  if cols == nil then cols = rows end
  return gen("tril_indices")(rows, cols, offset,
                             pd_dtype(d or "int64"),
                             device_mod._default_core_place())
end)

-- triu_indices{row, col, offset, dtype} -- creation.py:3889 (same as tril_indices)
M.triu_indices = rule {
  { name = "row", type = argrule.number, doc = "matrix rows" },
  { name = "col", type = argrule.number, opt = true, default = nil,
    doc = "matrix cols; default = row" },
  { name = "offset", type = argrule.number, opt = true, default = 0,
    doc = "diagonal offset" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "index dtype (object or name), default int64" },
}(function(row, col, offset, d)
  if col == nil then col = row end
  return gen("triu_indices")(row, col, offset,
                             pd_dtype(d or "int64"),
                             device_mod._default_core_place())
end)

-- gaussian{shape, mean, std, seed, dtype} -- random.py:628; defaults
-- mean=0.0 / std=1.0 / seed=0 (the output does not fill; nil seed would hit the int param).
M.gaussian = rule {
  { name = "shape", type = argrule.List { argrule.number },
    doc = "output shape" },
  { name = "mean", type = argrule.number, opt = true, default = 0.0,
    doc = "mean" },
  { name = "std", type = argrule.number, opt = true, default = 1.0,
    doc = "standard deviation" },
  { name = "seed", type = argrule.number, opt = true, default = 0,
    doc = "random seed" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name)" },
}(function(shape, mean, std, seed, d)
  return gen("gaussian")(shape, mean, std, seed, default_dtype(d),
                         device_mod._default_core_place())
end)

-- randn{shape, dtype} -- random.py:938 = gaussian(shape, 0, 1)
M.randn = rule {
  { name = "shape", type = argrule.List { argrule.number },
    doc = "output shape" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name)" },
}(function(shape, d)
  return gen("gaussian")(shape, 0.0, 1.0, 0, default_dtype(d),
                         device_mod._default_core_place())
end)

-- uniform{shape, dtype, min, max, seed} -- random.py:1486; defaults
-- min=0 / max=1.0 / seed=0 (note the output positional order is dtype first).
M.uniform = rule {
  { name = "shape", type = argrule.List { argrule.number },
    doc = "output shape" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name)" },
  { name = "min", type = argrule.number, opt = true, default = 0.0,
    doc = "lower bound (inclusive)" },
  { name = "max", type = argrule.number, opt = true, default = 1.0,
    doc = "upper bound (exclusive)" },
  { name = "seed", type = argrule.number, opt = true, default = 0,
    doc = "random seed" },
}(function(shape, d, lo, hi, seed)
  return gen("uniform")(shape, default_dtype(d), lo, hi, seed,
                        device_mod._default_core_place())
end)

-- rand{shape, dtype} -- random.py:2320 = uniform(shape, dtype, 0, 1)
M.rand = rule {
  { name = "shape", type = argrule.List { argrule.number },
    doc = "output shape" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name)" },
}(function(shape, d)
  return gen("uniform")(shape, default_dtype(d), 0.0, 1.0, 0,
                        device_mod._default_core_place())
end)

-- randint{low, high, shape, dtype} -- random.py:1748; defaults low=0,
-- shape={1}, dtype defaults int64 (the output already fills dtype).
M.randint = rule {
  { name = "low", type = argrule.number, opt = true, default = 0,
    doc = "lower bound (inclusive)" },
  { name = "high", type = argrule.number, doc = "upper bound (exclusive)" },
  { name = "shape", type = argrule.List { argrule.number }, opt = true,
    default = nil, doc = "output shape, default {1}" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name), default int64" },
}(function(lo, hi, shape, d)
  if shape == nil then shape = { 1 } end
  return gen("randint")(lo, hi, shape, pd_dtype(d),
                        device_mod._default_core_place())
end)

-- randperm{n, dtype} -- random.py:2231; dtype defaults int64 (the output does not fill it).
M.randperm = rule {
  { name = "n", type = argrule.number, doc = "upper bound (0..n-1)" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name), default int64" },
}(function(n, d)
  return gen("randperm")(n, pd_dtype(d or "int64"),
                         device_mod._default_core_place())
end)

-- full_like{x, value, dtype} -- creation.py:1380/1453; omitted dtype => follow x,
-- place follows x.place (creation.py:1441).
M.full_like = rule {
  { name = "x", type = Tensor, doc = "source tensor" },
  { name = "value", type = argrule.number, doc = "fill value" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name); omit to keep x's dtype" },
}(function(x, value, d)
  return gen("full_like")(x, value, pd_dtype(d), tensor_place(x))
end)

-- zeros_like / ones_like / empty_like{x, dtype} -- place follows x.place
local function like(name)
  return rule {
    { name = "x", type = Tensor, doc = "source tensor" },
    { name = "dtype", type = dtype.check, opt = true, default = nil,
      doc = "dtype (object or name); omit to keep x's dtype" },
  }(function(x, d)
    return gen(name)(x, pd_dtype(d), tensor_place(x))
  end)
end

M.zeros_like = like("zeros_like")
M.ones_like = like("ones_like")
M.empty_like = like("empty_like")

-- ---------------------------------------------------------------------
-- logic and comparison (top.md sec.2.5): cast / equal / greater_than (first batch)
-- ---------------------------------------------------------------------

-- cast{x, dtype} -- manipulation.py:251-259; dtype is a required string/constant.
M.cast = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "dtype", type = dtype.check, doc = "target dtype (object or name)" },
}(function(x, d)
  pd_dtype(d)  -- error up front: an unknown dtype fails before the op is called
  return gen("cast")(x, pd_dtype(d))
end)

-- equal{x, y} -- logic.py:221-227; output bool and stop_gradient (top.md sec.2.5)
local equal_rule = {
  { name = "x", type = Tensor, doc = "first tensor" },
  { name = "y", type = Tensor, doc = "second tensor" },
}
M.equal = rule(equal_rule)(function(x, y) return gen("equal")(x, y) end)
M.greater_than = rule(equal_rule)(function(x, y)
  return gen("greater_than")(x, y)
end)

-- ---------------------------------------------------------------------
-- reduction and stats (top.md sec.2.3): sum / mean (axis scalar or table, 1-based, output converts)
-- ---------------------------------------------------------------------

-- sum{x, axis, dtype, keepdim} -- stat.py; axis fully omitted or a 1-based
-- scalar/table axis; dtype string.
M.sum = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "axis", type = argrule.any, opt = true, default = nil,
    doc = "1-based axis or axis list; omit for full reduce" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "dtype (object or name) (optional downcast)" },
  { name = "keepdim", type = argrule.boolean, opt = true, default = false,
    doc = "keep reduced dims as size-1" },
}(function(x, axis, d, keepdim)
  return gen("sum")(x, intarray(axis), pd_dtype(d), keepdim)
end)

-- mean{x, axis, keepdim} -- stat.py:65-112 (no dtype param)
M.mean = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "axis", type = argrule.any, opt = true, default = nil,
    doc = "1-based axis or axis list; omit for full reduce" },
  { name = "keepdim", type = argrule.boolean, opt = true, default = false,
    doc = "keep reduced dims as size-1" },
}(function(x, axis, keepdim)
  return gen("mean")(x, intarray(axis), keepdim)
end)

-- ---------------------------------------------------------------------
-- basic ops (top.md sec.2.2, unary/binary, pure re-export)
-- ---------------------------------------------------------------------

local function una(opname, a, b)
  M[opname] = rule {
    { name = "x", type = Tensor, doc = "input tensor" },
  }(function(x)
    return gen(opname)(x)
  end)
end
local function bin(opname)
  M[opname] = rule(equal_rule)(function(x, y)
    return gen(opname)(x, y)
  end)
end

una("abs")
una("sqrt")
una("square")
una("log")
una("log10")
bin("divide")
bin("maximum")
bin("minimum")
bin("multiply")

-- add{x, y, alpha} -- math.py:723 (elementwise_add). When alpha != 1 scale y first
-- (math.py:818-826, scale op bias=0); a gap the metrics ecosystem line hit --
-- subtract/divide/multiply in the same group were wired, only add was missing (top.md sec.2.2:62).
M.add = rule {
  { name = "x", type = Tensor, doc = "first tensor" },
  { name = "y", type = Tensor, doc = "second tensor (broadcast to x)" },
  { name = "alpha", type = argrule.number, opt = true, default = 1,
    doc = "scale applied to y when not 1 (math.py:822)" },
}(function(x, y, alpha)
  local scaled = y
  if alpha ~= 1 then
    scaled = gen("scale")(y, alpha, 0.0, true)
  end
  return gen("add")(x, scaled)
end)

-- subtract{x, y, alpha} -- math.py:921 (x - y, alpha scales y, math.py:988)
-- same contract line as add (top.md sec.2.2:63), alpha filled the same way.
M.subtract = rule {
  { name = "x", type = Tensor, doc = "first tensor" },
  { name = "y", type = Tensor, doc = "second tensor (broadcast to x)" },
  { name = "alpha", type = argrule.number, opt = true, default = 1,
    doc = "scale applied to y when not 1 (math.py:988)" },
}(function(x, y, alpha)
  local scaled = y
  if alpha ~= 1 then
    scaled = gen("scale")(y, alpha, 0.0, true)
  end
  return gen("subtract")(x, scaled)
end)

-- matmul{x, y, transpose_x, transpose_y} -- paddle.matmul IS _C_ops.matmul
-- in this tree (tensor/linalg.py:34 imports it straight from _C_ops; the
-- signature is _paddle_docs.py:1097-1102). The generated wrapper already
-- does the transpose flags; this layer adds the argrule contract (Tensor
-- checks + unknown-key rejection + usage) the dispatch-only output lacks.
-- `name` is dropped (D35: no static-graph name in the eager surface).
M.matmul = rule {
  { name = "x", type = Tensor, doc = "first tensor (>= 1-D)" },
  { name = "y", type = Tensor, doc = "second tensor (>= 1-D)" },
  { name = "transpose_x", type = argrule.boolean, opt = true, default = false,
    doc = "transpose the last two dims of x (default false)" },
  { name = "transpose_y", type = argrule.boolean, opt = true, default = false,
    doc = "transpose the last two dims of y (default false)" },
}(function(x, y, transpose_x, transpose_y)
  return gen("matmul")(x, y, transpose_x, transpose_y)
end)

-- ---------------------------------------------------------------------
-- more (4.4 metrics second batch): index/sort top.md sec.2.4 -- argmax / argsort /
-- topk. the 1-based axis is converted by the output; the +/-1 semantics of the returned index tensor live in the C ABI layer
-- (index_semantics annotates returns_index for argmax/argsort/topk).
-- ---------------------------------------------------------------------

-- argmax{x, axis, keepdims, flatten, dtype} -- axis scalar int (1-based)
M.argmax = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "axis", type = argrule.any, opt = true, default = nil,
    doc = "1-based axis (omit for flatten->single index)" },
  { name = "keepdims", type = argrule.boolean, opt = true, default = false,
    doc = "keep reduced dims as size-1" },
  { name = "flatten", type = argrule.boolean, opt = true, default = false,
    doc = "flatten then argmax (single index)" },
  { name = "dtype", type = dtype.check, opt = true, default = nil,
    doc = "index dtype (object or name, default int64)" },
}(function(x, axis, keepdims, flatten, d)
  return gen("argmax")(x, axis, keepdims, flatten, pd_dtype(d))
end)

-- argsort{x, axis, descending, stable} -- the sorted index along the axis (1-based values)
M.argsort = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "axis", type = argrule.any, opt = true, default = nil,
    doc = "1-based axis (omit = last dim)" },
  { name = "descending", type = argrule.boolean, opt = true, default = false,
    doc = "sort descending" },
  { name = "stable", type = argrule.boolean, opt = true, default = false,
    doc = "stable sort" },
}(function(x, axis, descending, stable)
  return gen("argsort")(x, axis, descending, stable)
end)

-- topk{x, k, axis, largest, sorted} -> values, indices(1-based)
M.topk = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "k", type = argrule.number, opt = true, default = 1,
    doc = "top-k count" },
  { name = "axis", type = argrule.any, opt = true, default = nil,
    doc = "1-based axis (omit = last dim)" },
  { name = "largest", type = argrule.boolean, opt = true, default = true,
    doc = "largest (true) or smallest (false)" },
  { name = "sorted", type = argrule.boolean, opt = true, default = true,
    doc = "return sorted" },
}(function(x, k, axis, largest, sorted)
  return gen("topk")(x, k, axis, largest, sorted)
end)

-- stack{x = {t1, t2, ...}, axis} -- stack a tensor list along a 1-based axis (confusion
-- matrix / one-hot construction); x is a 1-based array of tensors)
M.stack = rule {
  { name = "x", type = argrule.List { Tensor },
    doc = "1-based list of tensors to stack" },
  { name = "axis", type = argrule.number, opt = true, default = 1,
    doc = "1-based stack axis" },
}(function(x, axis)
  return gen("stack")(x, axis)
end)

-- concat{x, axis} -- concatenate a tensor list along a 1-based axis (CatMetric uses it). x is
-- a 1-based array of tensors, axis scalar 1-based (the output converts -1, defaults to the first dim).
M.concat = rule {
  { name = "x", type = argrule.List { Tensor },
    doc = "1-based list of tensors to concatenate" },
  { name = "axis", type = argrule.number, opt = true, default = nil,
    doc = "1-based concat axis (omit = first dim)" },
}(function(x, axis)
  return gen("concat")(x, axis)
end)

-- ---------------------------------------------------------------------
-- third batch (4.4 metrics retrieval): unsqueeze + comparison-op duality.
-- AUC uses the outer product of rank: unsqueeze(score, axis=2)->[n,1], broadcast less_than ->[n,n].
-- ---------------------------------------------------------------------

-- unsqueeze{x, axis} -- axis scalar or an axis table (1-based); the output only converts 1-based and
-- does not wrap a scalar into an IntArray table, so here we add intarray (same wrapper as sum/mean axis)
M.unsqueeze = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "axis", type = argrule.any, opt = true, default = nil,
    doc = "1-based axis (scalar or list) to insert as size-1" },
}(function(x, axis)
  local ax = axis
  if type(ax) == "number" then ax = { ax } end
  return gen("unsqueeze")(x, ax)
end)

M.less_than = rule(equal_rule)(function(x, y)
  return gen("less_than")(x, y)
end)
M.greater_equal = rule(equal_rule)(function(x, y)
  return gen("greater_equal")(x, y)
end)
M.less_equal = rule(equal_rule)(function(x, y)
  return gen("less_equal")(x, y)
end)
M.not_equal = rule(equal_rule)(function(x, y)
  return gen("not_equal")(x, y)
end)

-- ---------------------------------------------------------------------
-- to_tensor (creation.py:1675). Build a tensor from a Lua nested table/number/Tensor --
-- SSIM needs it to turn the 11x11 Gaussian kernel (computed floats) into a weight tensor; previously
-- the public API had no "numeric table -> tensor" entry (the init.lua:80
-- "paddle.to_tensor lands later" is filled in here).
--
-- alignment points with Python:
--   * dtype default: the DEFAULT dtype (float32), not an integer guess.
--     Python infers from the literal's TYPE (creation.py:1729-1760:
--     to_tensor(1) -> int64 because 1 is an int, to_tensor(1.0) -> float32
--     because 1.0 is a float). Lua has no int/float split -- 1 == 1.0 and
--     both are the same number value (5.1/LuaJIT: every number is a double;
--     5.3+ integer subtype is invisible to a 5.1-subset codebase and would
--     split the result across versions). So the Python signal simply does
--     not exist here: we land on get_default_dtype() and let a caller that
--     really wants int64 say dtype = paddle.int64 (2026-12-09, user decision).
--   * stop_gradient defaults TRUE (different from zeros/ones -- this is upstream
--     to_tensor's default, creation.py:1690);
--   * passing a Tensor returns it as-is (cast if needed), does not copy data.
-- unsupported: dtype only float32/int32/int64 (float64/bf16 added when needed);
-- place only accepts nil (default device) or a core place handle.
-- ---------------------------------------------------------------------

local paddle_core = require "paddle_core"

local function is_number(t)
  return type(t) == "number"
end

-- IEEE754 float32 little-endian packing (Lua 5.1 has no string.pack)
local function pack_f32(v)
  if v ~= v then return string.char(0, 0, 0xC0, 0x7F) end          -- NaN
  if v == math.huge then return string.char(0, 0, 0x80, 0x7F) end
  if v == -math.huge then return string.char(0, 0, 0x80, 0xFF) end
  local sign = 0
  if v < 0 then sign = 1; v = -v end
  if v == 0 then return string.char(0, 0, 0, sign * 128) end
  local m, e = math.frexp(v)                -- v = m * 2^e, m in [0.5,1)
  local exp = e - 1 + 127
  local mant = math.floor((m * 2 - 1) * 8388608 + 0.5)
  if mant >= 8388608 then mant = 0; exp = exp + 1 end  -- rounding carry
  if exp <= 0 then                                       -- denormal
    mant = math.floor(v / 2 ^ (-126) * 8388608 + 0.5)
    exp = 0
  elseif exp >= 255 then
    mant = 0; exp = 255
  end
  local lo = mant % 256
  local mid = math.floor(mant / 256) % 256
  -- byte3 = mant bits 16..22 | exp bit0 << 7;byte4 = sign | exp bits 1..7
  local hi = math.floor(mant / 65536) % 128 + (exp % 2) * 128
  local top = math.floor(exp / 2) + sign * 128
  return string.char(lo, mid, hi, top)
end

local function pack_uint(v, nbytes)
  local out = {}
  v = math.floor(v)
  if v < 0 then v = v + 2 ^ (8 * nbytes) end  -- two's complement
  for _ = 1, nbytes do
    out[#out + 1] = v % 256
    v = math.floor(v / 256)
  end
  return string.char(unpack(out))
end

-- nested table -> (flat numbers, dims); also validate "rectangular" (each level equal length)
local function flatten(data)
  local flat, dims, depth = {}, {}, 0
  local function rec(node, d)
    if type(node) ~= "table" then
      if not is_number(node) then
        error("paddle.to_tensor: nested value must be a number, got "
          .. type(node), 3)
      end
      flat[#flat + 1] = node
      if d - 1 > depth then depth = d - 1 end
      return
    end
    if d > depth then depth = d end
    dims[d] = dims[d] or #node
    if dims[d] ~= #node then
      error(("paddle.to_tensor: ragged nested table at dim %d "
        .. "(%d vs %d)"):format(d, dims[d], #node), 3)
    end
    for _, v in ipairs(node) do rec(v, d + 1) end
  end
  rec(data, 1)
  return flat, dims
end

local function to_tensor_impl(data, dt, place, stop_gradient)
  if is_tensor(data) then
    local out = data
    -- x.dtype is the canonical NAME string now (dtype.lua value); compare
    -- through the enum so aliases still match.
    if dt ~= nil and dtype.to_pd_dtype(out.dtype) ~= dtype.to_pd_dtype(dt) then
      out = gen("cast")(data, dtype.to_pd_dtype(dt))
    end
    out:set_stop_gradient(stop_gradient)
    return out
  end
  if is_number(data) then data = { data } end
  if type(data) ~= "table" then
    error("paddle.to_tensor: data must be a number, a nested table or a "
      .. "Tensor, got " .. type(data), 2)
  end
  local flat, dims = flatten(data)
  if dt == nil then
    dt = dtype.get_default_dtype()
  end
  local pd = dtype.to_pd_dtype(dt)
  local parts = {}
  if pd == paddle_core.PD_DTYPE_FLOAT32 then
    for _, v in ipairs(flat) do parts[#parts + 1] = pack_f32(v) end
  elseif pd == paddle_core.PD_DTYPE_INT32 then
    for _, v in ipairs(flat) do parts[#parts + 1] = pack_uint(v, 4) end
  elseif pd == paddle_core.PD_DTYPE_INT64 then
    for _, v in ipairs(flat) do parts[#parts + 1] = pack_uint(v, 8) end
  else
    error("paddle.to_tensor: dtype " .. tostring(dt) .. " is not supported "
      .. "yet (float32 / int32 / int64)", 2)
  end
  local core_place = place or device_mod._default_core_place()
  local t = paddle_core.from_host_bytes(table.concat(parts), dims, pd,
                                        core_place)
  t:set_stop_gradient(stop_gradient)
  return t
end

local to_tensor_rule = rule {
  { name = "data", type = argrule.any,
    doc = "number / nested table of numbers / Tensor (creation.py:1689)" },
  { name = "dtype", type = argrule.Optional { dtype.check }, opt = true,
    doc = "float32 / int32 / int64; nil = the default dtype (float32)" },
  { name = "place", type = argrule.any, opt = true,
    doc = "core place handle; nil = current default device" },
  { name = "stop_gradient", type = argrule.boolean, opt = true,
    default = true, doc = "default true (creation.py:1690)" },
}(to_tensor_impl)

-- Is this table a PURE data array -- every key a positive integer, every
-- element a number or a nested table (recursively: numbers/tables only)?
-- A boolean/string option anywhere (or a named key) disqualifies it.
local function is_pure_array(t)
  for k, v in pairs(t) do
    if type(k) ~= "number" or k < 1 or k ~= math.floor(k) then
      return false
    end
    if type(v) ~= "number" and type(v) ~= "table" then
      return false
    end
    if type(v) == "table" and not is_pure_array(v) then
      return false
    end
  end
  return true
end

-- Brace depth == tensor rank (2026-12-01 rule, user): the outer braces ARE
-- part of the tensor as long as the table is a pure data array --
--   to_tensor{1,1}        -> {1,1}      (1-D)
--   to_tensor{{1,1}}     -> {{1,1}}    (2-D, == Python [[1,1]])
--   to_tensor{{1,2},{3,4}}-> {{1,2},{3,4}} (2-D)
-- The moment an option shows up (a named key, a boolean, a dtype string)
-- the outer table is the ARGUMENT wrapper instead, and data is its first
-- positional element:
--   to_tensor{{1,1}, stop_gradient=false} -> {1,1} 1-D, differentiable
-- argrule's own table-call parse unwraps one level (data = t[1]), so the
-- pure-array form must bypass it and hand the WHOLE table to the impl.
-- (A positional boolean stays an error -- Python to_tensor(data, False)
-- is a TypeError too; pass stop_gradient by name.)
function M.to_tensor(...)
  if select("#", ...) == 1 then
    local t = ...
    if type(t) == "table" and getmetatable(t) == nil then
      if is_pure_array(t) then
        -- bypasses argrule, so its defaults must be filled by hand
        -- (stop_gradient=true, creation.py:1690)
        return to_tensor_impl(t, nil, nil, true)
      end
      -- Not a pure array. A POSITIONAL (array-slot) boolean is the common
      -- attempt at stop_gradient / requires_grad; without this it falls
      -- through to the whole-table data path and dies with an opaque
      -- "nested value must be a number, got boolean". A named-key option
      -- (stop_gradient = false) is legit and left to argrule's named parse.
      for i = 1, math.huge do
        local v = t[i]
        if v == nil then break end
        if type(v) == "boolean" then
          error("paddle.to_tensor: a positional boolean looks like an "
            .. "attempt to set stop_gradient, but options are passed by "
            .. "name: to_tensor{data, stop_gradient = false}", 2)
        end
      end
    end
  end
  return to_tensor_rule(...)
end

-- ---------------------------------------------------------------------
-- clone(x) -- creation.py:3606: paddle.clone(x) is literally x.clone().
-- Eager Tensor.clone IS assign_ad_func (eager_method.cc:917), and our
-- pd_op_assign calls the same function, so the copy keeps gradient
-- propagation. No `name` slot: the static-graph name argument is dropped
-- in the eager surface, the same way zeros/full drop theirs (D35).
-- ---------------------------------------------------------------------
M.clone = rule {
  { name = "x", type = Tensor, doc = "the tensor to copy" },
}(function(x)
  return x:clone()
end)

return M