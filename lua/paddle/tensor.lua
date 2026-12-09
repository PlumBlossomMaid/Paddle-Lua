-- lua/paddle/tensor.lua -- paddle.Tensor Lua face (P5 step 3)
-- Stage: P5 / M1 (WORKPLAN 2.5). After dtype.lua + device.lua.
--
-- Design: docs/migration/plan/modules/05-tensor.md + api/tensor.md +
-- 02-binding.md sec.3.5 (the __index triple duty: attribute/method lookup
-- MUST beat slicing, else x.shape gets parsed as a slice expression).
--
-- The C++ usertype (tensor_binding.cc) registers shape/ndim/dtype/numel/
-- is_contiguous/place_kind_index/item/to_host_bytes on the shared sol2
-- metatable. This file ENHANCES that same metatable from Lua (probe
-- verified: getmetatable(t) is a plain table, __index is a table lookup;
-- __tostring/__add are unset here). Indexing lands on the generated
-- pd_op_slice / pd_op_strided_slice C ABI functions.
--
-- 1-based indexing (D13/C4): positive Lua index n -> C++ n-1; negative
-- stays unchanged (-1 is the last element in both conventions) BUT the
-- strided_slice/slice kernels expect non-negative starts after clamping,
-- exactly like upstream ParseIndex does `start = start < 0 ? start + dim
-- : start` (slice_utils.h:407) -- so the clamp must happen HERE (Lua),
-- before the op call. End bounds: slice is [start, end); "1:3" (1-based
-- closed) becomes start 0, end 2 (see slice.cc lua_spec_to_cpp).

local paddle_core = require "paddle_core"

-- Ensure the eager runtime is up before touching any kernel. pd_init_once
-- is idempotent; a bare `require "paddle.tensor"` must leave a working
-- runtime behind (init.lua wires M.init but does not call it).
paddle_core.init()

local dtype_mod = require "paddle.dtype"
local device_mod = require "paddle.device"

local M = {}

-- ---------------------------------------------------------------------
-- shared usertype metatable + enhanced __index dispatch
-- ---------------------------------------------------------------------

-- A throwaway instance to reach the SHARED usertype metatable. sol2
-- registers one metatable per usertype; every later instance shares it,
-- so a single augmentation here covers all tensors. The instance itself
-- is dropped right after (GC frees the shell via __gc).
local probe = paddle_core.tensor{1}
local mt = getmetatable(probe)
local orig_index = mt.__index   -- sol2 method lookup table (table type)

-- Lua-side methods (operator methods arrive from the P3 generator later,
-- api/tensor.md sec.1.4 -- this table is where they land).
local METHODS = {}
-- Lua-side attribute values (getter functions of shape/ndim/... are
-- already C++ methods on orig_index; this table is for Lua-only attrs).
local ATTRS = {}

-- ---------------------------------------------------------------------
-- argrule contract machinery for the public method surface (2026-12-04,
-- ③: every public Tensor method is an argrule rule -- D31, argrule only,
-- no hand-rolled argument parsing)
--
-- The first rule is argrule's `self` convention (rule.lua
-- parse_self_call): `t:m(args)`, `t:m{ args }` and `t.m(t, args)` all
-- parse; `t.m(args)` (a '.' call drops self) fails the self rule and
-- gets the "method calls use ':'" hint. A zero-parameter method now
-- REJECTS extra arguments -- the raw sol2 closures silently ignored
-- them (measured: t:numel(1) returned 4 before this wrapper) -- and a
-- non-Tensor self is rejected before any C++ call, so misuse raises a
-- Lua error with a usage block instead of a sol2 stack-index message.
-- ---------------------------------------------------------------------
local argrule = require "argrule"
local rule = require "argrule.rule"

local function is_tensor(v)
  return type(v) == "userdata" and getmetatable(v) == mt
end

-- Python's bool parameters (blocking, copy, retain_graph,
-- set_stop_gradient) accept 0/1 through pybind's implicit conversion;
-- mirror that, but with Python's truthiness: 0 is FALSE (unlike Lua,
-- where 0 is true).
local BoolLike = argrule.Union { argrule.boolean, argrule.number }

local function boolish(v, default)
  if v == nil then return default end
  if type(v) == "number" then return v ~= 0 end
  return v == true
end

local function c_method(name)
  return rawget(orig_index, name)
end

-- ---------------------------------------------------------------------
-- device/dtype conversion: Tensor.to / :cpu / :cuda / :pin_memory and the
-- place / dtype attributes. Python refs (verified 2026-11-27 against the
-- installed paddle 3.5.0.dev): base/dygraph/tensor_patch_methods.py:599
-- (_to), :759 (to), :1111 (cpu), :1135 (cuda), :1242 (pin_memory);
-- nn/layer/layers.py:225-320 (_parse_to_args).
-- ---------------------------------------------------------------------
local VALID_DTYPES = {
  bfloat16 = true, bool = true, complex64 = true, complex128 = true,
  float16 = true, float32 = true, float64 = true,
  int8 = true, int16 = true, int32 = true, int64 = true, uint8 = true,
}

local cast_op = require("paddle._ops.cast").cast
local copy_to_op = require("paddle._ops.copy_to").copy_to

local function to_place_value(dev)
  if dev == nil then return nil end
  if type(dev) == "table" then return dev end
  return device_mod.device(tostring(dev))
end

local function to_dtype_enum(dt)
  if dt == nil then return nil end
  if type(dt) == "number" then return dt end
  return dtype_mod.to_pd_dtype(dt)
end

-- to(device|dtype|other, ...) -- Python's OVERLOADED to()
-- (tensor_patch_methods.py:599 _to, :759 to): one positional target may be
-- a device string, a Place value, a dtype object/name or another tensor,
-- and what the later slots mean depends on that target (Python's overloads):
--   to(device, dtype, blocking, copy) / to(dtype, blocking, copy) /
--   to(other, blocking, copy)
-- The rule names follow the dominant (device) branch; the impl shifts the
-- slots exactly like Python's _to. The named form is the natural Lua
-- spelling: t:to{ dtype = paddle.float64, blocking = false }.
METHODS.to = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "device", opt = true,
    type = argrule.Union { argrule.string, device_mod.is_place, is_tensor,
                           dtype_mod.check },
    doc = "device string / Place / dtype object or name / another tensor "
       .. "(overloaded)" },
  { name = "dtype", opt = true,
    type = argrule.Union { argrule.string, dtype_mod.check, BoolLike },
    doc = "dtype (object or name) after a device target, else blocking" },
  { name = "blocking", type = BoolLike, opt = true, default = true,
    doc = "copy synchronously" },
  { name = "copy", type = BoolLike, opt = true, default = false,
    doc = "force a fresh tensor even when nothing changes" },
}(function(t, target, second, third, fourth)
  local device, dtype, blocking, copy
  if target ~= nil and (is_tensor(target)
      or dtype_mod.check(target)
      or (type(target) == "string"
          and VALID_DTYPES[string.lower(target)])) then
    -- Python's to(dtype, blocking, copy) / to(other, blocking, copy)
    if is_tensor(target) then
      device = ATTRS.place(target)
      dtype = c_method("dtype")(target)
    else
      dtype = target
    end
    if second ~= nil and type(second) ~= "boolean"
        and type(second) ~= "number" then
      error("paddle.Tensor: to(): after a "
        .. (is_tensor(target) and "tensor" or "dtype")
        .. " target, argument 2 is blocking (a bool), got "
        .. type(second), 2)
    end
    blocking = boolish(second, true)
    copy = boolish(third, false)
  else
    -- Python's to(device, dtype, blocking, copy), or the named-only form
    device = target
    dtype = second
    blocking = boolish(third, true)
    copy = boolish(fourth, false)
  end
  local cur = t
  local want_dt = to_dtype_enum(dtype)
  if want_dt ~= nil and want_dt ~= c_method("dtype")(cur) then
    cur = cast_op(cur, want_dt)
  end
  local want_dev = to_place_value(device)
  if want_dev ~= nil then
    local kind, idx = cur:place_kind_index()
    if want_dev.kind ~= kind or want_dev.index ~= idx then
      cur = copy_to_op(cur, device_mod._to_core_place(want_dev), blocking)
    end
  end
  -- Python propagates stop_gradient explicitly across the cast/move
  -- (tensor_patch_methods.py:738: new_t.stop_gradient = t.stop_gradient);
  -- a copy_to output would otherwise not necessarily carry it.
  cur:set_stop_gradient(t.stop_gradient)
  -- copy=True asks for a fresh tensor even when dtype/place already match
  -- (Python to()'s copy_tensor path returns a deepcopy,
  -- tensor_patch_methods.py:739). t:clone() == assign, same as Python.
  if copy and cur == t then
    cur = t:clone()
  end
  return cur
end)

METHODS.cpu = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "blocking", type = BoolLike, opt = true, default = true,
    doc = "copy synchronously" },
}(function(t, blocking)
  local kind = select(1, t:place_kind_index())
  if kind == paddle_core.PD_PLACE_CPU then return t end
  return copy_to_op(t, device_mod._to_core_place(device_mod.CPUPlace()),
                    boolish(blocking, true))
end)

-- cuda(device_id=None, blocking=True) (tensor_patch_methods.py:1135):
-- device_id is a gpu id, a device string or a Place value.
METHODS.cuda = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "device_id", opt = true,
    type = argrule.Union { argrule.number, argrule.string, device_mod.is_place },
    doc = "gpu id / device string / Place; default = this card" },
  { name = "blocking", type = BoolLike, opt = true, default = true,
    doc = "copy synchronously" },
}(function(t, device_id, blocking)
  if not device_mod.is_compiled_with_cuda() then
    error("paddle.Tensor.cuda: No available device found.", 2)
  end
  local place
  if device_id == nil then
    place = device_mod.CUDAPlace(0)
  elseif type(device_id) == "number" then
    place = device_mod.CUDAPlace(device_id)
  elseif type(device_id) == "string" then
    place = device_mod.device(device_id)
  else
    place = device_id
  end
  return copy_to_op(t, device_mod._to_core_place(place), boolish(blocking, true))
end)

METHODS.pin_memory = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "blocking", type = BoolLike, opt = true, default = true,
    doc = "copy synchronously" },
}(function(t, blocking)
  if not device_mod.is_compiled_with_cuda() then
    error("paddle.Tensor.pin_memory: No CUDA support.", 2)
  end
  return copy_to_op(t, device_mod._to_core_place(device_mod.CUDAPinnedPlace()),
                    boolish(blocking, true))
end)

function ATTRS.place(t)
  local kind, idx = t:place_kind_index()
  return device_mod.from_kind(kind, idx)
end

-- x.T -- the dimensions reversed (Python Tensor.T, framework.py:2589: a
-- 1-D tensor returns itself, otherwise transpose with perm n-1..0). The
-- eager Tensor property is served by the transpose op (gen_ops_t.cc:151).
-- The transpose result is a strided VIEW, like Python's; to_host_buffer
-- materializes strided tensors since the Q-30 fix (capi/tensor.cc), so
-- item()/__tostring read it correctly without copying here.
function ATTRS.T(t)
  local n = c_method("ndim")(t)
  if n <= 1 then return t end
  local perm = {}
  for i = 1, n do perm[i] = n - i end
  return paddle_core.pd_op_transpose(t, perm)
end

-- ---------------------------------------------------------------------
-- scalar decode (__tostring / item printing)
-- little-endian host layout, phi stores raw host bytes (float16.h:1107
-- etc. are byte-exact) -- verified via to_host_bytes round-trip.
-- ---------------------------------------------------------------------

local function u32_at(bytes, off)
  return (bytes:byte(off)) + (bytes:byte(off + 1)) * 256
      + (bytes:byte(off + 2)) * 65536 + (bytes:byte(off + 3)) * 16777216
end

local function f32_at(bytes, off)
  local u = u32_at(bytes, off)
  local sign = (u >= 2147483648) and -1 or 1
  local exp = math.floor((u % 2147483648) / 8388608)
  local frac = u % 8388608
  if exp == 0 then
    return sign * (frac / 8388608) * 2 ^ -126
  elseif exp == 255 then
    return sign * math.huge
  end
  return sign * (1 + frac / 8388608) * 2 ^ (exp - 127)
end

local function i32_at(bytes, off)
  local u = u32_at(bytes, off)
  if u >= 2147483648 then return u - 4294967296 end
  return u
end

local function i64_at(bytes, off)
  -- two 32-bit halves; double holds up to 2^53 exactly, warn via dtype
  local lo = u32_at(bytes, off)
  local hi = u32_at(bytes, off + 4)
  local v = hi * 4294967296 + lo
  if hi >= 2147483648 then v = v - 18446744073709551616.0 end
  return v
end

local function f64_at(bytes, off)
  local lo = u32_at(bytes, off)
  local hi = u32_at(bytes, off + 4)
  local sign = (hi >= 2147483648) and -1 or 1
  local exp = math.floor((hi % 2147483648) / 1048576)
  local frac = (hi % 1048576) * 4294967296 + lo
  if exp == 0 then
    return sign * (frac / 4503599627370496.0) * 2 ^ -1022
  elseif exp == 2047 then
    return sign * math.huge
  end
  return sign * (1 + frac / 4503599627370496.0) * 2 ^ (exp - 1023)
end

-- element size per dtype (paddle_c.h pd_dtype; esize also derivable from
-- #bytes / numel, but a table keeps decoding independent of numel=0).
local ESIZE = {
  [1] = 1,   -- BOOL
  [2] = 1,   -- UINT8
  [3] = 1,   -- INT8
  [4] = 2,   -- UINT16
  [5] = 2,   -- INT16
  [6] = 4,   -- UINT32
  [7] = 4,   -- INT32
  [8] = 8,   -- UINT64
  [9] = 8,   -- INT64
  [10] = 4,  -- FLOAT32
  [11] = 8,  -- FLOAT64
  [15] = 2,  -- FLOAT16 (decoding pending)
  [16] = 2,  -- BFLOAT16 (decoding pending)
}

local function decode_at(dtype_value, bytes, off)
  if dtype_value == 10 then return f32_at(bytes, off) end       -- FLOAT32
  if dtype_value == 11 then return f64_at(bytes, off) end       -- FLOAT64
  if dtype_value == 9 then return i64_at(bytes, off) end        -- INT64
  if dtype_value == 7 then return i32_at(bytes, off) end        -- INT32
  if dtype_value == 1 then return bytes:byte(off) end           -- BOOL
  if dtype_value == 2 then return bytes:byte(off) end           -- UINT8
  if dtype_value == 3 then                                      -- INT8
    local b = bytes:byte(off)
    if b >= 128 then b = b - 256 end
    return b
  end
  if dtype_value == 4 then                                      -- UINT16
    return bytes:byte(off) + bytes:byte(off + 1) * 256
  end
  if dtype_value == 5 then                                      -- INT16
    local u = bytes:byte(off) + bytes:byte(off + 1) * 256
    if u >= 32768 then u = u - 65536 end
    return u
  end
  if dtype_value == 8 then
    -- UINT64: decode unsigned (no sign flip in i64_at)
    return u32_at(bytes, off + 4) * 4294967296 + u32_at(bytes, off)
  end
  return nil  -- undecodable dtype for now
end

-- ---------------------------------------------------------------------
-- string slice: "1:3, :" -> strided_slice args (05-tensor.md sec.3.1)
-- core.slice_spec already rewrites 1-based positive fields to 0-based;
-- THIS side then clamps negatives per dimension length and fills missing
-- start/stop (Python slice.indices semantics), then drops whole-dim
-- slices (upstream ParseIndex skips start==0 && end==dim && step==1).
-- ---------------------------------------------------------------------

local function clamp_neg(v, dim)
  if v < 0 then v = v + dim end
  if v < 0 then v = 0 end
  if v > dim then v = dim end
  return v
end

-- field is one dimension of the already-0-based spec string
-- (e.g. "0:2", ":", "::-1", "2:", ":3", "::2"). Returns nil (whole dim)
-- or { start, stop, step } in 0-based Python slice.indices semantics.
-- NOTE: only the DEFAULTS are filled here (Python slice.indices); the
-- kernel's normalize_interval (phi/kernels/funcs/slice_utils.h:128) is
-- the authority on clamping/negative handling, and strided_slice_kernel
-- (stride/strided_slice_kernel.cc:60-61) turns the -dim-1 sentinel into
-- -1. So pass values through -- over-normalizing here breaks "::-1".
local function parse_dim_spec(field, dim)
  if field == "" then return nil end
  local a, b, c = field:match("^([^:]*):([^:]*):?(.*)$")
  if a == nil then
    -- bare number: integer index on this dim -> slice [n, n+1)
    local n = tonumber(field)
    if n == nil then
      error(("paddle: bad slice spec field '%s'"):format(field))
    end
    return { start = n, stop = n + 1, step = 1, bare = true }
  end
  local start, stop, step = a, b, c
  if step == "" then step = nil end
  local s = (start == "" or start == nil) and nil or tonumber(start)
  local e = (stop == "" or stop == nil) and nil or tonumber(stop)
  local st = step and tonumber(step) or 1
  if st == 0 then
    error("paddle: bad slice spec: step cannot be 0")
  end
  -- Python slice.indices defaults (both conventions from the end)
  if st > 0 then
    s = s or 0
    e = e or dim
  else
    s = s or (dim - 1)
    e = e or (-dim - 1)   -- sentinel: up to and including index 0
  end
  return { start = s, stop = e, step = st }
end

-- Build {axes, starts, ends, strides} for strided_slice from a spec
-- string against a shape (1-based dims already read as Lua table).
local function spec_to_strided(spec, shape)
  local axes, starts, ends, strides = {}, {}, {}, {}
  local nspec = 0
  for _ in spec:gmatch("[^,]+") do
    nspec = nspec + 1
  end
  if nspec > #shape then
    error(("paddle: slice spec has %d dims but tensor has %d"):format(
      nspec, #shape))
  end
  local d = 0
  for dim_field in spec:gmatch("[^,]+") do
    d = d + 1
    local dim = shape[d]
    local parsed = parse_dim_spec(dim_field, dim)
    if parsed == nil then
      -- whole-dim (":") is skipped entirely (upstream continue)
    else
      if parsed.bare then
        -- a bare integer is an ELEMENT index (upstream basic indexing):
        -- out of range must ERROR like the reference does -- a clamped
        -- strided_slice would silently yield an empty tensor (measured:
        -- "2,44" on a 2x3 returned {1, 0}). slice_spec already rewrote a
        -- positive 1-based number to 0-based; negatives stay as written.
        local n = parsed.start
        local s0 = n
        if s0 < 0 then s0 = s0 + dim end
        if s0 < 0 or s0 >= dim then
          local shown = n >= 0 and (n + 1) or n   -- display 1-based (C4)
          error(("paddle: index %d out of range for axis %d (size %d)")
            :format(shown, d, dim), 2)
        end
        parsed.start, parsed.stop = s0, s0 + 1
      end
      -- skip whole-dim slices (start==0 && end==dim && step==1)
      if not (parsed.start == 0 and parsed.stop == dim and parsed.step == 1) then
        axes[#axes + 1] = d - 1
        starts[#starts + 1] = parsed.start
        ends[#ends + 1] = parsed.stop
        strides[#strides + 1] = parsed.step
      end
    end
  end
  return axes, starts, ends, strides
end

-- ---------------------------------------------------------------------
-- indexing: number / table / string key -> tensor
-- ---------------------------------------------------------------------

local function shape_of(t)
  return t:shape()   -- paddle.Size, 1-based dims (tensor.lua METHODS.shape)
end

-- x[n] (number key): first-dim index, 1-based. Negative from the end.
-- integer indexing uses slice op with decrease_axis (upstream
-- getTensorWithBasicIndexing -> slice + decrease -> squeeze).
local function index_number(t, n)
  if type(n) ~= "number" then
    error("paddle: index must be a number, got " .. type(n))
  end
  -- 1-based (C4): elements are 1..dim or -dim..-1. A fractional index is
  -- meaningless and 0 has no element (the first is x[1]). Python rejects
  -- both (only integer/slice indices; 0-based x[0] is our x[1]) -- align
  -- with a clear error instead of flooring, which also used to alias
  -- x[0] onto x[1] silently.
  if n ~= math.floor(n) then
    error(("paddle.Tensor: index must be an integer (1-based), got %s; "
      .. "for a range use a '1:3' string or a {lo, hi} table"):format(
      tostring(n)), 2)
  end
  if n == 0 then
    error("paddle.Tensor: indices are 1-based, there is no element 0 "
      .. "(the first is x[1])", 2)
  end
  local shape = shape_of(t)
  if #shape == 0 then
    error("paddle: cannot index a 0-d tensor with x[n], use x:item()")
  end
  local dim0 = shape[1]
  local i = n
  local start = i
  if start > 0 then start = start - 1 end           -- 1-based -> 0-based
  if start < 0 then start = start + dim0 end        -- negative from the end
  if start < 0 or start >= dim0 then
    error(("paddle: index %d out of range for axis 1 (size %d)"):format(
      i, dim0))
  end
  return paddle_core.pd_op_slice(t, {0}, {start}, {start + 1}, {1}, {0})
end

-- x[{i, j}] / x[{i, {a,b}}] (table key): multi-dim. Element-wise integer
-- indices (decrease per axis) or {lo, hi} closed sub-intervals; upstream
-- maps both through slice. v1: integers only (05-tensor.md sec.6 defers
-- masks).
local function index_table(t, idx)
  if type(idx) ~= "table" then
    error("paddle: multi-dim index must be a table")
  end
  local shape = shape_of(t)
  local n = #idx
  if n > #shape then
    error(("paddle: index has %d dims but tensor has %d"):format(n, #shape))
  end
  local axes, starts, ends, decrease = {}, {}, {}, {}
  for d = 1, n do
    local k = idx[d]
    if type(k) == "number" then
      local dim = shape[d]
      local i = math.floor(k)
      local start = i
      if start > 0 then start = start - 1 end       -- 1-based -> 0-based
      if start < 0 then start = start + dim end
      if start < 0 or start >= dim then
        error(("paddle: index %d out of range for axis %d (size %d)")
          :format(i, d, dim))
      end
      axes[#axes + 1] = d - 1
      starts[#starts + 1] = start
      ends[#ends + 1] = start + 1
      decrease[#decrease + 1] = d - 1
    elseif type(k) == "table" then
      -- {lo, hi} closed sub-interval on this dim
      local lo, hi = k[1], k[2]
      if type(lo) ~= "number" or type(hi) ~= "number" then
        error("paddle: sub-interval must be {lo, hi}")
      end
      local dim = shape[d]
      local s0 = lo > 0 and (lo - 1) or lo           -- 1-based -> 0-based
      local e0 = hi
      if s0 < 0 then s0 = s0 + dim end
      if e0 < 0 then e0 = e0 + dim + 1 end           -- closed -> open
      axes[#axes + 1] = d - 1
      starts[#starts + 1] = s0
      ends[#ends + 1] = e0
    else
      error("paddle: multi-dim index element must be number or {lo, hi}")
    end
  end
  if #axes == 0 then return t end
  -- infer_flags: all 1 (values always given; no infer needed)
  local infer = {}
  for i = 1, #axes do infer[i] = 1 end
  return paddle_core.pd_op_slice(t, axes, starts, ends, infer, decrease)
end

-- x["1:3, :"] (string key): D14 string indexing.
local function index_string(t, spec)
  if type(spec) ~= "string" then
    error("paddle: index must be number, table or string")
  end
  local zero = paddle_core.slice_spec(spec)  -- 1-based -> 0-based text
  local axes, starts, ends, strides =
    spec_to_strided(zero, shape_of(t))
  if #axes == 0 then return t end
  return paddle_core.pd_op_strided_slice(t, axes, starts, ends, strides)
end

-- x[tensor] (a Tensor key): Python __getitem__'s tensor branches
-- (base/variable_index.py:116 get_value_for_bool_tensor + the advanced
-- integer-index path). Index-tensor CONTENTS are 1-based (C4): the C ABI
-- layer subtracts 1 for gather_nd / index_select (index_semantics.lua),
-- and nonzero returns its coordinates +1, so nonzero -> gather_nd
-- round-trips exactly (the +1 and -1 cancel).
--
--   bool Tensor, same rank    -> masked_select(x, mask)
--   bool Tensor, lower rank   -> gather_nd(x, nonzero(mask))
--       (variable_index.py:116-137: a bool index's dims must not exceed
--        the tensor's, and each shared dim's size must match)
--   integer Tensor (0-d)      -> a scalar row number, like x[n]
--   integer Tensor (1-D)      -> index_select on axis 0 (row pick)
--   integer Tensor (N-D)      -> gather_nd along axis 0 with an appended
--       coordinate dim; numpy x[idx] (idx (a,b,...)) has result shape
--       idx.shape + x.shape[2..]
local function index_tensor(t, idx)
  local ishape = idx:shape()
  local xshape = shape_of(t)
  local dname = tostring(idx.dtype)
  if dname == "bool" then
    if #ishape > #xshape then
      error(("paddle.Tensor: bool mask has %d dims, more than the tensor's "
        .. "%d"):format(#ishape, #xshape), 2)
    end
    for d = 1, #ishape do
      if ishape[d] ~= -1 and xshape[d] ~= -1 and ishape[d] ~= xshape[d] then
        error(("paddle.Tensor: bool mask dim %d is %d, tensor dim is %d")
          :format(d, ishape[d], xshape[d]), 2)
      end
    end
    if #ishape == #xshape then
      return paddle_core.pd_op_masked_select(t, idx)
    end
    -- lower-rank mask (e.g. a 1-D row mask on a matrix): the true
    -- entries' coordinates pick whole slices
    local coords = paddle_core.pd_op_nonzero(idx)
    return paddle_core.pd_op_gather_nd(t, coords)
  end
  if dname ~= "int32" and dname ~= "int64" then
    error("paddle.Tensor: a Tensor index must be a bool mask or an integer "
      .. "tensor (int32/int64), got " .. dname, 2)
  end
  if #ishape == 0 then
    return index_number(t, idx:item())
  end
  if #ishape == 1 then
    local isel = require("paddle._ops.index_select").index_select
    return isel(t, idx, 1)             -- Lua axis 1 -> C++ axis 0
  end
  local unsq = require("paddle._ops.unsqueeze").unsqueeze
  local col = unsq(idx, { #ishape + 1 })  -- append the coordinate dim
  return paddle_core.pd_op_gather_nd(t, col)
end

-- insight.Array as an index: convert to a Tensor first (the ToTensor
-- pattern, vision/transforms/init.lua:123 -- DLPack bytes ->
-- from_host_bytes). A bool/uint8 mask becomes a bool tensor, int32/int64
-- pass through; anything else is not a valid index. Lazy: Insight7 is a
-- soft dep (D26), only touched when an Array actually appears.
local function array_index_to_tensor(a)
  local ok, ins = pcall(require, "insight")
  if not ok then return nil end
  local dt = a.dtype
  local pd_dt
  if dt == ins.bool or dt == ins.uint8 then
    pd_dt = paddle_core.PD_DTYPE_BOOL
  elseif dt == ins.int32 then
    pd_dt = paddle_core.PD_DTYPE_INT32
  elseif dt == ins.int64 then
    pd_dt = paddle_core.PD_DTYPE_INT64
  else
    return nil
  end
  a = a:contiguous()
  local dlm = ins.to_dlpack(a)
  local bytes = dlm:bytes()          -- method (insight_lua.cpp:1108)
  local dims = {}
  for d = 1, a.ndim do dims[d] = a.shape[d] end
  local place = paddle_core.pd_place_new(paddle_core.PD_PLACE_CPU, 0)
  return paddle_core.from_host_bytes(bytes, dims, pd_dt, place)
end

-- ---------------------------------------------------------------------
-- operator method face (api/tensor.md sec.1.4): x:abs() / x:sum{axis=1}.
-- A method IS the curated top-level argrule function (top_ops) with the
-- tensor bound to its first "x" slot: positional calls prepend self, and
-- a single-table call injects x = self before argrule validates the keys
-- -- so a typo like x:sum{axes=1} is still REJECTED instead of being
-- silently defaulted. The curated list is exactly the ops whose first
-- slot is a scalar Tensor named "x"; list-input ops (stack/concat) and
-- creation ops (zeros/ones/...) are not methods here, matching Python.
-- ---------------------------------------------------------------------
local top_ops = require "paddle.top_ops"

local op_methods = {}
do
  local names = {
    "abs", "sqrt", "square", "log", "log10",
    "divide", "maximum", "minimum", "multiply",
    "add", "subtract",
    "equal", "not_equal", "greater_than", "greater_equal",
    "less_than", "less_equal",
    "sum", "mean", "argmax", "argsort", "topk",
    "unsqueeze", "cast",
  }
  for _, name in ipairs(names) do
    local fn = top_ops[name]
    op_methods[name] = function(self, ...)
      local n = select("#", ...)
      if n == 0 then
        return fn(self)
      end
      local a1 = select(1, ...)
      if n == 1 and type(a1) == "table" then
        -- named/mixed form: bind self to the x slot unless given
        if a1.x == nil and a1[1] == nil then
          a1.x = self
        end
        return fn(a1)
      end
      return fn(self, ...)
    end
  end
end

-- ---------------------------------------------------------------------
-- __index dispatch (02-binding.md sec.3.5): methods/attrs BEAT slicing
-- ---------------------------------------------------------------------

local function tensor_index(t, k)
  if type(k) == "number" then
    return index_number(t, k)
  elseif type(k) == "table" then
    -- A table containing a STRING element is read as a concatenation of
    -- spec pieces: numbers become their literal text, strings pass
    -- verbatim, and the pieces joined by "," form ONE Python-style spec
    -- (the 2026-12-01 max-freedom rule: whatever the user writes, removing
    -- the quotes must yield a valid Python index). So a{4, "3:5,2"} and
    -- a["4,3:5,2"] are the same slice, and a string piece holding commas
    -- simply contributes the dims it covers. A table with NO string
    -- element keeps the older closed-interval convenience form
    -- (a{4} squeezes, a{4, {3,5}} is closed) -- those two forms stay
    -- untouched.
    local has_string = false
    for d = 1, #k do
      if type(k[d]) == "string" then
        has_string = true
        break
      end
    end
    if has_string then
      local pieces = {}
      for d = 1, #k do
        local e = k[d]
        if type(e) == "number" then
          pieces[d] = tostring(e)
        elseif type(e) == "string" then
          pieces[d] = e
        else
          error("paddle: in a mixed index table elements must be number or "
            .. "string (a closed {lo, hi} interval cannot mix with string "
            .. "ranges; write the equivalent half-open range, e.g. '1:4')", 2)
        end
      end
      return index_string(t, table.concat(pieces, ","))
    end
    return index_table(t, k)
  elseif type(k) == "userdata" then
    -- Tensor / insight.Array index (bool mask or integer index), the
    -- Python __getitem__ tensor branches. A paddle Tensor is identified
    -- by the shared usertype metatable; any other userdata is offered to
    -- the Insight Array converter (a numpy-position ndarray).
    if getmetatable(k) == mt then
      return index_tensor(t, k)
    end
    local conv = array_index_to_tensor(k)
    if conv ~= nil then
      return index_tensor(t, conv)
    end
    error("paddle.Tensor: unsupported userdata index (expected a paddle "
      .. "Tensor mask/index or an insight.Array mask/index)", 2)
  end
  -- Remaining key types (nil, boolean, function, thread) are not valid
  -- indices in Python either; a bad index must raise a readable Lua
  -- error, it must not sink the interpreter.
  if type(k) ~= "string" then
    error(("paddle.Tensor: unsupported index type '%s' (expected an "
      .. "integer, a 'a:b' slice string, a table, or a Tensor/Array "
      .. "mask or index)"):format(type(k)), 2)
  end
  -- string key: Lua methods first (may override C++), then operator
  -- methods (curated argrule face), then ATTRIBUTES (Python getter
  -- properties: shape/dtype/place/ndim/name/grad/stop_gradient/T), then
  -- sol2 methods, then slicing -- 02-binding.md sec.3.5.
  -- ATTRS must precede sol2: the C++ usertype also exposes raw
  -- shape()/dtype()/ndim()/name()/grad()/stop_gradient() functions there,
  -- and those would shadow the property values (2026-12-06).
  local m = METHODS[k]
  if m ~= nil then return m end
  m = op_methods[k]
  if m ~= nil then return m end
  local a = ATTRS[k]
  if a ~= nil then
    if type(a) == "function" then return a(t) end
    return a
  end
  m = rawget(orig_index, k)
  if m ~= nil then return m end
  -- not a method/attr: slicing, with a spelling-error guard
  if not string.find(k, ":") and not string.find(k, ",") then
    error(("paddle.Tensor: unknown attribute or method '%s'"):format(k), 2)
  end
  return index_string(t, k)
end

mt.__index = tensor_index

-- ---------------------------------------------------------------------
-- __tostring: Python paddle repr with [] -> {} (2026-11-26):
--   Tensor(shape={2, 2}, dtype=float32, place=Place(cpu), stop_gradient=False,
--          {{1., 1.},
--           {1., 1.}})
-- Value text mirrors np.array2string(separator=', '): integral floats
-- print "1.", ints plain, bool True/False, and >1000 elements truncate
-- each dim to edgeitems=3 with "...". (Python paddle prints a tensor by
-- handing its numpy view to array2string; these are that call's defaults,
-- kept here only as the print thresholds -- no numpy dependency.)
-- ---------------------------------------------------------------------

local PRINT_THRESHOLD = 1000
local PRINT_EDGEITEMS = 3

-- pd_place_kind_name returns upper case ("CPU"/"GPU"/"GPUPINNED"); the
-- Python Place repr is lower case and only cpu is un-numbered.
local PLACE_PY = {
  CPU = "cpu", GPU = "gpu", GPUPINNED = "cuda_pinned",
  XPU = "xpu", XPUPINNED = "xpu_pinned", IPU = "ipu", CUSTOM = "custom",
}

local function fmt_scalar(dt, v)
  if v == nil then return "?" end                            -- undecodable
  if dt == 1 then return v ~= 0 and "True" or "False" end     -- BOOL
  if dt == 2 or dt == 3 or dt == 4 or dt == 5
     or dt == 6 or dt == 7 or dt == 8 or dt == 9 then
    return tostring(v)
  end
  if v ~= v then return "nan" end
  if v == math.huge then return "inf" end
  if v == -math.huge then return "-inf" end
  local s = string.format("%.14g", v)
  if not s:find("[.eEnN]") then s = s .. "." end   -- numpy: 1.0 prints "1."
  return s
end

-- numpy array2string layout: one line per inner dim, each deeper level
-- indented one more space. Skipped (truncated) items still consume their
-- slice of the flat cursor so the tail elements decode correctly.
local function build_values(vals, shape, dt, dim, pos, indent, truncate)
  local n = shape[dim]
  local cut = truncate and n > 2 * PRINT_EDGEITEMS
  local items = {}
  local elided = false
  for i = 1, n do
    local keep = (not cut) or (i <= PRINT_EDGEITEMS)
      or (i > n - PRINT_EDGEITEMS)
    local s
    if dim == #shape then
      pos = pos + 1
      if keep then s = fmt_scalar(dt, vals[pos]) end
    elseif keep then
      s, pos = build_values(vals, shape, dt, dim + 1, pos, indent + 1,
                            truncate)
    else
      _, pos = build_values(vals, shape, dt, dim + 1, pos, indent + 1,
                            truncate)
    end
    if keep then
      items[#items + 1] = s
    elseif not elided then
      items[#items + 1] = "..."
      elided = true
    end
  end
  -- numpy separates scalars within a row with ", " and breaks the line
  -- between inner blocks with ",\n<indent>" (one more space per level)
  local sep = (dim == #shape) and ", " or (",\n" .. string.rep(" ", indent + 1))
  return "{" .. table.concat(items, sep) .. "}", pos
end

local function tostring_tensor(t)
  local shape = t:shape()
  local dims = "{" .. table.concat(shape, ", ") .. "}"
  local dname = tostring(t.dtype)                     -- canonical name string
  local dt = dtype_mod.to_pd_dtype(dname)          -- enum, for the decoder
  local kind, idx = t:place_kind_index()
  local pname = paddle_core.place_kind_name(kind)
  local place = (pname == "CPU")
    and "Place(cpu)"
    or ("Place(" .. (PLACE_PY[pname] or string.lower(pname)) .. ":" .. idx .. ")")
  local stop = t.stop_gradient and "True" or "False"
  local numel = t:numel()

  local value
  if numel == 0 then
    value = "{}"
  elseif #shape == 0 then
    value = fmt_scalar(dt, decode_at(dt, t:to_host_bytes(), 1))  -- 0-d
  else
    local esize = ESIZE[dt]
    if esize == nil then
      -- complex/float16/bfloat16/fp8: no decoder yet, header only
      return ("Tensor(shape=%s, dtype=%s, place=%s, stop_gradient=%s)"):format(
        dims, dname, place, stop)
    end
    local bytes = t:to_host_bytes()
    local vals = {}
    for i = 0, numel - 1 do
      vals[i + 1] = decode_at(dt, bytes, i * esize + 1)
    end
    value = build_values(vals, shape, dt, 1, 0, 7,
                         numel > PRINT_THRESHOLD)
  end
  return ("Tensor(shape=%s, dtype=%s, place=%s, stop_gradient=%s,\n       %s)"):format(
    dims, dname, place, stop, value)
end

mt.__tostring = tostring_tensor

-- ---------------------------------------------------------------------
-- arithmetic operators (05-tensor.md sec.3.4): elementwise ops. __eq is
-- deliberately NOT bound (pitfall 2: Lua __eq must return a boolean; use
-- paddle.equal{x,y}). Operands must be tensors for v1; scalar operands
-- are a later step (full_like broadcast).
-- ---------------------------------------------------------------------

-- scalar operand promotion (Python `t + 5` / `5 + t`, tensor math.py
-- binary ops wrap the scalar via to_tensor): the number becomes a full
-- tensor of the PARTNER's shape and dtype, then the same elementwise op
-- runs -- `ones{2,2} + 5` stays float32, int64 tensor + 1 stays int64.
-- Lazy require: paddle.top_ops is loaded after this file in init.lua.
local top_ops
local function scalar_to_tensor(v, like)
  if top_ops == nil then top_ops = require "paddle.top_ops" end
  return top_ops.full{ like:shape(), v, dtype = like.dtype }
end

local function arith(name, fn)
  mt["__" .. name] = function(a, b)
    if type(a) == "number" and type(b) == "userdata" then
      a = scalar_to_tensor(a, b)
    elseif type(a) == "userdata" and type(b) == "number" then
      b = scalar_to_tensor(b, a)
    end
    if type(a) ~= "userdata" or type(b) ~= "userdata" then
      error("paddle: " .. name .. " expects a tensor and a tensor or number")
    end
    return fn(a, b)
  end
end

arith("add", function(a, b) return paddle_core.pd_op_add(a, b) end)
arith("sub", function(a, b) return paddle_core.pd_op_subtract(a, b) end)
arith("mul", function(a, b) return paddle_core.pd_op_multiply(a, b) end)
arith("div", function(a, b) return paddle_core.pd_op_divide(a, b) end)

mt.__unm = function(a)
  return paddle_core.pd_op_scale(a, -1.0, 0.0, 1)
end

-- ---------------------------------------------------------------------
-- public Lua-side API additions (methods table)
-- ---------------------------------------------------------------------

-- ---------------------------------------------------------------------
-- public method contracts (2026-12-04, ③): the metadata getters, the
-- shape/item/backward faces and to/cpu/cuda/pin_memory are argrule
-- rules built on the machinery defined at the top of this file. The
-- internals (place_kind_index, to_host_bytes) stay raw sol2 closures:
-- they are plumbing for this very file, not user-facing API.
-- ---------------------------------------------------------------------

-- x.shape / x:shape() -- the tensor's shape as a paddle.Size instance
-- (1-based dims). Size is an honest physical array wearing a metatable
-- (size.lua), so the hot path (#s, s[i], table.concat, the
-- shape-as-C-argument conversion) is unchanged; what it adds is Paddle's
-- repr ("paddle.Size({2, 3})"), negative wrap and nil out-of-range
-- semantics on explicit indexing, and element-wise == between two shapes.
-- (api/README.md sec.2.3 notes the hot-path exception that is NOT a
-- pl.List.) It takes NO arguments: there is no `x:shape{spec}` form --
-- index the RESULT instead (x.shape[2]).
local size_mod
local function shape_size(t)
  if size_mod == nil then size_mod = require "paddle.size" end
  return size_mod.wrap(c_method("shape")(t))
end

-- Tensor PROPERTIES (2026-12-06). Python's Tensor.shape / dtype / place /
-- ndim / name / grad / stop_gradient are C getter attributes
-- (paddle/fluid/pybind/eager_properties.cc:1078 shape, :1050 dtype,
-- :1063 place, ...), not methods -- x.shape in Python is a paddle.Size
-- VALUE, and x.shape() raises TypeError. So Lua exposes them as
-- ATTRIBUTES returning values. One Lua-specific caveat: a key can only
-- hold one thing, and a primitive (number/string/nil/bool) can't be
-- called -- so the old zero-arg method spellings for the metadata
-- getters are replaced by plain attribute reads (x.ndim, x.dtype,
-- x.name, x.grad, x.stop_gradient). x.shape is the exception: its value
-- is a Size, and Size.__call (size.lua) makes x.shape, x.shape() and
-- x:shape() all work.
function ATTRS.shape(t) return shape_size(t) end

function ATTRS.ndim(t) return c_method("ndim")(t) end

-- t:numel() -- a Python METHOD (x.numel()); stays a method.
METHODS.numel = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t) return c_method("numel")(t) end)

-- t:retain_grads() / t:retain_grad() -- populate t.grad of a NON-LEAF
-- tensor after backward (Python eager_method.cc:978; retain_grad is the
-- alias at :1003). Without it t.grad stays nil after backward, exactly
-- like Python's None -- only leaf tensors keep grad. No-op on leaves and
-- outside autograd recording.
METHODS.retain_grads = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t)
  c_method("retain_grads")(t)
end)

METHODS.retain_grad = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t)
  c_method("retain_grad")(t)
end)

-- t:len() -- Python len(t) == shape[0] (math_op_patch.py:271-279 _len_;
-- "len() of a 0-D tensor is wrong"). 5.1 has no __len on userdata, so the
-- explicit method is the primary form; mt.__len below covers 5.2+ (#x).
METHODS.len = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t)
  local dims = c_method("shape")(t)
  if #dims == 0 then
    error("paddle: len() of a 0-D tensor is wrong", 2)
  end
  return dims[1]
end)

-- #x on 5.2+ (ignored on 5.1/LuaJIT, which never consult __len on
-- userdata -- api/tensor.md sec.1.3 pitfall 2).
mt.__len = function(t) return METHODS.len(t) end

-- x.dtype -- the dtype OBJECT (paddle.float32), mirroring Python where
-- t.dtype is a paddle.dtype instance: `x.dtype == paddle.float32` is the
-- comparison form, `tostring(x.dtype)` is "float32"; `x.dtype ==
-- "float32"` is FALSE exactly like Python (2026-12-09 measured). The
-- objects are singletons (dtype.lua), so == is plain identity. Callers
-- that need the C enum use paddle.dtype.to_pd_dtype(x.dtype).
function ATTRS.dtype(t) return dtype_mod.from_pd(c_method("dtype")(t)) end
-- t:is_contiguous() -- a Python METHOD; the C ABI answers 0/1, Python
-- returns a bool, so hand Lua a bool (reads naturally in conditions).
METHODS.is_contiguous = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t) return c_method("is_contiguous")(t) ~= 0 end)

-- t.stop_gradient (property) / t:set_stop_gradient(v) (setter) -- the
-- Paddle-native spelling (NOT requires_grad; C12). set_stop_gradient
-- keeps pybind's 0/1 tolerance for a bool parameter.
function ATTRS.stop_gradient(t) return c_method("stop_gradient")(t) end

METHODS.set_stop_gradient = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "value", type = BoolLike, doc = "true = stop gradient" },
}(function(t, v)
  c_method("set_stop_gradient")(t, boolish(v, false))
end)

-- t:element_size() -- bytes per element of this dtype (framework.py:2306
-- element_size). Backed by the same dtype->size table the C ABI uses.
METHODS.element_size = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t)
  local es = c_method("element_size")(t)
  if es == 0 then error("paddle: element_size(): dtype not decodable", 2) end
  return es
end)

-- t.name (property) / t:set_name(s) -- the debugging name
-- (framework.py:2435/2479).
function ATTRS.name(t) return c_method("name")(t) end

METHODS.set_name = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "value", type = argrule.string, doc = "new name" },
}(function(t, v)
  c_method("set_name")(t, v)
end)

-- t.grad -- the accumulated gradient tensor, or nil before backward.
function ATTRS.grad(t) return c_method("grad")(t) end

-- t:detach() -- a new tensor SHARING this storage, cut out of the autograd
-- graph (eager_method.cc:1441 tensor_method_detach: same impl, same name,
-- fresh autograd meta). A fresh meta reports stop_gradient=true
-- (autograd_meta.h:159 stop_gradient_{-1}), so gradients do NOT flow back
-- through it -- and the source keeps its own grad state.
METHODS.detach = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t) return c_method("detach")(t) end)

-- t:clear_gradient(set_to_zero?) / t:clear_grad() -- release the
-- accumulated grad (eager_method.cc:1066 tensor_clear_gradient).
-- set_to_zero=true zeroes a dense grad in place and marks the leaf's
-- accumulation fake-empty; false releases the grad's memory holder.
-- Python's clear_grad is the alias (tensor_patch_methods.py:838).
METHODS.clear_gradient = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "set_to_zero", type = BoolLike, opt = true, default = true,
    doc = "zero the grad in place (false = release its memory)" },
}(function(t, set_to_zero)
  c_method("clear_gradient")(t, boolish(set_to_zero, true))
end)

METHODS.clear_grad = METHODS.clear_gradient

-- t:register_hook(fn) -- a backward hook on this tensor's gradient
-- (C ABI pd_tensor_register_grad_hook; pybind face eager_method.cc:2239
-- tensor_register_grad_hook, Python wrapper tensor_patch_methods.py:526
-- returns TensorHookRemoveHelper). fn(grad) receives the incoming
-- gradient tensor; it may return a REPLACEMENT gradient tensor, or
-- nil/nothing to keep it. Returns a helper table with :remove().
-- stop_gradient=true raises (Paddle's own message).
METHODS.register_hook = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "hook", type = argrule.func,
    doc = "hook(grad) -> replacement gradient tensor or nil" },
  doc = "register a backward gradient hook; returns a "
     .. "{ remove = function() end } helper",
}(function(t, fn)
  local id = paddle_core.register_grad_hook(t, fn)
  local helper = { id = id }
  function helper:remove()
    if self.id ~= nil then
      paddle_core.remove_grad_hook(t, self.id)
      self.id = nil
    end
    return 0
  end
  return helper
end)

-- t:copy_from(src) -- deep-copy src's data into this tensor's storage
-- (the in-place parameter update behind the optimizer; 10-optimizer.md).
METHODS.copy_from = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "src", type = is_tensor,
    doc = "source tensor (dtype and place must match)" },
}(function(t, src)
  return c_method("copy_from")(t, src)
end)

-- t:clone() -- a deep copy that STAYS IN THE GRAPH (gradients flow back
-- through it). Python's Tensor.clone is literally assign_ad_func
-- (paddle/fluid/pybind/eager_method.cc:917 tensor_method_clone), and our
-- pd_op_assign (csrc/capi_gen/ops_a.cc:679, generated) calls the SAME
-- assign_ad_func, so clone == assign with no C-side work and no separate
-- clone op. Zero-parameter contract like the other getters.
METHODS.clone = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  doc = "a deep copy that keeps gradient propagation (clone == assign)",
}(function(t)
  return paddle_core.pd_op_assign(t)
end)

-- t:free() -- GC layer 5 explicit release (14-gc.md sec.3); idempotent.
METHODS.free = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t) return c_method("free")(t) end)

-- x:item(i) -- one element: no index for a 0-d tensor, a flat 1-based
-- integer index otherwise (coordinate form lands with P6). Multi-element
-- reads go through to_host_bytes (api/tensor.md sec.2.3).
M.item = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "index", type = argrule.number, opt = true,
    check = function(v) return v % 1 == 0 end,
    doc = "flat 1-based integer index; omit for a 0-d tensor" },
  doc = "read one element value",
}(function(t, i)
  -- 15-to-static.md sec.4 pit 3: reading a VALUE during paddle.jit.trace
  -- would silently freeze the control-flow branch taken this run. Error
  -- instead (eager-record gives a real value, which is exactly the trap).
  if paddle_core.trace_is_active and paddle_core.trace_is_active() then
    error("paddle: Tensor:item() during paddle.jit.trace freezes the "
          .. "branch taken this run -- restructure so the branch does "
          .. "not depend on tensor values", 2)
  end
  if i == nil then
    return c_method("item")(t)
  end
  local numel = c_method("numel")(t)
  if i < 1 or i > numel then
    error(("paddle: item(%d) out of range (numel=%d)"):format(i, numel))
  end
  local dt = c_method("dtype")(t)
  local esize = ESIZE[dt]
  if not esize then
    error("paddle: item(): dtype not decodable yet")
  end
  local bytes = c_method("to_host_bytes")(t)
  return decode_at(dt, bytes, (i - 1) * esize + 1)
end)

METHODS.item = M.item

-- t:tolist() -- the values as nested Lua tables (Python Tensor.tolist).
-- Row-major walk over the host bytes; to_host_bytes materializes any
-- non-contiguous view first (capi/tensor.cc, Q-30), so the flat layout is
-- row-major. A 0-d tensor unwraps to a scalar, like Python.
local function build_nested(dims, from, to, dt, esize, bytes, off)
  -- dims[from..to] are the dims still to unwrap (row-major walk)
  if from > to then
    return decode_at(dt, bytes, off), off + esize
  end
  local out = {}
  for i = 1, dims[from] do
    out[i], off = build_nested(dims, from + 1, to, dt, esize, bytes, off)
  end
  return out, off
end

METHODS.tolist = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
}(function(t)
  local dt = c_method("dtype")(t)
  local esize = ESIZE[dt]
  local dims = c_method("shape")(t)
  local ndim = c_method("ndim")(t)
  local numel = c_method("numel")(t)
  local bytes = c_method("to_host_bytes")(t)
  if esize == nil or (numel > 0 and decode_at(dt, bytes, 1) == nil) then
    error("paddle: tolist(): dtype not decodable yet", 2)
  end
  return (build_nested(dims, 1, ndim, dt, esize, bytes, 1))
end)

-- ---------------------------------------------------------------------
-- Insight7 interop (D26: Insight replaces numpy's position). Both faces
-- are COPY-based over host bytes: to_host_bytes materializes any strided
-- view (Q-30) so the payload is row-major; a zero-copy DLPack crossing on
-- the C side is the Q-22 follow-up. Insight7 stays a SOFT dependency --
-- the require happens per call and a missing module raises a clear error.
-- ---------------------------------------------------------------------
local INS_DTYPE_CODE = {
  [1] = "b1",   -- BOOL
  [2] = "u1",   -- UINT8
  [3] = "i1",   -- INT8
  [4] = "u2",   -- UINT16
  [5] = "i2",   -- INT16
  [6] = "u4",   -- UINT32
  [7] = "i4",   -- INT32
  [8] = "u8",   -- UINT64
  [9] = "i8",   -- INT64
  [10] = "f4",  -- FLOAT32
  [11] = "f8",  -- FLOAT64
  [12] = "c8",  -- COMPLEX64
  [13] = "c16", -- COMPLEX128
  [15] = "f2",  -- FLOAT16
}

local function insight_or_error(who)
  local ok, ins = pcall(require, "insight")
  if not ok then
    error("paddle: " .. who .. " needs Insight7 (D26) -- install the "
      .. "insight module first", 2)
  end
  return ins
end

-- t:to_insight() -- Tensor -> insight.Array (the numpy position, D26; the
-- upstream face is x.numpy(), framework.py:1981). Row-major host bytes ->
-- ins.from_dlpack(shape, dtype-code, bytes) (insight_lua.cpp:1025 -- the
-- convenience from-bytes path accepts numpy-style codes).
METHODS.to_insight = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  doc = "the values as an insight.Array (a copy; needs Insight7, D26)",
}(function(t)
  local ins = insight_or_error("to_insight()")
  local dt = c_method("dtype")(t)
  local code = INS_DTYPE_CODE[dt]
  if code == nil then
    error("paddle: to_insight(): unsupported dtype "
      .. "(bfloat16/float8/pstring)", 2)
  end
  return ins.from_dlpack(c_method("shape")(t), code,
                         c_method("to_host_bytes")(t))
end)

-- paddle.from_insight(arr) -- insight.Array -> Tensor (api/tensor.md
-- sec.2.4). Reads shape/dtype/bytes off the DLPack view (insight_lua.cpp
-- :1011 to_dlpack / :1108 bytes -- a COPY of the logical payload, so
-- strided views are safe) and mints a fresh CPU tensor via the same
-- host-buffer path the transforms use (transforms/init.lua ToTensor).
-- A 0-d Array goes through a {1} tensor + squeeze (from_host_bytes
-- requires ndim >= 1; pd_op_squeeze with no axis drops size-1 dims).
local function is_userdata(v) return type(v) == "userdata" end

M.from_insight = rule {
  { name = "array", type = is_userdata, doc = "an insight.Array" },
  doc = "an insight.Array -> a new CPU Tensor (a copy; needs Insight7)",
}(function(arr)
  local ins = insight_or_error("from_insight()")
  local dlm = ins.to_dlpack(arr)
  local bytes = dlm:bytes()   -- method, NOT a property (insight_lua.cpp:1108)
  local dims = dlm.shape      -- 1-based
  local dt = dlm.dtype
  dlm:release()
  local pd_dt
  if dt == ins.bool then pd_dt = paddle_core.PD_DTYPE_BOOL
  elseif dt == ins.uint8 then pd_dt = paddle_core.PD_DTYPE_UINT8
  elseif dt == ins.int8 then pd_dt = paddle_core.PD_DTYPE_INT8
  elseif dt == ins.uint16 then pd_dt = paddle_core.PD_DTYPE_UINT16
  elseif dt == ins.int16 then pd_dt = paddle_core.PD_DTYPE_INT16
  elseif dt == ins.uint32 then pd_dt = paddle_core.PD_DTYPE_UINT32
  elseif dt == ins.int32 then pd_dt = paddle_core.PD_DTYPE_INT32
  elseif dt == ins.uint64 then pd_dt = paddle_core.PD_DTYPE_UINT64
  elseif dt == ins.int64 then pd_dt = paddle_core.PD_DTYPE_INT64
  elseif dt == ins.float16 then pd_dt = paddle_core.PD_DTYPE_FLOAT16
  elseif dt == ins.float32 then pd_dt = paddle_core.PD_DTYPE_FLOAT32
  elseif dt == ins.float64 then pd_dt = paddle_core.PD_DTYPE_FLOAT64
  elseif dt == ins.complex64 then pd_dt = paddle_core.PD_DTYPE_COMPLEX64
  elseif dt == ins.complex128 then pd_dt = paddle_core.PD_DTYPE_COMPLEX128
  end
  if pd_dt == nil then
    error("paddle: from_insight(): unsupported Array dtype", 2)
  end
  local place = paddle_core.pd_place_new(paddle_core.PD_PLACE_CPU, 0)
  if #dims == 0 then
    local t1 = paddle_core.from_host_bytes(bytes, { 1 }, pd_dt, place)
    return paddle_core.pd_op_squeeze(t1, {})
  end
  return paddle_core.from_host_bytes(bytes, dims, pd_dt, place)
end)

-- x:backward(grad_tensors?, retain_graph?) -- ONE bottom layer with
-- paddle.autograd.backward (api/autograd.md sec.6 ②): this wrapper
-- delegates to core.backward so retain-graph / accumulation semantics
-- can never diverge. Python's Tensor.backward(grad_tensor=None,
-- retain_graph=None) takes a single gradient tensor; a list is accepted
-- too (the layer underneath is list-shaped).
--
-- NOTE: core.backward takes (tensors, grad_tensors, retain_graph). sol2
-- treats a nil MIDDLE argument as "argument list terminator" (measured
-- via _probe_optional, 2026-10-25): the optional param reads no value and
-- every LATER param is dropped too. So grads must NEVER be nil here --
-- use {} (empty list == no seeds, same semantics).
METHODS.backward = rule {
  { name = "self", type = is_tensor, doc = "the tensor" },
  { name = "grad_tensors",
    type = argrule.Union { is_tensor, argrule.List { is_tensor } },
    opt = true, doc = "gradient tensor (or list); omit to use ones" },
  { name = "retain_graph", type = BoolLike, opt = true, default = false,
    doc = "keep the graph after this backward" },
}(function(t, grad_tensors, retain_graph)
  local grads
  if grad_tensors == nil then
    grads = {}
  elseif is_tensor(grad_tensors) then
    grads = { grad_tensors }
  else
    grads = grad_tensors
  end
  return paddle_core.backward({ t }, grads, boolish(retain_graph, false))
end)

-- Expose the tables so the P3 generator can mount operator methods and
-- 05-tensor.md spelling-error checks can reuse them.
M.METHODS = METHODS
M.ATTRS = ATTRS
M._spec_to_strided = spec_to_strided
M._index_string = index_string
M._index_table = index_table
M._index_number = index_number

return M