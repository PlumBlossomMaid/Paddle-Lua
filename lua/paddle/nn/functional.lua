-- lua/paddle/nn/functional.lua -- paddle.nn.functional
-- Stage: P9 / M1 (WORKPLAN 2.9.3). Functional API: normalise args + call one op
-- (09-nn.md sec.1.4 key observation). User 2026-10-25: nearly all formal APIs use
-- argrule wrappers, no hand-written parsers; a finished API must get CI tests mirroring Python.
--
-- Blueprint: python/paddle/nn/functional/{activation,common}.py.
-- Index semantics (C4): axis et al. are all 1-based, negative unchanged (see index_semantics).
--
-- * Why the functional layer must pass defaults explicitly (not rely on _ops output):
--   the generated defaults come from yaml and disagree with the Python contract; three measured cases:
--     leaky_relu  yaml 0.02 (ops.yaml:3185) / Python 0.01 (activation.py:475)
--                / _ops output defaults to 0 (_ops/leaky_relu.lua)
--     softplus   yaml 20.0 (ops.yaml:5238) / _ops output defaults to 2.0
--                (_ops/softplus.lua) -- the generated default is wrong
--   the argrule rule table passes defaults explicitly, so the output never sees nil and never
--   triggers the generated default. The rule table is the single contract source.

local argrule = require "argrule"
local rule = require "argrule.rule"
local paddle_core = require "paddle_core"
local dtype_mod = require "paddle.dtype"

-- dropout_nd's uniform/full need a place argument. The mask must follow
-- the INPUT device, not the default device and not a hardcoded CPU: ops
-- run on the input's place, so a GPU input with a CPU mask would die in
-- greater_equal / multiply (mixed-device inputs, 2026-11-28).
local device_mod
local function x_place(x)
  if device_mod == nil then device_mod = require "paddle.device" end
  local kind, idx = x:place_kind_index()
  return device_mod._to_core_place(device_mod.from_kind(kind, idx))
end

-- Shared LuaTensor usertype metatable (tensor.lua augments the same one).
-- Structural tensor test, same pattern as nn/layer.lua.
local probe = paddle_core.tensor{1}
local TENSOR_MT = getmetatable(probe)
probe = nil
local function is_tensor(v)
  return type(v) == "userdata" and getmetatable(v) == TENSOR_MT
end
local Tensor = argrule.alias { function(v) return is_tensor(v) end }

local M = {}

-- in-place variants come with the generator (M2, skip_rules.lua trailing '_'), not hand-written (C8).
-- the rule table still carries an inplace param to match the Python signature; true raises a clear error.
local function no_inplace_yet(fname)
  return function()
    error("paddle.nn.functional." .. fname
          .. ": inplace=true needs the in-place op (trailing `_`), "
          .. "lands with the op generator (M2, skip_rules.lua)", 2)
  end
end

-- ---------------------------------------------------------------------
-- activations (first batch: core activations whose signatures were checked verbatim against the Python contract)
-- ---------------------------------------------------------------------

-- relu{x, inplace} -- activation.py:803-836 (_C_ops.relu/relu_ two paths)
M.relu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, inplace)
  if inplace then return no_inplace_yet "relu"() end
  return paddle_core.pd_op_relu(x)   -- ops_gen.h:411
end)

-- leaky_relu{x, negative_slope, inplace} -- activation.py:472-518
M.leaky_relu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "negative_slope", type = argrule.number, opt = true, default = 0.01,
    doc = "slope for x < 0 (default 0.01)" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, negative_slope, inplace)
  if inplace then return no_inplace_yet "leaky_relu"() end
  return paddle_core.pd_op_leaky_relu(x, negative_slope)  -- ops_gen.h:282
end)

-- silu{x, inplace} -- activation.py:1121 (_C_ops.silu)
M.silu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, inplace)
  if inplace then return no_inplace_yet "silu"() end
  return paddle_core.pd_op_silu(x)   -- ops_gen.h:452
end)

-- sigmoid{x} -- activation.py:36 re-export from tensor/math (_C_ops.sigmoid)
M.sigmoid = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
}(function(x)
  return paddle_core.pd_op_sigmoid(x)  -- ops_gen.h:449
end)

-- tanh{x} -- activation.py:36 re-export from tensor/math (_C_ops.tanh)
M.tanh = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
}(function(x)
  return paddle_core.pd_op_tanh(x)     -- ops_gen.h:488
end)

-- gelu{x, approximate} -- activation.py:40 re-export from _C_ops;
-- yaml default approximate=false (ops.yaml:2579)
M.gelu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "approximate", type = argrule.boolean, opt = true, default = false,
    doc = "use tanh approximation (yaml default false, ops.yaml:2579)" },
}(function(x, approximate)
  return paddle_core.pd_op_gelu(x, (approximate and 1 or 0))  -- ops_gen.h:230
end)

-- softmax{x, axis, dtype} -- activation.py:1191-1378;axis 1-based(C4),
-- negative unchanged; dtype unsupported in the first batch (needs a cast op chain, see nn-functional.md sec.7).
-- * index-semantics params are forwarded to the _ops output (it does the 1-based->0-based conversion,
--   see emit_lua's index_semantics; calling pd_op directly skips the conversion -- measured
--   "axis only supported 1, -1 or 3"-style errors).
M.softmax = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "axis", type = argrule.number, opt = true, default = -1,
    doc = "softmax axis, 1-based, negative counts from the end (C4)" },
}(function(x, axis)
  local wrap = require("paddle._ops.softmax")
  return wrap.softmax(x, axis)
end)

-- log_softmax{x, axis} -- activation.py:1729 (_C_ops.log_softmax)
M.log_softmax = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "axis", type = argrule.number, opt = true, default = -1,
    doc = "log-softmax axis, 1-based, negative from the end (C4)" },
}(function(x, axis)
  -- index-semantics params always go through the output (1-based->0-based conversion lives in the _ops layer)
  local wrap = require("paddle._ops.log_softmax")
  return wrap.log_softmax(x, axis)
end)

-- softplus{x, beta, threshold} -- yaml (ops.yaml:5238): beta=1.0,
-- threshold=20.0. Python re-exports from _C_ops (activation.py:41); the default is the
-- yaml default. * the generated default threshold=2.0 is wrong; the rule table passes 20.0 explicitly.
M.softplus = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "beta", type = argrule.number, opt = true, default = 1.0,
    doc = "softplus beta (yaml default, ops.yaml:5238)" },
  { name = "threshold", type = argrule.number, opt = true, default = 20.0,
    doc = "softplus threshold (yaml default 20.0, NOT the _ops default 2.0)" },
}(function(x, beta, threshold)
  return paddle_core.pd_op_softplus(x, beta, threshold)  -- ops_gen.h:461
end)

-- hardswish{x, inplace} -- activation.py:400-401 (inplace=False)
M.hardswish = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, inplace)
  if inplace then return no_inplace_yet "hardswish"() end
  return paddle_core.pd_op_hardswish(x)  -- ops_gen.h:243
end)

-- elu{x, alpha, inplace} -- activation.py:114 (alpha=1.0)
M.elu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "alpha", type = argrule.number, opt = true, default = 1.0,
    doc = "ELU alpha (activation.py:117)" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, alpha, inplace)
  if inplace then return no_inplace_yet "elu"() end
  return paddle_core.pd_op_elu(x, alpha)  -- ops_gen.h:154
end)

-- celu{x, alpha, inplace} -- activation.py:45 (alpha=1.0)
M.celu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "alpha", type = argrule.number, opt = true, default = 1.0,
    doc = "CELU alpha (activation.py:48)" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, alpha, inplace)
  if inplace then return no_inplace_yet "celu"() end
  return paddle_core.pd_op_celu(x, alpha)  -- ops_gen.h:87
end)

-- relu6{x, inplace} -- activation.py:991
M.relu6 = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, inplace)
  if inplace then return no_inplace_yet "relu6"() end
  return paddle_core.pd_op_relu6(x)  -- ops_gen.h:412
end)

-- hardtanh{x, min, max} -- activation.py:257 (min=-1.0, max=1.0)
M.hardtanh = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "min", type = argrule.number, opt = true, default = -1.0,
    doc = "lower clamp (activation.py:258)" },
  { name = "max", type = argrule.number, opt = true, default = 1.0,
    doc = "upper clamp (activation.py:259)" },
}(function(x, min, max)
  return paddle_core.pd_op_hardtanh(x, min, max)  -- ops_gen.h:244
end)

-- hardsigmoid{x, slope, offset, inplace} -- activation.py:325
M.hardsigmoid = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "slope", type = argrule.number, opt = true, default = 0.1666667,
    doc = "hardsigmoid slope (activation.py:328)" },
  { name = "offset", type = argrule.number, opt = true, default = 0.5,
    doc = "hardsigmoid offset (activation.py:329)" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, slope, offset, inplace)
  if inplace then return no_inplace_yet "hardsigmoid"() end
  return paddle_core.pd_op_hardsigmoid(x, slope, offset)  -- ops_gen.h:242
end)

-- thresholded_relu{x, threshold, value} -- activation.py:1651
M.thresholded_relu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "threshold", type = argrule.number, opt = true, default = 1.0,
    doc = "activation threshold (activation.py:1654)" },
  { name = "value", type = argrule.number, opt = true, default = 0.0,
    doc = "output value below threshold (activation.py:1655)" },
}(function(x, threshold, value)
  return paddle_core.pd_op_thresholded_relu(x, threshold, value)
  -- ops_gen.h:493
end)

-- selu{x, scale, alpha, inplace} -- activation.py:1038
M.selu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "scale", type = argrule.number, opt = true,
    default = 1.0507009873554805,
    doc = "selu scale (activation.py:1041)" },
  { name = "alpha", type = argrule.number, opt = true,
    default = 1.6732632423543772,
    doc = "selu alpha (activation.py:1042)" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, scale, alpha, inplace)
  if inplace then return no_inplace_yet "selu"() end
  return paddle_core.pd_op_selu(x, scale, alpha)  -- ops_gen.h:433
end)

-- ---------------------------------------------------------------------
-- second batch (2026-10-25): pure-forward / single-op activations remaining after the Python contract check.
-- glu/swiglu (y=nil branch) are composite (chunk not generated, v1 deferred, see tasks).
-- ---------------------------------------------------------------------

-- softsign{x} -- activation.py:1459 (_C_ops.softsign)
M.softsign = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
}(function(x)
  return paddle_core.pd_op_softsign(x)  -- ops_gen.h:463
end)

-- tanhshrink{x} -- activation.py:1610 (_C_ops.tanh_shrink, op name has an underscore
-- but the API name is tanhshrink -- naming rule: copy the Python function name)
M.tanhshrink = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
}(function(x)
  return paddle_core.pd_op_tanh_shrink(x)  -- ops_gen.h:489
end)

-- swish{x, inplace} -- activation.py:1498 (silu with another scaling; separate op swish)
M.swish = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, inplace)
  if inplace then return no_inplace_yet "swish"() end
  return paddle_core.pd_op_swish(x)  -- ops_gen.h:483
end)

-- log_sigmoid{x} -- activation.py:858 (_C_ops.logsigmoid, op name has no underscore)
M.log_sigmoid = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
}(function(x)
  return paddle_core.pd_op_logsigmoid(x)  -- gen_ops_l.cc:249
end)

-- mish{x, inplace} -- activation.py:1554; internally fixes lambda=20
-- (activation.py:1599 _C_ops.mish(x, 20)); yaml lambda has no default
-- (ops.yaml:3852) -> functional passes 20 explicitly, not exposed to the user.
M.mish = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, inplace)
  if inplace then return no_inplace_yet "mish"() end
  return paddle_core.pd_op_mish(x, 20.0)  -- ops_gen.h:342;lambda=20 fix
end)

-- softshrink{x, threshold} -- activation.py:1398 (threshold=0.5);
-- * the generated default threshold=0 is wrong (yaml 0.5 ops.yaml:5253) -> pass 0.5 explicitly
M.softshrink = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "threshold", type = argrule.number, opt = true, default = 0.5,
    doc = "shrink threshold (default 0.5)" },
}(function(x, threshold)
  return paddle_core.pd_op_softshrink(x, threshold)  -- ops_gen.h:462
end)

-- hardshrink{x, threshold} -- activation.py:302 (threshold=0.5)
M.hardshrink = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "threshold", type = argrule.number, opt = true, default = 0.5,
    doc = "shrink threshold (default 0.5)" },
}(function(x, threshold)
  return paddle_core.pd_op_hardshrink(x, threshold)  -- gen_ops_h.cc:17
end)

-- maxout{x, groups, axis} -- activation.py:904 (groups required, axis defaults 1);
-- yaml axis defaults 1 (ops.yaml:3721, 0-based) -> Lua 1-based default 2;
-- index semantics (C4), the output does 1-based->0-based (pass 2 explicitly).
M.maxout = rule {
  { name = "x", type = Tensor, doc = "input 4-D tensor [N,C,H,W]" },
  { name = "groups", type = argrule.number, doc = "channel groups (required)" },
  { name = "axis", type = argrule.number, opt = true, default = 2,
    doc = "channel axis, 1-based (default 2)" },
}(function(x, groups, axis)
  -- axis is index semantics: must go through the output for 1-based->0-based (maxout only
  -- accepts 1/-1/3, measured: calling pd_op directly with 2 errors at unary.cc:2825)
  local wrap = require("paddle._ops.maxout")
  return wrap.maxout(x, groups, axis)
end)

-- prelu{x, weight, data_format} -- activation.py:548; Python derives mode from
-- weight numel: numel==1 -> "all", else "channel" (activation.py:608-637);
-- data_format defaults "NCHW". * the generated default data_format/mode has embedded quotes
-- ("\"NCHW\"" generator bug) -> functional passes explicitly, never the generated default.
M.prelu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "weight", type = Tensor,
    doc = "learnable slope; numel==1 -> 'all', else per-channel" },
  { name = "data_format", type = argrule.string, opt = true,
    default = "NCHW", doc = "NC/NCL/NCHW/NCDHW/NLC/NHWC/NDHWC" },
}(function(x, weight, data_format)
  local mode = "all"
  if weight:numel() > 1 then
    mode = "channel"
    local fmt = data_format
    if fmt == "NCL" or fmt == "NCHW" or fmt == "NCDHW" then
      data_format = "NCHW"
    elseif fmt == "NLC" or fmt == "NHWC" or fmt == "NDHWC" then
      data_format = "NHWC"
    end  -- normalisation at activation.py:627
  end
  return paddle_core.pd_op_prelu(x, weight, data_format, mode)
  -- ops_gen.h:391
end)

-- rrelu{x, lower, upper, training, inplace} -- activation.py:671;
-- Python is_test = not training (activation.py:777), the op takes is_test.
M.rrelu = rule {
  { name = "x", type = Tensor, doc = "input tensor" },
  { name = "lower", type = argrule.number, opt = true, default = 1 / 8,
    doc = "lower bound (activation.py:672)" },
  { name = "upper", type = argrule.number, opt = true, default = 1 / 3,
    doc = "upper bound (activation.py:673)" },
  { name = "training", type = argrule.boolean, opt = true, default = true,
    doc = "train mode; is_test = not training (activation.py:777)" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
}(function(x, lower, upper, training, inplace)
  if inplace then return no_inplace_yet "rrelu"() end
  local is_test = 0
  if not training then is_test = 1 end
  return paddle_core.pd_op_rrelu(x, lower, upper, is_test)  -- ops_gen.h:426
end)

-- gumbel_softmax{x, temperature, hard, axis} -- activation.py:1925;
-- D35: decorators (alias layer) are not ported; we bind the decorated function = this signature. axis 1-based.
M.gumbel_softmax = rule {
  { name = "x", type = Tensor, doc = "logits tensor" },
  { name = "temperature", type = argrule.number, opt = true, default = 1.0,
    doc = "softmax temperature (activation.py:1926)" },
  { name = "hard", type = argrule.boolean, opt = true, default = false,
    doc = "hard one-hot sample (activation.py:1927)" },
  { name = "axis", type = argrule.number, opt = true, default = -1,
    doc = "softmax axis, 1-based, negative from the end (C4)" },
}(function(x, temperature, hard, axis)
  -- axis is index semantics: go through the output for 1-based->0-based (same lesson as softmax)
  local wrap = require("paddle._ops.gumbel_softmax")
  return wrap.gumbel_softmax(x, temperature, hard, axis)
end)

-- ---------------------------------------------------------------------
-- pooling (pooling.py): avg/max 1d/2d/3d + adaptive_avg/max 1d/2d/3d
-- directly bind pool2d/pool3d/max_pool2d_with_index/max_pool3d_with_index;
-- padding three-state parsing is a Lua rewrite (equivalent to pooling.py:135-193 _update_padding_nd).
-- ---------------------------------------------------------------------

-- scalar -> {v}*n (convert_to_list equivalent, layers_utils.py:51)
local function pool_to_list(v, n)
  if type(v) == "number" then
    local t = {}
    for i = 1, n do t[i] = v end
    return t
  end
  return v
end

-- symmetric-padding check: len==2n and pairwise equal (layers_utils.py:361,
-- 0-based compare (0,1),(2,3)... -> 1-based (1,2),(3,4)...)
local function pool_is_symmetric(padding, num_dims)
  if #padding ~= num_dims * 2 then return true end
  for i = 1, num_dims do
    if padding[i * 2 - 1] ~= padding[i * 2] then return false end
  end
  return true
end

-- dual list [[b,a],...]: batch/channel dims must be all 0 (pooling.py:95)
local function pool_zero_bandc(padding, channel_last)
  if channel_last then
    return padding[1][1] == 0 and padding[1][2] == 0
       and padding[#padding][1] == 0 and padding[#padding][2] == 0
  end
  return padding[1][1] == 0 and padding[1][2] == 0
     and padding[2][1] == 0 and padding[2][2] == 0
end

-- strip batch/channel dims from the dual list and flatten (pooling.py:102)
local function pool_exclude_bandc(padding, channel_last)
  local out = {}
  local from = channel_last and 2 or 3
  local to = channel_last and (#padding - 1) or #padding
  for i = from, to do
    out[#out + 1] = padding[i][1]
    out[#out + 1] = padding[i][2]
  end
  return out
end

-- take the [0],[2],... subscripts (dual -> single value)
local function pool_even(t)
  local out = {}
  for i = 1, #t, 2 do out[#out + 1] = t[i] end
  return out
end

-- pool_update_padding: padding three-state -> (paddings, padding_algorithm)
-- string SAME/VALID / number / list (a pair, 2n, n) (pooling.py:135)
local function pool_update_padding(padding, num_dims, channel_last, ceil_mode)
  if type(padding) == "string" then
    local up = string.upper(padding)
    if up ~= "SAME" and up ~= "VALID" then
      error(("Unknown padding: '%s'. It can only be 'SAME' or 'VALID'.")
        :format(padding), 2)
    end
    if up == "VALID" and ceil_mode then
      error('When Attr(padding) is "VALID", Attr(ceil_mode) must be False. '
        .. "Received ceil_mode: True.", 2)
    end
    local zero = {}
    for i = 1, num_dims do zero[i] = 0 end
    return zero, up
  end
  if type(padding) == "table" then
    -- dual list [[b,a],[b,a],...], including batch/channel dims
    if #padding == 2 + num_dims and type(padding[1]) == "table" then
      if not pool_zero_bandc(padding, channel_last) then
        error("Non-zero padding in the batch or channel dimensions is "
          .. "not supported.", 2)
      end
      local flat = pool_exclude_bandc(padding, channel_last)
      if pool_is_symmetric(flat, num_dims) then
        return pool_even(flat), "EXPLICIT"
      end
      return flat, "EXPLICIT"
    end
    -- [a,b,a,b,...] 2n or [d1,d2,...] n
    if #padding == 2 * num_dims and type(padding[1]) == "number" then
      if pool_is_symmetric(padding, num_dims) then
        return pool_even(padding), "EXPLICIT"
      end
      return padding, "EXPLICIT"
    end
    if #padding == num_dims and type(padding[1]) == "number" then
      return padding, "EXPLICIT"
    end
    error("Invalid padding: " .. tostring(padding), 2)
  end
  -- number
  return pool_to_list(padding, num_dims), "EXPLICIT"
end

-- 1d pooling padding expansion: 2 values -> [0,0,*p], 1 value -> [0,*p] (pooling.py:196)
local function pool_expand_low(padding)
  if #padding == 2 then
    return { 0, 0, padding[1], padding[2] }
  elseif #padding == 1 then
    return { 0, padding[1] }
  end
  error("The size of padding's dimension should be 1 or 2. But got padding="
    .. tostring(padding), 2)
end

-- validate data_format is legal + whether channel-last (pooling.py:108)
local function pool_channel_last(data_format, n)
  local map = {
    [1] = { "NCL", "NLC" },
    [2] = { "NCHW", "NHWC" },
    [3] = { "NCDHW", "NDHWC" },
  }
  local pair = map[n]
  if data_format ~= pair[1] and data_format ~= pair[2] then
    error(("Attr(data_format) should be '%s' or '%s'. Received %s")
      :format(pair[1], pair[2], tostring(data_format)), 2)
  end
  return data_format == pair[2]
end

-- pooling param types: kernel_size/stride = number or a table of numbers
local PoolLen = argrule.Union { argrule.number, argrule.table }
-- padding = number / string / table
local PoolPad = argrule.Union { argrule.number, argrule.string, argrule.table }

-- avg_pool1d{x, kernel_size, stride, padding, exclusive, ceil_mode}
-- pooling.py:246-293: NCL->NCHW unsqueeze, pool2d then squeeze
M.avg_pool1d = rule {
  { name = "x", type = Tensor, doc = "3-D [N,C,L] tensor (NCL)" },
  { name = "kernel_size", type = PoolLen, doc = "pool window (int or {L})" },
  { name = "stride", type = PoolLen, opt = true,
    doc = "stride (default kernel_size)" },
  { name = "padding", type = PoolPad, opt = true, default = 0,
    doc = "'SAME'/'VALID' / int / {L} / 2-list / pair-list" },
  { name = "exclusive", type = argrule.boolean, opt = true, default = true,
    doc = "exclude padding in avg (pooling.py:258)" },
  { name = "ceil_mode", type = argrule.boolean, opt = true, default = false,
    doc = "ceil output shape (pooling.py:259)" },
}(function(x, kernel_size, stride, padding, exclusive, ceil_mode)
  local x2 = paddle_core.pd_op_unsqueeze(x, { 2 })  -- NCL->NCHW (0-based axis 2)
  local ks = { 1, pool_to_list(kernel_size, 1)[1] }
  local st
  if stride == nil then st = ks else st = { 1, pool_to_list(stride, 1)[1] } end
  local pad, alg = pool_update_padding(padding, 1, false, ceil_mode)
  pad = pool_expand_low(pad)
  local out = paddle_core.pd_op_pool2d(
    x2, ks, st, pad, (ceil_mode and 1 or 0), (exclusive and 1 or 0),
    "NCHW", "avg", 0, 0, alg)
  return paddle_core.pd_op_squeeze(out, { 2 })
end)

-- max_pool1d{x, kernel_size, stride, padding, return_mask, ceil_mode,
--            dilation} -- pooling.py:619-708
M.max_pool1d = rule {
  { name = "x", type = Tensor, doc = "3-D [N,C,L] tensor (NCL)" },
  { name = "kernel_size", type = PoolLen, doc = "pool window (int or {L})" },
  { name = "stride", type = PoolLen, opt = true,
    doc = "stride (default kernel_size)" },
  { name = "padding", type = PoolPad, opt = true, default = 0,
    doc = "'SAME'/'VALID' / int / {L} / 2-list / pair-list" },
  { name = "return_mask", type = argrule.boolean, opt = true, default = false,
    doc = "also return max indices (1-based, C4)" },
  { name = "ceil_mode", type = argrule.boolean, opt = true, default = false,
    doc = "ceil output shape (pooling.py:637)" },
  { name = "dilation", type = PoolLen, opt = true, default = 1,
    doc = "dilation (pooling.py:638)" },
}(function(x, kernel_size, stride, padding, return_mask, ceil_mode, dilation)
  local x2 = paddle_core.pd_op_unsqueeze(x, { 2 })
  local d1 = pool_to_list(dilation, 1)
  local dl = { 1, d1[1] }
  local ks = { 1, pool_to_list(kernel_size, 1)[1] }
  local st
  if stride == nil then st = ks else st = { 1, pool_to_list(stride, 1)[1] } end
  local pad, alg = pool_update_padding(padding, 1, false, ceil_mode)
  pad = pool_expand_low(pad)
  local has_dilation = d1[1] ~= 1
  local out
  if return_mask or has_dilation then
    -- max_pool2d_with_index has two outputs, out/mask (python: return (o,m) or o[0])
    local o, m = paddle_core.pd_op_max_pool2d_with_index(
      x2, ks, st, pad, dl, 0, 0, (ceil_mode and 1 or 0))
    if return_mask then
      return paddle_core.pd_op_squeeze(o, { 2 }),
             paddle_core.pd_op_squeeze(m, { 2 })
    end
    out = paddle_core.pd_op_squeeze(o, { 2 })
  else
    out = paddle_core.pd_op_pool2d(
      x2, ks, st, pad, (ceil_mode and 1 or 0), 1,
      "NCHW", "max", 0, 0, alg)
    out = paddle_core.pd_op_squeeze(out, { 2 })
  end
  return out
end)

-- avg_pool2d{x, kernel_size, stride, padding, ceil_mode, exclusive,
--            divisor_override, data_format} -- pooling.py:322-411
M.avg_pool2d = rule {
  { name = "x", type = Tensor, doc = "4-D [N,C,H,W] tensor" },
  { name = "kernel_size", type = PoolLen, doc = "pool window (int or {H,W})" },
  { name = "stride", type = PoolLen, opt = true,
    doc = "stride (default kernel_size)" },
  { name = "padding", type = PoolPad, opt = true, default = 0,
    doc = "'SAME'/'VALID' / int / {H,W} / 4-list / pair-list" },
  { name = "ceil_mode", type = argrule.boolean, opt = true, default = false,
    doc = "ceil output shape (pooling.py:332)" },
  { name = "exclusive", type = argrule.boolean, opt = true, default = true,
    doc = "exclude padding in avg (pooling.py:333)" },
  { name = "divisor_override", type = argrule.number, opt = true,
    doc = "override division factor (pooling.py:407-411)" },
  { name = "data_format", type = argrule.string, opt = true, default = "NCHW",
    doc = "'NCHW' or 'NHWC' (pooling.py:335)" },
}(function(x, kernel_size, stride, padding, ceil_mode, exclusive,
          divisor_override, data_format)
  local cl = pool_channel_last(data_format, 2)
  local ks = pool_to_list(kernel_size, 2)
  local st = ks
  if stride ~= nil then st = pool_to_list(stride, 2) end
  local pad, alg = pool_update_padding(padding, 2, cl, ceil_mode)
  local out = paddle_core.pd_op_pool2d(
    x, ks, st, pad, (ceil_mode and 1 or 0), (exclusive and 1 or 0),
    data_format, "avg", 0, 0, alg)
  if divisor_override ~= nil then
    -- pooling.py:407:out * (k0*k1) / divisor_override
    out = paddle_core.pd_op_scale(
      out, ks[1] * ks[2] / divisor_override, 0, 1)
  end
  return out
end)

-- max_pool2d{x, kernel_size, stride, padding, return_mask, ceil_mode,
--            dilation, data_format} -- pooling.py:1172-1330
M.max_pool2d = rule {
  { name = "x", type = Tensor, doc = "4-D [N,C,H,W] tensor" },
  { name = "kernel_size", type = PoolLen, doc = "pool window (int or {H,W})" },
  { name = "stride", type = PoolLen, opt = true,
    doc = "stride (default kernel_size)" },
  { name = "padding", type = PoolPad, opt = true, default = 0,
    doc = "'SAME'/'VALID' / int / {H,W} / 4-list / pair-list" },
  { name = "return_mask", type = argrule.boolean, opt = true, default = false,
    doc = "also return max indices (1-based, C4);NCHW only" },
  { name = "ceil_mode", type = argrule.boolean, opt = true, default = false,
    doc = "ceil output shape (pooling.py:1187)" },
  { name = "dilation", type = PoolLen, opt = true, default = 1,
    doc = "dilation (pooling.py:1188)" },
  { name = "data_format", type = argrule.string, opt = true, default = "NCHW",
    doc = "'NCHW' or 'NHWC' (pooling.py:1189)" },
}(function(x, kernel_size, stride, padding, return_mask, ceil_mode,
          dilation, data_format)
  local cl = pool_channel_last(data_format, 2)
  local ks = pool_to_list(kernel_size, 2)
  local st = ks
  if stride ~= nil then st = pool_to_list(stride, 2) end
  local dl = pool_to_list(dilation, 2)
  local pad, alg = pool_update_padding(padding, 2, cl, ceil_mode)
  if data_format == "NHWC" and return_mask then
    error("When setting return_mask to true, data_format must be set to "
      .. "NCHW in API:max_pool2d", 2)
  end
  local has_dilation = dl[1] ~= 1 or dl[2] ~= 1
  if has_dilation and data_format == "NHWC" then
    error("When dilation != 1, data_format must be set to NCHW in "
      .. "API:max_pool2d", 2)
  end
  if return_mask or has_dilation then
    local o, m = paddle_core.pd_op_max_pool2d_with_index(
      x, ks, st, pad, dl, 0, 0, (ceil_mode and 1 or 0))
    if return_mask then return o, m end
    return o
  end
  return paddle_core.pd_op_pool2d(
    x, ks, st, pad, (ceil_mode and 1 or 0), 1,
    data_format, "max", 0, 0, alg)
end)

-- avg_pool3d{x, kernel_size, stride, padding, ceil_mode, exclusive,
--            divisor_override, data_format} -- pooling.py:452-535
M.avg_pool3d = rule {
  { name = "x", type = Tensor, doc = "5-D [N,C,D,H,W] tensor" },
  { name = "kernel_size", type = PoolLen, doc = "pool window (int or {D,H,W})" },
  { name = "stride", type = PoolLen, opt = true,
    doc = "stride (default kernel_size)" },
  { name = "padding", type = PoolPad, opt = true, default = 0,
    doc = "'SAME'/'VALID' / int / {D,H,W} / 6-list / pair-list" },
  { name = "ceil_mode", type = argrule.boolean, opt = true, default = false,
    doc = "ceil output shape (pooling.py:462)" },
  { name = "exclusive", type = argrule.boolean, opt = true, default = true,
    doc = "exclude padding in avg (pooling.py:463)" },
  { name = "divisor_override", type = argrule.number, opt = true,
    doc = "override division factor (pooling.py:534)" },
  { name = "data_format", type = argrule.string, opt = true, default = "NCDHW",
    doc = "'NCDHW' or 'NDHWC' (pooling.py:465)" },
}(function(x, kernel_size, stride, padding, ceil_mode, exclusive,
          divisor_override, data_format)
  local cl = pool_channel_last(data_format, 3)
  local ks = pool_to_list(kernel_size, 3)
  local st = ks
  if stride ~= nil then st = pool_to_list(stride, 3) end
  local pad, alg = pool_update_padding(padding, 3, cl, ceil_mode)
  local out = paddle_core.pd_op_pool3d(
    x, ks, st, pad, (ceil_mode and 1 or 0), (exclusive and 1 or 0),
    data_format, "avg", 0, 0, alg)
  if divisor_override ~= nil then
    -- pooling.py:534:out * (k0*k1*k2) / divisor_override
    out = paddle_core.pd_op_scale(
      out, ks[1] * ks[2] * ks[3] / divisor_override, 0, 1)
  end
  return out
end)

-- max_pool3d{x, kernel_size, stride, padding, return_mask, ceil_mode,
--            dilation, data_format} -- pooling.py:1369-1535
M.max_pool3d = rule {
  { name = "x", type = Tensor, doc = "5-D [N,C,D,H,W] tensor" },
  { name = "kernel_size", type = PoolLen, doc = "pool window (int or {D,H,W})" },
  { name = "stride", type = PoolLen, opt = true,
    doc = "stride (default kernel_size)" },
  { name = "padding", type = PoolPad, opt = true, default = 0,
    doc = "'SAME'/'VALID' / int / {D,H,W} / 6-list / pair-list" },
  { name = "return_mask", type = argrule.boolean, opt = true, default = false,
    doc = "also return max indices (1-based, C4);NCDHW only" },
  { name = "ceil_mode", type = argrule.boolean, opt = true, default = false,
    doc = "ceil output shape (pooling.py:1379)" },
  { name = "dilation", type = PoolLen, opt = true, default = 1,
    doc = "dilation (pooling.py:1380)" },
  { name = "data_format", type = argrule.string, opt = true, default = "NCDHW",
    doc = "'NCDHW' or 'NDHWC' (pooling.py:1381)" },
}(function(x, kernel_size, stride, padding, return_mask, ceil_mode,
          dilation, data_format)
  local cl = pool_channel_last(data_format, 3)
  local ks = pool_to_list(kernel_size, 3)
  local st = ks
  if stride ~= nil then st = pool_to_list(stride, 3) end
  local dl = pool_to_list(dilation, 3)
  local pad, alg = pool_update_padding(padding, 3, cl, ceil_mode)
  if data_format == "NDHWC" and return_mask then
    error("When setting return_mask to true, data_format must be set to "
      .. "NCDHW in API:max_pool3d", 2)
  end
  local has_dilation = dl[1] ~= 1 or dl[2] ~= 1 or dl[3] ~= 1
  if has_dilation and data_format == "NDHWC" then
    error("When dilation != 1, data_format must be set to NCDHW in "
      .. "API:max_pool3d", 2)
  end
  if return_mask or has_dilation then
    local o, m = paddle_core.pd_op_max_pool3d_with_index(
      x, ks, st, pad, dl, 0, 0, (ceil_mode and 1 or 0))
    if return_mask then return o, m end
    return o
  end
  return paddle_core.pd_op_pool3d(
    x, ks, st, pad, (ceil_mode and 1 or 0), 1,
    data_format, "max", 0, 0, alg)
end)

-- adaptive_avg_pool1d{x, output_size} -- pooling.py:1536-1626
M.adaptive_avg_pool1d = rule {
  { name = "x", type = Tensor, doc = "3-D [N,C,L] tensor (NCL)" },
  { name = "output_size", type = PoolLen, doc = "target L (int or {L})" },
}(function(x, output_size)
  local os = pool_to_list(output_size, 1)
  local ps = { 1, os[1] }
  local x2 = paddle_core.pd_op_unsqueeze(x, { 2 })
  -- pooling.py:1596-1599:pool2d adaptive,EXPLICIT
  local out = paddle_core.pd_op_pool2d(
    x2, ps, { 1, 1 }, { 0, 0 }, 0, 1, "NCHW", "avg", 0, 1, "EXPLICIT")
  return paddle_core.pd_op_squeeze(out, { 2 })
end)

-- adaptive_avg_pool2d{x, output_size, data_format} -- pooling.py:1625-1738
M.adaptive_avg_pool2d = rule {
  { name = "x", type = Tensor, doc = "4-D [N,C,H,W] tensor" },
  { name = "output_size", type = PoolLen, doc = "target {H,W} (int = both)" },
  { name = "data_format", type = argrule.string, opt = true, default = "NCHW",
    doc = "'NCHW' or 'NHWC' (pooling.py:1643)" },
}(function(x, output_size, data_format)
  local cl = pool_channel_last(data_format, 2)
  local os = pool_to_list(output_size, 2)
  return paddle_core.pd_op_pool2d(
    x, os, { 1, 1 }, { 0, 0 }, 0, 1, data_format, "avg", 0, 1, "EXPLICIT")
end)

-- adaptive_avg_pool3d{x, output_size, data_format} -- pooling.py:1763-1898
M.adaptive_avg_pool3d = rule {
  { name = "x", type = Tensor, doc = "5-D [N,C,D,H,W] tensor" },
  { name = "output_size", type = PoolLen, doc = "target {D,H,W} (int = all)" },
  { name = "data_format", type = argrule.string, opt = true, default = "NCDHW",
    doc = "'NCDHW' or 'NDHWC' (pooling.py:1776)" },
}(function(x, output_size, data_format)
  pool_channel_last(data_format, 3)
  local os = pool_to_list(output_size, 3)
  return paddle_core.pd_op_pool3d(
    x, os, { 1, 1, 1 }, { 0, 0, 0 }, 0, 1, data_format, "avg", 0, 1,
    "EXPLICIT")
end)

-- adaptive_max_pool1d{x, output_size, return_mask} -- pooling.py:1899-1990
M.adaptive_max_pool1d = rule {
  { name = "x", type = Tensor, doc = "3-D [N,C,L] tensor (NCL)" },
  { name = "output_size", type = PoolLen, doc = "target L (int or {L})" },
  { name = "return_mask", type = argrule.boolean, opt = true, default = false,
    doc = "also return max indices (1-based, C4)" },
}(function(x, output_size, return_mask)
  local os = pool_to_list(output_size, 1)
  local ps = { 1, os[1] }
  local x2 = paddle_core.pd_op_unsqueeze(x, { 2 })
  local o, m = paddle_core.pd_op_max_pool2d_with_index(
    x2, ps, { 1, 1 }, { 0, 0 }, { 1, 1 }, 0, 1, 0)
  if return_mask then
    return paddle_core.pd_op_squeeze(o, { 2 }),
           paddle_core.pd_op_squeeze(m, { 2 })
  end
  return paddle_core.pd_op_squeeze(o, { 2 })
end)

-- adaptive_max_pool2d{x, output_size, return_mask} -- pooling.py:2004-2060
M.adaptive_max_pool2d = rule {
  { name = "x", type = Tensor, doc = "4-D [N,C,H,W] tensor" },
  { name = "output_size", type = PoolLen, doc = "target {H,W} (int = both)" },
  { name = "return_mask", type = argrule.boolean, opt = true, default = false,
    doc = "also return max indices (1-based, C4)" },
}(function(x, output_size, return_mask)
  local os = pool_to_list(output_size, 2)
  local o, m = paddle_core.pd_op_max_pool2d_with_index(
    x, os, { 1, 1 }, { 0, 0 }, { 1, 1 }, 0, 1, 0)
  if return_mask then return o, m end
  return o
end)

-- adaptive_max_pool3d{x, output_size, return_mask} -- pooling.py:2097-2202
M.adaptive_max_pool3d = rule {
  { name = "x", type = Tensor, doc = "5-D [N,C,D,H,W] tensor" },
  { name = "output_size", type = PoolLen, doc = "target {D,H,W} (int = all)" },
  { name = "return_mask", type = argrule.boolean, opt = true, default = false,
    doc = "also return max indices (1-based, C4)" },
}(function(x, output_size, return_mask)
  local os = pool_to_list(output_size, 3)
  local o, m = paddle_core.pd_op_max_pool3d_with_index(
    x, os, { 1, 1, 1 }, { 0, 0, 0 }, { 1, 1, 1 }, 0, 1, 0)
  if return_mask then return o, m end
  return o
end)

-- ---------------------------------------------------------------------
-- regularisation (common.py): dropout. axis=nil main path calls pd_op_dropout directly;
-- mode semantics 'downscale_in_infer'->'downgrade_in_infer' (common.py:1419).
-- ---------------------------------------------------------------------

-- dropout{x, p, axis, training, inplace, mode}
-- common.py:1234-1431. F.dropout main path (axis=nil):
--   _C_ops.dropout(x, None, p, not training, mode, seed, fix_seed)
--   (common.py:1426-1428). p==0 returns x early; p validated in [0,1] (1400-1407);
-- axis non-nil takes the dropout_nd composite (common.py:1477+), v2 with the batch.
M.dropout = rule {
  { name = "x", type = Tensor, doc = "input (fp16/fp32/fp64)" },
  { name = "p", type = argrule.number, opt = true, default = 0.5,
    doc = "zero-out probability (common.py:1235)" },
  { name = "axis", type = argrule.any, opt = true,
    doc = "dropout_nd axes; nil = element-wise (v2)" },
  { name = "training", type = argrule.boolean, opt = true, default = true,
    doc = "train phase; is_test = not training (common.py:1427)" },
  { name = "inplace", type = argrule.boolean, opt = true, default = false,
    doc = "in-place variant (generator M2)" },
  { name = "mode", type = argrule.string, opt = true,
    default = "upscale_in_train",
    doc = "'upscale_in_train' | 'downscale_in_infer' (common.py:1238)" },
}(function(x, p, axis, training, inplace, mode)
  if inplace then return no_inplace_yet "dropout"() end
  if p == 0 then return x end                       -- common.py:1400
  if p < 0 or p > 1 then
    error(("paddle.nn.functional.dropout: p=%s out of [0,1]")
      :format(tostring(p)), 2)
  end
  if mode ~= "downscale_in_infer" and mode ~= "upscale_in_train" then
    error("paddle.nn.functional.dropout: mode must be "
      .. "'downscale_in_infer' or 'upscale_in_train'", 2)
  end
  if axis ~= nil then
    -- dropout_nd composite (common.py:1473-1520):
    --   training: scale_input = x/(1-p) (upscale) or x; the mask over the axis dim
    --   keeps the original size, other dims are 1; uniform(mask_shape) >= p -> keep_mask;
    --   scale_input * keep_mask
    --   test: downscale -> x*(1-p), else x
    local keep_prob = 1.0 - p
    if not training then
      if mode == "downscale_in_infer" then
        return paddle_core.pd_op_scale(x, keep_prob, 0, 1)
      end
      return x
    end
    if p == 1.0 then
      return paddle_core.pd_op_scale(x, 0.0, 0, 1)  -- common.py:1481
    end
    local scale_input = x
    if mode == "upscale_in_train" then
      scale_input = paddle_core.pd_op_scale(x, 1.0 / keep_prob, 0, 1)
    end
    local input_shape = x:shape()
    local drop_axes = axis
    if type(axis) == "number" then drop_axes = { axis } end
    -- axis 1-based (C4) -> 0-based mask index; negative from the end
    local mask_shape = {}
    for i = 1, #input_shape do mask_shape[i] = 1 end
    for _, a in ipairs(drop_axes) do
      local idx = a
      if idx < 0 then idx = #input_shape + idx + 1 end
      if idx < 1 or idx > #input_shape then
        error(("paddle.nn.functional.dropout: axis %s out of range for "
          .. "%d-D input"):format(tostring(a), #input_shape), 2)
      end
      mask_shape[idx] = input_shape[idx]
    end
    local random_tensor = paddle_core.pd_op_uniform(
      mask_shape, paddle_core.PD_DTYPE_FLOAT32, 0.0, 1.0, 0, x_place(x))
    local p_t = paddle_core.pd_op_full(
      { 1 }, p, paddle_core.PD_DTYPE_FLOAT32, x_place(x))
    local keep_mask = paddle_core.pd_op_greater_equal(random_tensor, p_t)
    -- x.dtype is the canonical name string; the C ABI wants the enum.
    local dt = dtype_mod.to_pd_dtype(x.dtype)
    scale_input = paddle_core.pd_op_cast(scale_input, dt)
    keep_mask = paddle_core.pd_op_cast(keep_mask, dt)
    return paddle_core.pd_op_multiply(scale_input, keep_mask)
  end
  local m = (mode == "downscale_in_infer") and "downgrade_in_infer" or mode
  return paddle_core.pd_op_dropout(x, nil, p, (training and 0 or 1), m, 0, 0)
  -- ops_gen.h:147
end)

-- ---------------------------------------------------------------------
-- normalisation (norm.py): batch_norm, layer_norm. Calls pd_op_batch_norm (6 outputs,
-- take the 1st)/pd_op_layer_norm (single out) directly; scale/bias may be nil (sol optional).
-- normalized_shape is a 1-based axis range (C4, nn-functional.md sec.3), converted to
-- C++ begin_norm_axis (norm.py:419-421 equivalent: start axis - 1).
-- ---------------------------------------------------------------------

-- normalisation/loss share the reduction helper (sum/mean_all/as-is)
local function reduce_out(out, reduction, fname)
  if reduction == "sum" then
    return paddle_core.pd_op_sum(out, {}, paddle_core.PD_DTYPE_UNDEFINED, 0)
  elseif reduction == "mean" then
    return paddle_core.pd_op_mean_all(out)
  elseif reduction == "none" then
    return out
  end
  error(("'reduction' in '%s' should be 'sum', 'mean' or 'none', but "
    .. "received %s"):format(fname, tostring(reduction)), 3)
end

-- batch_norm{x, running_mean, running_var, weight, bias, training,
--            momentum, epsilon, data_format, use_global_stats}
-- norm.py:162-285. is_test = not training; use_global_stats=None ->
-- use_global_stats = not training + trainable_statistics=False, else
-- trainable_statistics = not use_global_stats (norm.py:246-252).
M.batch_norm = rule {
  { name = "x", type = Tensor, doc = "input [N,C,...] (float32/64)" },
  { name = "running_mean", type = Tensor, doc = "running mean (1-D, C)" },
  { name = "running_var", type = Tensor, doc = "running variance (1-D, C)" },
  { name = "weight", type = Tensor, opt = true,
    doc = "scale gamma (1-D, C); nil = identity" },
  { name = "bias", type = Tensor, opt = true,
    doc = "shift beta (1-D, C); nil = zero" },
  { name = "training", type = argrule.boolean, opt = true, default = false,
    doc = "train mode; is_test = not training (norm.py:258)" },
  { name = "momentum", type = argrule.number, opt = true, default = 0.9,
    doc = "running stats momentum (norm.py:256)" },
  { name = "epsilon", type = argrule.number, opt = true, default = 1e-5,
    doc = "variance epsilon (norm.py:257)" },
  { name = "data_format", type = argrule.string, opt = true, default = "NCHW",
    doc = "'NC'/'NCL'/'NCHW'/'NCDHW' -> NCHW; 'NLC'/'NHWC'/'NDHWC' -> NHWC" },
  { name = "use_global_stats", type = argrule.boolean, opt = true,
    doc = "nil: is_test by training (norm.py:246)" },
}(function(x, running_mean, running_var, weight, bias, training, momentum,
          epsilon, data_format, use_global_stats)
  -- norm.py:241: 2nd char C -> NCHW, else NHWC
  local norm_format = "NHWC"
  if string.sub(data_format, 2, 2) == "C" then norm_format = "NCHW" end
  local ugs, trainable
  if use_global_stats == nil then
    ugs = not training
    trainable = false
  else
    ugs = use_global_stats
    trainable = not use_global_stats
  end
  local out = paddle_core.pd_op_batch_norm(
    x, running_mean, running_var, weight, bias, (training and 0 or 1),
    momentum, epsilon, norm_format, (ugs and 1 or 0), (trainable and 1 or 0))
  return out  -- take the 1st of 6 outputs (python also takes only batch_norm_out, norm.py:262)
end)

-- layer_norm{x, normalized_shape, weight, bias, epsilon}
-- norm.py:346-436. normalized_shape = 1-based axis range closed interval (C4,
-- nn-functional.md sec.3: {1,2} normalises the first two dims); begin_norm_axis = start-1,
-- i.e. C++ 0-based start (equivalent to norm.py:421 input_ndim - normalized_ndim
-- counting from the tail; here we compute start from the axis range).
M.layer_norm = rule {
  { name = "x", type = Tensor, doc = "input tensor (bf16/f16/f32/f64)" },
  { name = "normalized_shape", type = argrule.Union { argrule.number,
    argrule.table },
    doc = "1-based axis range closed interval {start,end} or a single-axis int (normalise to the tail)" },
  { name = "weight", type = Tensor, opt = true,
    doc = "per-element gain (norm.py:356); nil = identity" },
  { name = "bias", type = Tensor, opt = true,
    doc = "per-element shift (norm.py:357); nil = zero" },
  { name = "epsilon", type = argrule.number, opt = true, default = 1e-5,
    doc = "variance epsilon (norm.py:358)" },
}(function(x, normalized_shape, weight, bias, epsilon)
  local begin_axis
  if type(normalized_shape) == "number" then
    -- single-axis int mirrors Python (n,): normalized_ndim=1 -> begin = input_ndim - 1
    -- (norm.py:421 begin_norm_axis = input_ndim - normalized_ndim).
    -- cannot use n-1: n is the last-dim size not the axis number (x={2,4} n=4 -> 4-1=3 >= ndim=2
    -- errors begin_norm_axis must be less than dimensions, measured 2026-11-26).
    begin_axis = #x:shape() - 1
  else
    begin_axis = normalized_shape[1] - 1   -- closed-interval start (1-based -> 0-based)
  end
  return paddle_core.pd_op_layer_norm(x, weight, bias, epsilon, begin_axis)
  -- ops_gen.h:281
end)

-- ---------------------------------------------------------------------
-- loss (loss.py, first batch): mse/l1/smooth_l1/bce/bce_with_logits + helpers.
-- composite losses use basic-op chains; singleton ops are bound directly. Non-index labels
-- (continuous target) excepted -- none in this batch has index labels. Reduction three-state shares reduce_out.
-- ---------------------------------------------------------------------

-- mse_loss{input, label, reduction} -- loss.py:1988-2061
-- square(subtract(input,label)); mean -> mean_all, sum -> sum, none -> as-is
M.mse_loss = rule {
  { name = "input", type = Tensor, doc = "prediction (float32/64)" },
  { name = "label", type = Tensor, doc = "target, same shape" },
  { name = "reduction", type = argrule.string, opt = true, default = "mean",
    doc = "'none' | 'mean' | 'sum' (loss.py:2046)" },
}(function(input, label, reduction)
  local d = paddle_core.pd_op_subtract(input, label)
  local sq = paddle_core.pd_op_square(d)
  return reduce_out(sq, reduction, "mse_loss")
end)

-- l1_loss{input, label, reduction} -- loss.py:1436-1514
-- abs(subtract(input,label)); mean -> mean_all, sum -> sum, none -> as-is
M.l1_loss = rule {
  { name = "input", type = Tensor, doc = "prediction (float32/64/int)" },
  { name = "label", type = Tensor, doc = "target, same shape" },
  { name = "reduction", type = argrule.string, opt = true, default = "mean",
    doc = "'none' | 'mean' | 'sum' (loss.py:1508)" },
}(function(input, label, reduction)
  local d = paddle_core.pd_op_subtract(input, label)
  local a = paddle_core.pd_op_abs(d)
  return reduce_out(a, reduction, "l1_loss")
end)

-- smooth_l1_loss{input, label, reduction, delta, is_huber}
-- loss.py:1175-1263: huber_loss(input,label,delta); when is_huber=False
-- out/delta (loss.py:1248), then reduction.
M.smooth_l1_loss = rule {
  { name = "input", type = Tensor, doc = "prediction (float32/64)" },
  { name = "label", type = Tensor, doc = "target, same shape" },
  { name = "reduction", type = argrule.string, opt = true, default = "mean",
    doc = "'none' | 'mean' | 'sum' (loss.py:1251)" },
  { name = "delta", type = argrule.number, opt = true, default = 1.0,
    doc = "huber threshold (loss.py:1186)" },
  { name = "is_huber", type = argrule.boolean, opt = true, default = true,
    doc = "False divides loss by delta (loss.py:1200)" },
}(function(input, label, reduction, delta, is_huber)
  local out = paddle_core.pd_op_huber_loss(input, label, delta)
  if not is_huber then
    -- loss.py:1248:out / delta → scale(out, 1/delta, 0, 1)
    out = paddle_core.pd_op_scale(out, 1.0 / delta, 0, 1)
  end
  return reduce_out(out, reduction, "smooth_l1_loss")
end)

-- binary_cross_entropy{input, label, weight, reduction}
-- loss.py:627-738:bce_loss(input,label) → *weight → reduction
M.binary_cross_entropy = rule {
  { name = "input", type = Tensor,
    doc = "probabilities (sigmoid output), in [0,1]" },
  { name = "label", type = Tensor, doc = "target, same shape, in [0,1]" },
  { name = "weight", type = Tensor, opt = true,
    doc = "per-element rescale (loss.py:646); nil = none" },
  { name = "reduction", type = argrule.string, opt = true, default = "mean",
    doc = "'none' | 'mean' | 'sum' (loss.py:651)" },
}(function(input, label, weight, reduction)
  local out = paddle_core.pd_op_bce_loss(input, label)  -- ops_gen.h:56
  if weight ~= nil then
    out = paddle_core.pd_op_multiply(out, weight)  -- loss.py:710
  end
  return reduce_out(out, reduction, "binary_cross_entropy")
end)

-- binary_cross_entropy_with_logits{logit, label, weight, reduction,
--   pos_weight} -- loss.py:773-960, sigmoid_cross_entropy_with_logits single out
M.binary_cross_entropy_with_logits = rule {
  { name = "logit", type = Tensor, doc = "raw logits (pre-sigmoid)" },
  { name = "label", type = Tensor, doc = "target, same shape, in [0,1]" },
  { name = "weight", type = Tensor, opt = true,
    doc = "per-element rescale (loss.py:819); nil = none" },
  { name = "reduction", type = argrule.string, opt = true, default = "mean",
    doc = "'none' | 'mean' | 'sum' (loss.py:824)" },
  { name = "pos_weight", type = Tensor, opt = true,
    doc = "positive-class weight (loss.py:821); nil = none" },
}(function(logit, label, weight, reduction, pos_weight)
  -- loss.py:916:normalize=False, ignore_index=-100
  local out = paddle_core.pd_op_sigmoid_cross_entropy_with_logits(
    logit, label, pos_weight, 0, -100)  -- ops_gen.h:450
  if weight ~= nil then
    out = paddle_core.pd_op_multiply(out, weight)  -- loss.py:921
  end
  return reduce_out(out, reduction, "binary_cross_entropy_with_logits")
end)

-- ---------------------------------------------------------------------
-- loss continued (loss.py): cross_entropy (hard-label main path). Calls
-- pd_op_cross_entropy_with_softmax directly (2 outputs take loss, sol gen_ops_c.cc:392;
-- the C ABI does pd_idx_minus1 on the label content, ops_c.cc:433). INDEX semantics:
--   the label content 1-based->0-based is done by the C ABI;
--   ignore_index is a label value (1-based, C4), the C ABI passes it through -> positive -1;
--   axis positive -1 (C4), negative unchanged.
-- soft_label / weight / label_smoothing in a later batch (tasks.md remaining list).
-- ---------------------------------------------------------------------

-- cross_entropy{input, label, weight, ignore_index, reduction,
--               soft_label, axis, use_softmax, label_smoothing}
-- loss.py:2902-3453 main path (hard label, use_softmax=true):
--   _, out = _C_ops.cross_entropy_with_softmax(input, label, soft_label,
--     use_softmax, True, ignore_index, axis)(loss.py:3218)
M.cross_entropy = rule {
  { name = "input", type = Tensor, doc = "logits [N..., C] (fp32/64)" },
  { name = "label", type = Tensor, doc = "class ids, 1-based (C4)" },
  { name = "weight", type = Tensor, opt = true,
    doc = "class weights (v2, tasks remaining)" },
  { name = "ignore_index", type = argrule.number, opt = true, default = -100,
    doc = "class id to ignore, 1-based (C4, nn.md sec.3)" },
  { name = "reduction", type = argrule.string, opt = true, default = "mean",
    doc = "'none' | 'mean' | 'sum' (loss.py:2965)" },
  { name = "soft_label", type = argrule.boolean, opt = true, default = false,
    doc = "one-hot target (v2, tasks remaining)" },
  { name = "axis", type = argrule.number, opt = true, default = -1,
    doc = "class axis, 1-based (C4)" },
  { name = "use_softmax", type = argrule.boolean, opt = true, default = true,
    doc = "softmax inside op (loss.py:2910)" },
  { name = "label_smoothing", type = argrule.number, opt = true, default = 0.0,
    doc = "smoothing epsilon (v2, tasks remaining)" },
}(function(input, label, weight, ignore_index, reduction, soft_label,
          axis, use_softmax, label_smoothing)
  if soft_label or weight ~= nil or label_smoothing > 0 then
    error("paddle.nn.functional.cross_entropy: soft_label / weight / "
      .. "label_smoothing land in a later batch -- tracked in tasks.md", 2)
  end
  if reduction ~= "none" and reduction ~= "mean" and reduction ~= "sum" then
    error(("'reduction' in 'cross_entropy' should be 'sum', 'mean' or "
      .. "'none', but received %s"):format(tostring(reduction)), 2)
  end
  -- loss.py:3204-3208:input rank == label rank + 1 → label unsqueeze(axis)
  local idim = #input:shape()
  local ldim = #label:shape()
  local ax = (axis > 0) and (axis - 1) or axis  -- 1-based → 0-based
  if idim - 1 == ldim then
    label = paddle_core.pd_op_unsqueeze(label, { ax })
  end
  local ig = ignore_index
  if ig > 0 then ig = ig - 1 end  -- 1-based -> 0-based, negative unchanged (C4)
  local _, out = paddle_core.pd_op_cross_entropy_with_softmax(
    input, label, 0, (use_softmax and 1 or 0), 1, ig, ax)
  -- gen_ops_c.cc:392 (2 outputs take loss); label content already -1 by the C ABI
  if reduction == "none" then
    if idim - 1 == ldim then
      out = paddle_core.pd_op_squeeze(out, { ax })  -- loss.py:3477
    end
    return out
  elseif reduction == "sum" then
    return paddle_core.pd_op_sum(out, {}, paddle_core.PD_DTYPE_UNDEFINED, 0)
  end
  -- mean: ignore_index<0 (default) -> mean_all; mask counting for >=0 in a later batch
  if ignore_index >= 0 then
    error("paddle.nn.functional.cross_entropy: mean reduction with "
      .. "ignore_index >= 0 needs the mask-count path -- tracked in "
      .. "tasks.md", 2)
  end
  return paddle_core.pd_op_mean_all(out)  -- loss.py:3395
end)

-- ---------------------------------------------------------------------
-- conv2d (conv.py:716). The functional entry besides the nn.Conv2D layer class; metrics SSIM
-- relies on it for the Gaussian-kernel convolution (2026-11-29, GPU/ecosystem line).
-- the output _ops/conv2d.lua has two wrong defaults (padding_algorithm/
-- data_format with embedded quotes "EXPLICIT"), so pass all params explicitly here;
-- the output never sees nil (same discipline as the three header cases in functional.lua).
-- ---------------------------------------------------------------------

local conv_utils = require "paddle.nn._conv_utils"

M.conv2d = rule {
  { name = "x", type = Tensor, doc = "input [N,C,H,W] (conv.py:786)" },
  { name = "weight", type = Tensor,
    doc = "kernel [M, C/groups, kH, kW] (conv.py:787)" },
  { name = "bias", type = Tensor, opt = true, default = nil,
    doc = "optional bias [M] (conv.py:788)" },
  { name = "stride", type = argrule.any, opt = true, default = 1,
    doc = "int or {sH, sW} (conv.py:789)" },
  { name = "padding", type = argrule.any, opt = true, default = 0,
    doc = "int / {pH, pW} / {t,b,l,r} / 'SAME' / 'VALID' (conv.py:790)" },
  { name = "dilation", type = argrule.any, opt = true, default = 1,
    doc = "int or {dH, dW} (conv.py:791)" },
  { name = "groups", type = argrule.number, opt = true, default = 1,
    doc = "grouped conv (conv.py:792)" },
  { name = "data_format", type = argrule.string, opt = true, default = "NCHW",
    doc = "'NCHW' or 'NHWC' (conv.py:793)" },
}(function(x, weight, bias, stride, padding, dilation, groups,
          data_format)
  if data_format ~= "NCHW" and data_format ~= "NHWC" then
    error("paddle.nn.functional.conv2d: data_format must be 'NCHW' or "
      .. "'NHWC', received " .. tostring(data_format), 2)
  end
  local channel_last = data_format == "NHWC"
  local pad, alg = conv_utils.update_padding_nd(padding, channel_last, 2)
  local st = conv_utils.to_list(stride, 2)
  local dl = conv_utils.to_list(dilation, 2)
  -- groups divisibility check (conv.py:856-871)
  local xs, ws = x:shape(), weight:shape()
  local in_ch = channel_last and xs[4] or xs[2]
  if in_ch % groups ~= 0 then
    error(("paddle.nn.functional.conv2d: The channel of input must be "
      .. "divisible by groups, received: the channel of input is %d, "
      .. "the groups is %d"):format(in_ch, groups), 2)
  end
  if ws[1] % groups ~= 0 then
    error(("paddle.nn.functional.conv2d: The number of filters must be "
      .. "divisible by groups, received: the number of filters is %d, "
      .. "the groups is %d"):format(ws[1], groups), 2)
  end
  -- eager path (conv.py:903-908): convolve first, bias via reshape+add
  local out = paddle_core.pd_op_conv2d(x, weight, st, pad, alg, dl,
                                        groups, data_format)
  if bias ~= nil then
    out = conv_utils.add_bias(out, bias, 2, channel_last and 3 or 1)
  end
  return out
end)

-- ---------------------------------------------------------------------
-- pad (common.py:1967). SSIM needs reflect padding (torchmetrics
-- F.pad(mode="reflect")), while conv2d padding only does zero-fill.
--
-- path matches upstream (common.py:2303-2325): "reflect"/"replicate"/
-- "circular" and constant "only on D/H/W axes" all go through pad3d; 3-D/4-D inputs
-- are unsqueezed to 5-D (NCDHW) first, padded to 6, then squeezed back.
-- pad3d paddings order is W,H,D (innermost first), so for 4-D
-- (left,right,top,bottom) just append {0,0}.
--
-- unsupported: constant mode where the pad covers the batch/channel axis (upstream
-- pad_from_left_axis reversal, common.py:2180-2210) -- unused and error-prone,
-- raise a clear error rather than guess.
-- ---------------------------------------------------------------------

local function pad3d_path(x, pad, mode, value, ndim, format)
  local unsqueezed, padded = {}, {}
  if format == "NCDHW" or format == "NCL" or format == "NCHW" then
    if ndim == 4 then
      unsqueezed = { 2 }
      for _, p in ipairs(pad) do padded[#padded + 1] = p end
      padded[#padded + 1] = 0
      padded[#padded + 1] = 0
    else
      -- 3-D (NCL): besides the W axes there are two pseudo axes H=1, D=1
      unsqueezed = { 3, 4 }
      padded = { 0, 0, 0, 0 }
      for _, p in ipairs(pad) do padded[#padded + 1] = p end
    end
  else
    error("paddle.nn.functional.pad: channel-last formats with mode "
      .. tostring(mode) .. " are not supported yet", 3)
  end
  local xs = x
  if #unsqueezed > 0 then xs = paddle_core.pd_op_unsqueeze(x, unsqueezed) end
  local out = paddle_core.pd_op_pad3d(xs, padded, mode, value, "NCDHW")
  if #unsqueezed > 0 then
    out = paddle_core.pd_op_squeeze(out, unsqueezed)
  end
  return out
end

M.pad = rule {
  { name = "x", type = Tensor, doc = "input tensor (common.py:1968)" },
  { name = "pad", type = argrule.List { argrule.number },
    doc = "(left, right[, top, bottom[, front, back]]), innermost first" },
  { name = "mode", type = argrule.string, opt = true, default = "constant",
    doc = "constant / reflect / replicate / circular (common.py:2018)" },
  { name = "value", type = argrule.number, opt = true, default = 0.0,
    doc = "fill value for mode='constant'" },
  { name = "data_format", type = argrule.Optional { argrule.string },
    opt = true, doc = "NCL/NCHW/NCDHW (default by rank)" },
}(function(x, pad, mode, value, data_format)
  local ndim = #x:shape()
  local format = data_format
  if format == nil then
    if ndim == 3 then format = "NCL"
    elseif ndim == 4 then format = "NCHW"
    elseif ndim == 5 then format = "NCDHW"
    else
      error(("paddle.nn.functional.pad: input rank must be 3/4/5, got %d")
        :format(ndim), 2)
    end
  end
  format = string.upper(format)
  local valid = ({ [3] = { "NCL", "NLC" }, [4] = { "NCHW", "NHWC" },
                   [5] = { "NCDHW", "NDHWC" } })[ndim]
  local ok_fmt = false
  for _, f in ipairs(valid or {}) do
    if f == format then ok_fmt = true end
  end
  if not ok_fmt then
    error(("paddle.nn.functional.pad: input tensor dimension is %d, its "
      .. "data format should be one of NCL/NCHW/NCDHW (channel-last "
      .. "pending), got %s"):format(ndim, format), 2)
  end
  if #pad ~= 2 * (ndim - 2) then
    error(("paddle.nn.functional.pad: only the D/H/W form of pad is "
      .. "supported (want %d values for rank %d, got %d); constant "
      .. "padding on batch/channel axes is pending"):format(
      2 * (ndim - 2), ndim, #pad), 2)
  end
  if mode ~= "constant" and mode ~= "reflect" and mode ~= "replicate"
     and mode ~= "circular" then
    error(("paddle.nn.functional.pad: mode must be 'constant', 'reflect', "
      .. "'replicate' or 'circular', received %q"):format(tostring(mode)), 2)
  end
  return pad3d_path(x, pad, mode, value, ndim, format)
end)

return M
