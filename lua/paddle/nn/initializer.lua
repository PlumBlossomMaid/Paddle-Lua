-- lua/paddle/nn/initializer.lua -- paddle.nn.initializer
-- Stage: P9 leftover fill (2026-11-29, GPU/ecosystem long tail). contributed
-- behaviour: layer.lua:594/linear.lua:43 kept noting "initializer objects
-- land with 2.9.3" but they never landed; the default fill was only Constant(0).
--
-- Blueprint (upstream, read line by line):
--   python/paddle/nn/initializer/initializer.py:56 Initializer base class,
--     :154 calculate_gain, :173 _compute_fans
--   normal.py:33 NormalInitializer(gaussian), :346 TruncatedNormalInitializer
--   uniform.py:33 UniformInitializer(uniform_random diag_*)
--   xavier.py:49 XavierNormal / :50 XavierUniform
--     limit = gain*sqrt(6/(fan_in+fan_out)), std = gain*sqrt(2/(fan_in+fan_out))
--   kaiming.py:38 MSRAInitializer(fan mode + nonlinearity gain),
--     :288 KaimingNormal / :343 KaimingUniform
--     std = gain/sqrt(fan_in), uniform limit = sqrt(3)*std
--   constant.py:32 ConstantInitializer(_C_ops.full + share)
--   assign.py:41 NumpyArrayInitializer / :193 Assign(assign_value)
--
-- Lua form (api/nn-initializer.md sec.2.1): an initializer = a callable object,
-- given a parameter tensor it fills IN PLACE. This is exactly Layer:create_parameter's
-- default_initializer protocol (layer.lua:616), so weight_attr works directly.
--
-- randomness always goes through Paddle's own ops (no second RNG):
--   gaussian_inplace / uniform_inplace / truncated_gaussian_random
-- seed=0 = the generator's default stream (same as conv.lua:222;
-- upstream takes program.random_seed when seed==0, i.e. the global seed).
--
-- initialisation always runs under no_grad: gaussian_inplace carries its own backward node
-- (ops.yaml:2564 backward: gaussian_inplace_grad); under has_grad it attaches the node
-- to the autograd graph and a later backward crashes (2026-10-27 MNIST probe proof,
-- same as the layer.lua:622 note).
--
-- SIGNATURE DISCIPLINE (D31): all constructors wrapped with argrule,
--   init.Normal{ mean = 0.0, std = 1.0 }   -- named (contract form)
--   init.Normal(0.0, 1.0)                  -- positional (Python-habit compatible)
-- both normalise to the same parameter set (api/README.md sec.2.1.5).

local argrule = require "argrule"
local rule = require "argrule.rule"
local paddle_core = require "paddle_core"
local dtype_mod = require "paddle.dtype"

local device_mod
local function x_place(x)
  if device_mod == nil then device_mod = require "paddle.device" end
  local kind, idx = x:place_kind_index()
  return device_mod._to_core_place(device_mod.from_kind(kind, idx))
end

-- Shared LuaTensor usertype metatable (same structural test as
-- nn/functional.lua and nn/layer.lua).
local probe = paddle_core.tensor{1}
local TENSOR_MT = getmetatable(probe)
probe = nil
local function is_tensor(v)
  return type(v) == "userdata" and getmetatable(v) == TENSOR_MT
end

local M = {}

-- ---------------------------------------------------------------------
-- calculate_gain (initializer.py:154-206)
-- ---------------------------------------------------------------------

-- upstream recommended_gain table matched item by item (initializer.py:193-206);
-- leaky_relu depends on param, computed separately.
local GAIN = {
  sigmoid = 1,
  linear = 1,
  conv1d = 1,
  conv2d = 1,
  conv3d = 1,
  conv1d_transpose = 1,
  conv_transpose1d = 1,
  conv2d_transpose = 1,
  conv_transpose2d = 1,
  conv3d_transpose = 1,
  conv_transpose3d = 1,
  tanh = 5.0 / 3,
  relu = math.sqrt(2.0),
  selu = 3.0 / 4,
}

M.calculate_gain = rule {
  { name = "nonlinearity", type = argrule.string,
    doc = "activation name (initializer.py:154)" },
  { name = "param", type = argrule.number, opt = true, default = 0.01,
    doc = "negative slope, only used by leaky_relu (initializer.py:204)" },
}(function(nonlinearity, param)
  if nonlinearity == "leaky_relu" then
    return math.sqrt(2.0 / (1 + param * param))
  end
  local g = GAIN[nonlinearity]
  if g == nil then
    error(("paddle.nn.initializer.calculate_gain: nonlinearity function "
      .. "%s is not supported now."):format(nonlinearity), 0)
  end
  return g
end)

-- ---------------------------------------------------------------------
-- base class + callable-object dispatch
-- ---------------------------------------------------------------------

local Initializer = { _name = "Initializer" }
Initializer.__index = Initializer

function Initializer:forward()
  error("paddle.nn.initializer.Initializer:forward: not implemented "
    .. "(use a concrete initializer)", 2)
end

-- each concrete initializer has one class table: instance __index points at it, __call goes to _apply.
-- note Lua 5.1 metamethod lookup is raw get (does not follow the __index chain),
-- so __call must be on the concrete class table directly, not only on the base class.
local function defclass(name)
  local cls = { _name = name }
  cls.__index = cls
  cls.__call = function(self, param)
    if not is_tensor(param) then
      error(("paddle.nn.initializer.%s expects a Tensor parameter, got %s")
        :format(name, type(param)), 2)
    end
    local old = paddle_core.has_grad()
    paddle_core.set_has_grad(false)
    -- each _apply is a closure capturing its own config, taking only (param) -- do not pass self
    local ok, err = pcall(self._apply, param)
    paddle_core.set_has_grad(old)
    if not ok then error(err, 0) end
    return param
  end
  setmetatable(cls, { __index = Initializer })
  return cls
end

M.Initializer = Initializer

-- _compute_fans (initializer.py:173-206): 0-d/1-d/2-d/conv kernel four branches.
local function compute_fans(shape)
  if shape == nil or #shape == 0 then
    return 1, 1
  elseif #shape == 1 then
    return shape[1], shape[1]
  elseif #shape == 2 then
    return shape[1], shape[2]
  end
  -- conv kernel: [out_channels, in_channels, ...filter], upstream shape[2:]
  -- is the receptive field (0-based) -> our shape[3..].
  local receptive = 1
  for i = 3, #shape do receptive = receptive * shape[i] end
  return shape[2] * receptive, shape[1] * receptive
end

local function full_like_param(p, value)
  -- p.dtype is the canonical name string; the C ABI wants the enum.
  return paddle_core.pd_op_full(p:shape(), value,
                                dtype_mod.to_pd_dtype(p.dtype), x_place(p))
end

-- degenerate protection: uniform_random's infermeta requires min < max
-- (phi/infermeta/unary.cc:6297); gaussian's std also cannot be 0.
-- the upstream fan=0 / limit=0 degenerate branches also hit the kernel limit; here we use "constant fill"
-- to reach the same result (all 0) instead of raising a kernel error.
local function fill_const(p, value)
  p:copy_from(full_like_param(p, value))
end

local function fill_uniform(p, lo, hi)
  if hi > lo then
    paddle_core.pd_op_uniform_inplace(p, lo, hi, 0, 0, 0, 1.0)
  else
    fill_const(p, lo)
  end
end

local function fill_gaussian(p, mean, std)
  if std > 0.0 then
    paddle_core.pd_op_gaussian_inplace(p, mean, std, 0)
  else
    fill_const(p, mean)
  end
end

-- ---------------------------------------------------------------------
-- Normal / TruncatedNormal (normal.py:138 / :470)
-- ---------------------------------------------------------------------

local Normal = defclass("Normal")
M.Normal = rule {
  { name = "mean", type = argrule.number, opt = true, default = 0.0,
    doc = "gaussian mean (normal.py:288)" },
  { name = "std", type = argrule.number, opt = true, default = 1.0,
    doc = "gaussian std (normal.py:289)" },
}(function(mean, std)
  local o = setmetatable({ _mean = mean, _std = std }, Normal)
  o._apply = function(p)
    -- normal.py:112 _C_ops.gaussian + share; in-place equivalent
    fill_gaussian(p, mean, std)
  end
  return o
end)

local TruncatedNormal = defclass("TruncatedNormal")
M.TruncatedNormal = rule {
  { name = "mean", type = argrule.number, opt = true, default = 0.0,
    doc = "gaussian mean (normal.py:349)" },
  { name = "std", type = argrule.number, opt = true, default = 1.0,
    doc = "gaussian std (normal.py:350)" },
  { name = "a", type = argrule.number, opt = true, default = -2.0,
    doc = "lower cutoff (normal.py:351)" },
  { name = "b", type = argrule.number, opt = true, default = 2.0,
    doc = "upper cutoff (normal.py:352)" },
}(function(mean, std, a, b)
  local o = setmetatable({ _mean = mean, _std = std, _a = a, _b = b },
    TruncatedNormal)
  o._apply = function(p)
    -- normal.py:186 truncated_gaussian_random; shape/dtype/place follow the param,
    -- then copy back in place (_share_underline_tensor_to equivalent).
    local t = paddle_core.pd_op_truncated_gaussian_random(
      p:shape(), mean, std, 0, a, b, dtype_mod.to_pd_dtype(p.dtype),
      x_place(p))
    p:copy_from(t)
  end
  return o
end)

-- ---------------------------------------------------------------------
-- Uniform (uniform.py:33)
-- ---------------------------------------------------------------------

local Uniform = defclass("Uniform")
M.Uniform = rule {
  { name = "low", type = argrule.number, opt = true, default = -1.0,
    doc = "lower bound (uniform.py:196)" },
  { name = "high", type = argrule.number, opt = true, default = 1.0,
    doc = "upper bound (uniform.py:197)" },
}(function(low, high)
  if high < low then
    error("paddle.nn.initializer.Uniform: high should greater or equal "
      .. "than low", 2)
  end
  local o = setmetatable({ _low = low, _high = high }, Uniform)
  o._apply = function(p)
    -- uniform.py:106 _C_ops.uniform; the in-place variant has diag_* (off by default).
    fill_uniform(p, low, high)
  end
  return o
end)

-- ---------------------------------------------------------------------
-- Xavier (xavier.py:49/50)
-- ---------------------------------------------------------------------

local function xavier_new(uniform, fan_in, fan_out, gain, cls)
  local o = setmetatable({
    _uniform = uniform, _fan_in = fan_in, _fan_out = fan_out, _gain = gain,
  }, cls)
  o._apply = function(p)
    local f_in, f_out = compute_fans(p:shape())
    -- xavier.py:196-198: use the passed fan when given, else infer from shape
    local fi = fan_in
    if fi == nil then fi = f_in end
    local fo = fan_out
    if fo == nil then fo = f_out end
    if uniform then
      local limit = 0.0
      if fi ~= 0 and fo ~= 0 then          -- xavier.py:222 `0 in [fan_in,fan_out]`
        limit = gain * math.sqrt(6.0 / (fi + fo))
      end
      fill_uniform(p, -limit, limit)
    else
      local std = 0.0
      if fi ~= 0 and fo ~= 0 then          -- xavier.py:232
        std = gain * math.sqrt(2.0 / (fi + fo))
      end
      fill_gaussian(p, 0.0, std)
    end
  end
  return o
end

local XavierNormal = defclass("XavierNormal")
M.XavierNormal = rule {
  { name = "fan_in", type = argrule.number, opt = true,
    doc = "explicit fan_in, nil = infer from shape (xavier.py:430)" },
  { name = "fan_out", type = argrule.number, opt = true,
    doc = "explicit fan_out, nil = infer (xavier.py:431)" },
  { name = "gain", type = argrule.number, opt = true, default = 1.0,
    doc = "scaling gain (xavier.py:432)" },
}(function(fan_in, fan_out, gain)
  return xavier_new(false, fan_in, fan_out, gain, XavierNormal)
end)

local XavierUniform = defclass("XavierUniform")
M.XavierUniform = rule {
  { name = "fan_in", type = argrule.number, opt = true,
    doc = "explicit fan_in, nil = infer from shape (xavier.py:430)" },
  { name = "fan_out", type = argrule.number, opt = true,
    doc = "explicit fan_out, nil = infer (xavier.py:431)" },
  { name = "gain", type = argrule.number, opt = true, default = 1.0,
    doc = "scaling gain (xavier.py:432)" },
}(function(fan_in, fan_out, gain)
  return xavier_new(true, fan_in, fan_out, gain, XavierUniform)
end)

-- ---------------------------------------------------------------------
-- Kaiming / MSRA (kaiming.py:38/288/343)
-- ---------------------------------------------------------------------

local function kaiming_new(uniform, fan_in, negative_slope, nonlinearity,
                            mode, cls)
  if mode ~= "fan_in" and mode ~= "fan_out" then
    error("paddle.nn.initializer.KaimingNormal/KaimingUniform: The mode of "
      .. "KaimingNormal/KaimingUniform should be 'fan_in' or 'fan_out', but "
      .. "received " .. tostring(mode) .. ".", 2)   -- kaiming.py:91-94
  end
  if mode == "fan_out" and fan_in ~= nil then
    error("paddle.nn.initializer.KaimingNormal/KaimingUniform: The mode of "
      .. "KaimingNormal/KaimingUniform is 'fan_out', but fan_in is set. "
      .. "Please set fan_in to nil.", 2)           -- kaiming.py:96-99
  end
  local o = setmetatable({
    _uniform = uniform, _fan_in = fan_in,
    _negative_slope = negative_slope, _nonlinearity = nonlinearity,
    _mode = mode,
  }, cls)
  o._apply = function(p)
    local f_in, f_out = compute_fans(p:shape())
    local fi
    if mode == "fan_in" then
      fi = fan_in
      if fi == nil then fi = f_in end             -- kaiming.py:133-134
    else
      fi = f_out                                  -- kaiming.py:135-136
    end
    local gain = M.calculate_gain(nonlinearity, negative_slope)
    local std = gain / math.sqrt(fi)              -- kaiming.py:169/183
    if uniform then
      local limit = math.sqrt(3.0) * std          -- kaiming.py:170
      fill_uniform(p, -limit, limit)
    else
      fill_gaussian(p, 0.0, std)
    end
  end
  return o
end

local KaimingNormal = defclass("KaimingNormal")
M.KaimingNormal = rule {
  { name = "fan_in", type = argrule.number, opt = true,
    doc = "explicit fan_in, nil = infer (kaiming.py:326)" },
  { name = "negative_slope", type = argrule.number, opt = true, default = 0.0,
    doc = "leaky_relu slope (kaiming.py:327)" },
  { name = "nonlinearity", type = argrule.string, opt = true, default = "relu",
    doc = "activation name for the gain table (kaiming.py:328)" },
  { name = "mode", type = argrule.string, opt = true, default = "fan_in",
    doc = "'fan_in' or 'fan_out' (kaiming.py:329)" },
}(function(fan_in, negative_slope, nonlinearity, mode)
  return kaiming_new(false, fan_in, negative_slope, nonlinearity, mode,
    KaimingNormal)
end)

local KaimingUniform = defclass("KaimingUniform")
M.KaimingUniform = rule {
  { name = "fan_in", type = argrule.number, opt = true,
    doc = "explicit fan_in, nil = infer (kaiming.py:381)" },
  { name = "negative_slope", type = argrule.number, opt = true, default = 0.0,
    doc = "leaky_relu slope (kaiming.py:382)" },
  { name = "nonlinearity", type = argrule.string, opt = true, default = "relu",
    doc = "activation name for the gain table (kaiming.py:383)" },
  { name = "mode", type = argrule.string, opt = true, default = "fan_in",
    doc = "'fan_in' or 'fan_out' (kaiming.py:384)" },
}(function(fan_in, negative_slope, nonlinearity, mode)
  return kaiming_new(true, fan_in, negative_slope, nonlinearity, mode,
    KaimingUniform)
end)

-- ---------------------------------------------------------------------
-- Constant (constant.py:117) / Assign (assign.py:193)
-- ---------------------------------------------------------------------

local Constant = defclass("Constant")
M.Constant = rule {
  { name = "value", type = argrule.number, opt = true, default = 0.0,
    doc = "fill value (constant.py:141)" },
}(function(value)
  local o = setmetatable({ _value = value }, Constant)
  o._apply = function(p)
    -- constant.py:96 _C_ops.full + write back to the param
    p:copy_from(full_like_param(p, value))
  end
  return o
end)

local Assign = defclass("Assign")
M.Assign = rule {
  { name = "value", type = argrule.any,
    doc = "number or Tensor (assign.py:274; Insight array pending)" },
}(function(value)
  if type(value) ~= "number" and not is_tensor(value) then
    error("paddle.nn.initializer.Assign: value must be a number or a Tensor "
      .. "(Lua array / Insight array input needs the Insight DLPack bridge, "
      .. "which is not bound yet); got " .. type(value), 2)
  end
  local o = setmetatable({ _value = value }, Assign)
  o._apply = function(p)
    local v = value
    if not is_tensor(v) then
      p:copy_from(full_like_param(p, v))            -- number = constant fill
      return
    end
    if v.dtype ~= p.dtype then
      v = paddle_core.pd_op_cast(v, dtype_mod.to_pd_dtype(p.dtype))  -- assign.py:148
    end
    local vs, ps = v:shape(), p:shape()
    if #vs ~= #ps then
      error("paddle.nn.initializer.Assign: rank mismatch, param "
        .. #ps .. " vs value " .. #vs, 2)
    end
    for i = 1, #ps do
      if vs[i] ~= ps[i] then
        error(("paddle.nn.initializer.Assign: shape mismatch at dim %d, "
          .. "param %d vs value %d"):format(i, ps[i], vs[i]), 2)
      end
    end
    p:copy_from(v)
  end
  return o
end)

return M
