-- lua/paddle/nn/layers/conv.lua -- paddle.nn Conv layer classes (1D/2D/3D + Transpose)
-- Stage: P9 / M1 (WORKPLAN 2.9.4.2b). Conv2D existed before this batch (2.9.4.1);
-- this batch generalises it into an _ConvNd factory producing 6 classes.
--
-- Upstream blueprint: python/paddle/nn/layer/conv.py
--   _ConvNd.__init__:conv.py:82-254
--   Conv1D:253 / Conv1DTranspose:459 / Conv2D:712 / Conv2DTranspose:917
--   Conv3D:1161 / Conv3DTranspose:1337
--   functional: conv.py:438(conv1d)/958(conv1d_transpose)/
--   1227(conv2d_transpose)/1731(conv3d_transpose)
--   padding three-state parsing: conv.py:83-136 (_update_padding_nd)
--
-- key difference handling:
--   1D conv has no dedicated op -- upstream functional conv1d uses the unsqueeze->conv2d->
--   squeeze chain (conv.py:653-708): weight unsqueeze(-2), x inserts a
--   1-dim per squeeze_axis, stride/dilation prepend 1, padding prepends 0,
--   then calls conv2d with NCHW/NHWC. conv1d_transpose likewise
--   (conv.py:1175-1226, weight unsqueeze(-1), output_padding appends 0).
--   Transpose conv normalises data_format to NCHW/NHWC (conv.py:1913),
--   forward 3D passes NCDHW/NDHWC directly (conv.py:289 branch).
--
-- generated output (calling paddle_core directly):
--   pd_op_conv2d(gen_ops_c.cc:275)/conv2d_transpose(284)/
--   conv3d(302)/conv3d_transpose(311);pd_op_unsqueeze(gen_ops_u.cc:119)
--   /pd_op_squeeze (gen_ops_s.cc:431).

local class = require "pl.class"
local argrule = require "argrule"
local rule = require "argrule.rule"
local paddle_core = require "paddle_core"
local conv_utils = require "paddle.nn._conv_utils"
local Layer = require("paddle.nn.layer").Layer

-- IntOrList: kernel/stride/dilation three-state (int/{a,b}/[a,b])
local IntOrList = argrule.Union { argrule.number, argrule.table }

-- padding normalisation (update_padding_nd) / scalar expansion (to_list) / bias reshape+add
-- all live in paddle.nn._conv_utils (shared by conv.lua and nn.functional.conv2d)

local update_padding_nd = conv_utils.update_padding_nd
local to_list = conv_utils.to_list
local add_bias = conv_utils.add_bias

-- 1D prepend/append helpers (prepend 1 or 0 to stride/dilation/padding)
local function prepend1(v)
  local r = { 1 }
  for _, e in ipairs(v) do r[#r + 1] = e end
  return r
end
local function append1(v)
  local r = {}
  for _, e in ipairs(v) do r[#r + 1] = e end
  r[#r + 1] = 1
  return r
end

-- _ConvNd factory: builds a class per dims (1/2/3) and transposed.
-- constructor params map 1:1 to upstream (conv.py:82-254).
local function build_conv_class(name, dims, transposed)
  local Cls = class(Layer)
  Cls._name = name

  -- the legal data_format for this dim count
  local valid_fmts = { "NCL", "NLC" }
  if dims == 2 then valid_fmts = { "NCHW", "NHWC" } end
  if dims == 3 then valid_fmts = { "NCDHW", "NDHWC" } end

  Cls._init = rule {
    { name = "self", type = Layer },
    { name = "in_channels", type = argrule.number, doc = "input channels" },
    { name = "out_channels", type = argrule.number, doc = "output channels" },
    { name = "kernel_size", type = IntOrList, doc = "kernel (int or list)" },
    { name = "stride", type = IntOrList, opt = true, default = 1 },
    { name = "padding", type = argrule.any, opt = true, default = 0,
      doc = "int / list / 'SAME' / 'VALID' (spatial offset, not an index)" },
    { name = "dilation", type = IntOrList, opt = true, default = 1 },
    { name = "groups", type = argrule.number, opt = true, default = 1 },
    { name = "padding_mode", type = argrule.string, opt = true,
      default = "zeros", doc = "'zeros' only (reflect etc. via the F.pad chain in a later batch)" },
    { name = "weight_attr", type = argrule.any, opt = true,
      doc = "initializer (v2, same as Linear)" },
    { name = "bias_attr", type = argrule.any, opt = true,
      doc = "false = no bias" },
    { name = "data_format", type = argrule.string, opt = true,
      default = valid_fmts[1],
      doc = table.concat(valid_fmts, "/") },
    { name = "output_padding", type = IntOrList, opt = true, default = 0,
      doc = "transpose only; ignored for conv" },
    { name = "bias", type = argrule.boolean, opt = true, default = true,
      doc = "bias=False → bias_attr=false (conv.py:846)" },
    { name = "name", type = argrule.Optional { argrule.string }, opt = true },
  }(function(self, in_channels, out_channels, kernel_size, stride, padding,
            dilation, groups, padding_mode, weight_attr, bias_attr,
            data_format, output_padding, bias, name)
    -- conv.py:146-147
    if padding_mode ~= "zeros" then
      error("paddle.nn." .. name .. ": padding_mode '" .. tostring(
        padding_mode) .. "' lands with the F.pad chain in a later batch", 2)
    end
    local ok_fmt = false
    for _, f in ipairs(valid_fmts) do
      if data_format == f then ok_fmt = true end
    end
    if not ok_fmt then
      error("paddle.nn." .. name .. ": data_format must be one of "
        .. table.concat(valid_fmts, "/"), 2)
    end
    if bias == false then bias_attr = false end
    self:super()
    local ks = to_list(kernel_size, dims)
    local st = to_list(stride, dims)
    local dl = to_list(dilation, dims)
    -- 1D padding parsing happens in forward (inside functional conv1d); the rest at construction
    local pad, alg = {}, "EXPLICIT"
    if dims ~= 1 then
      pad, alg = update_padding_nd(padding,
        (data_format == valid_fmts[2]), dims)
    end
    self._raw_padding = padding
    if in_channels % groups ~= 0 then
      error("paddle.nn." .. name .. ": in_channels must be divisible by "
        .. "groups", 2)
    end
    -- transposed: [in, out//groups, *ks]; else [out, in//groups, *ks]
    local filter_shape
    if transposed then
      filter_shape = { in_channels, math.floor(out_channels / groups) }
    else
      filter_shape = { out_channels, math.floor(in_channels / groups) }
    end
    for _, k in ipairs(ks) do filter_shape[#filter_shape + 1] = k end
    local filter_elem_num = 1
    for _, k in ipairs(ks) do filter_elem_num = filter_elem_num * k end
    filter_elem_num = filter_elem_num * in_channels
    local std = (2.0 / filter_elem_num) ^ 0.5
    self._dtype = paddle_core.PD_DTYPE_FLOAT32
    -- upstream default = Normal(0, sqrt(2/(in*prod(ks)))) (conv.py:64
    -- _get_default_param_initializer); an explicit weight_attr (an initializer
    -- object, 2026-11-29) takes precedence.
    local w_init
    if weight_attr ~= nil then
      w_init = weight_attr
    else
      local std = (2.0 / filter_elem_num) ^ 0.5
      w_init = function(v)
        paddle_core.pd_op_gaussian_inplace(v, 0.0, std, 0)  -- gen_ops_g.cc:71
      end
    end
    self.weight = self:create_parameter{
      shape = filter_shape,
      dtype = self._dtype,
      default_initializer = w_init,
    }
    if bias_attr ~= false then
      self.bias = self:create_parameter{
        shape = { out_channels },
        dtype = self._dtype,
      }
    end
    self._stride = st
    self._paddings = pad
    self._padding_algorithm = alg
    self._dilation = dl
    self._groups = groups
    self._data_format = data_format
    self._channel_dim = (data_format == valid_fmts[2]) and (dims + 1) or 1
    -- 0-based; the NLC/NHWC/NDHWC channel sits last
    self._output_padding = output_padding
    self.name = name
  end)

  Cls.forward = function(self, x, output_size)
    -- each variant's forward is replaced separately at construction below
    return x
  end

  return Cls
end

-- ---------------------------------------------------------------------
-- Conv1D / Conv1DTranspose: the unsqueeze->conv2d->squeeze chain
-- ---------------------------------------------------------------------

local Conv1D = build_conv_class("Conv1D", 1, false)
function Conv1D:forward(x)
  -- functional conv1d (conv.py:438): NCL/NLC, simulated via conv2d
  local ch_last = (self._data_format == "NLC")
  local pad, alg = update_padding_nd(self._raw_padding, ch_last, 1)
  if #pad == 2 then pad = { 0, 0, pad[1], pad[2] }
  elseif #pad == 1 then pad = { 0, pad[1] } end
  local stride = prepend1(self._stride)
  local dilation = prepend1(self._dilation)
  -- weight [M,C,K] → [M,C,1,K];x [N,C,L] → [N,C,1,L](NCL)
  local w = paddle_core.pd_op_unsqueeze(self.weight, { -2 })
  local squeeze_axis = ch_last and -3 or -2
  local x2 = paddle_core.pd_op_unsqueeze(x, { squeeze_axis })
  local df = ch_last and "NHWC" or "NCHW"
  local out = paddle_core.pd_op_conv2d(
    x2, w, stride, pad, alg, dilation, self._groups, df)
  -- * 1D is unsqueezed to 4 dims before calling the 2D op, so add_bias's ndim must
  -- pass 2 (= the ndim after unsqueezing) and the bias reshapes to [1,-1,1,1]. Passing 1 generates
  -- a 3-dim bias: on Conv1D broadcasting happens to pass but the channel dim is misaligned (silently
  -- wrong values); on Conv1DTranspose it is a direct Broadcast dimension mismatch (measured 2026-11-26).
  if self.bias ~= nil then out = add_bias(out, self.bias, 2,
    ch_last and 3 or 1) end
  return paddle_core.pd_op_squeeze(out, { squeeze_axis })
end

local Conv1DTranspose = build_conv_class("Conv1DTranspose", 1, true)
function Conv1DTranspose:forward(x, output_size)
  -- functional conv1d_transpose(conv.py:958)
  local ch_last = (self._data_format == "NLC")
  local pad, alg = update_padding_nd(self._raw_padding, ch_last, 1)
  if #pad == 2 then pad = { pad[1], pad[2], 0, 0 }
  elseif #pad == 1 then pad = { pad[1], 0 } end
  local stride = append1(self._stride)
  local dilation = append1(self._dilation)
  -- pd_op_conv2d_transpose's output_padding slot is a vector<int> (sol2
  -- stack index 5); the number 0 gives "expected table, received number" --
  -- always keep the table form as in Conv2DTranspose (1D uses the 2D op underneath, second dim 0).
  local out_pad
  if self._output_padding ~= 0 then
    local op = to_list(self._output_padding, 1)
    out_pad = { op[1], 0 }
  else
    out_pad = { 0, 0 }
  end
  local out_size = {}
  if output_size ~= nil then
    local os = to_list(output_size, 1)
    out_size = { os[1], 1 }
  end
  -- weight [Cin,Cout,K] → [Cin,Cout,K,1];x [N,C,L] → [N,C,L,1](NCL)
  local w = paddle_core.pd_op_unsqueeze(self.weight, { -1 })
  local squeeze_axis = ch_last and -2 or -1
  local x2 = paddle_core.pd_op_unsqueeze(x, { squeeze_axis })
  local df = ch_last and "NHWC" or "NCHW"
  local out = paddle_core.pd_op_conv2d_transpose(
    x2, w, stride, pad, out_pad, out_size, alg, self._groups, dilation, df)
  -- * 1D is unsqueezed to 4 dims before calling the 2D op, so add_bias's ndim must
  -- pass 2 (= the ndim after unsqueezing) and the bias reshapes to [1,-1,1,1]. Passing 1 generates
  -- a 3-dim bias: on Conv1D broadcasting happens to pass but the channel dim is misaligned (silently
  -- wrong values); on Conv1DTranspose it is a direct Broadcast dimension mismatch (measured 2026-11-26).
  if self.bias ~= nil then out = add_bias(out, self.bias, 2,
    ch_last and 3 or 1) end
  return paddle_core.pd_op_squeeze(out, { squeeze_axis })
end

-- ---------------------------------------------------------------------
-- Conv2D (already existed in 2.9.4.1, migrated here to the class-table export)
-- ---------------------------------------------------------------------

local Conv2D = build_conv_class("Conv2D", 2, false)
function Conv2D:forward(x)
  local out = paddle_core.pd_op_conv2d(
    x, self.weight, self._stride, self._paddings,
    self._padding_algorithm, self._dilation, self._groups,
    self._data_format)  -- ops_gen.h:100
  if self.bias ~= nil then
    out = add_bias(out, self.bias, 2, self._channel_dim)
  end
  return out
end

local Conv2DTranspose = build_conv_class("Conv2DTranspose", 2, true)
function Conv2DTranspose:forward(x, output_size)
  -- functional conv2d_transpose(conv.py:1227)
  local ch_last = (self._data_format == "NHWC")
  local pad, alg = update_padding_nd(self._raw_padding, ch_last, 2)
  local stride = to_list(self._stride, 2)
  local dilation = to_list(self._dilation, 2)
  local out_pad = {}
  if self._output_padding ~= 0 then
    out_pad = to_list(self._output_padding, 2)
  end
  local out_size = {}
  if output_size ~= nil then out_size = to_list(output_size, 2) end
  local out = paddle_core.pd_op_conv2d_transpose(
    x, self.weight, stride, pad, out_pad, out_size, alg, self._groups,
    dilation, self._data_format)
  if self.bias ~= nil then
    out = add_bias(out, self.bias, 2, self._channel_dim)
  end
  return out
end

-- ---------------------------------------------------------------------
-- Conv3D / Conv3DTranspose: call pd_op_conv3d(_transpose) directly
-- ---------------------------------------------------------------------

local Conv3D = build_conv_class("Conv3D", 3, false)
function Conv3D:forward(x)
  local out = paddle_core.pd_op_conv3d(
    x, self.weight, self._stride, self._paddings,
    self._padding_algorithm, self._groups, self._dilation,
    self._data_format)  -- gen_ops_c.cc:302 (NCDHW/NDHWC passed as-is)
  if self.bias ~= nil then
    out = add_bias(out, self.bias, 3, self._channel_dim)
  end
  return out
end

local Conv3DTranspose = build_conv_class("Conv3DTranspose", 3, true)
function Conv3DTranspose:forward(x, output_size)
  -- functional conv3d_transpose (conv.py:1731); data_format normalised to
  -- NCHW/NHWC for the op (conv.py:1913)
  local ch_last = (self._data_format == "NDHWC")
  local pad, alg = update_padding_nd(self._raw_padding, ch_last, 3)
  local stride = to_list(self._stride, 3)
  local dilation = to_list(self._dilation, 3)
  local out_pad = {}
  if self._output_padding ~= 0 then
    out_pad = to_list(self._output_padding, 3)
  end
  local out_size = {}
  if output_size ~= nil then out_size = to_list(output_size, 3) end
  local df = ch_last and "NHWC" or "NCHW"
  local out = paddle_core.pd_op_conv3d_transpose(
    x, self.weight, stride, pad, out_pad, out_size, alg, self._groups,
    dilation, df)
  if self.bias ~= nil then
    out = add_bias(out, self.bias, 3, ch_last and 4 or 1)
  end
  return out
end

return {
  Conv1D = Conv1D,
  Conv1DTranspose = Conv1DTranspose,
  Conv2D = Conv2D,
  Conv2DTranspose = Conv2DTranspose,
  Conv3D = Conv3D,
  Conv3DTranspose = Conv3DTranspose,
}