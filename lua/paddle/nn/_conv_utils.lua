-- lua/paddle/nn/_conv_utils.lua -- shared conv-family helpers (conv.py's
-- padding/bias normalisation logic).
--
-- single source (D-series anti-duplication): both nn.functional.conv2d (functional.lua) and
-- nn.Conv1D/2D/3D(+Transpose) (layers/conv.lua) need the same thing --
-- copy Python's _update_padding_nd (conv.py:83-136) padding semantics and
-- bias reshape+add (conv.py:259-262). Previously only conv.lua used it;
-- once functional.lua needed it too, extract into this module to avoid a copy.
--
-- depends only on paddle_core (no require paddle.*), so functional.lua and
-- layers/conv.lua can require it simultaneously without a load cycle.

local paddle_core = require "paddle_core"

local M = {}

-- a Lua port of _update_padding_nd (conv.py:83-136). Returns (padding_list,
-- padding_algorithm). Supports:
--   "SAME" / "VALID"                     -> algorithm string + zero padding
--   number                               -> same value per dim, EXPLICIT
--   {pH, pW}                              → EXPLICIT
--   {t,b,l,r}                            -> collapse to {pH,pW} if symmetric
--   {{t,b},{l,r}}                        -> strip the batch/channel pair (must be all zero)
-- channel_last decides which pair to strip (NHWC: first/last; NCHW/NCL/NCDHW: the first two pairs).
M.update_padding_nd = function(padding, channel_last, ndim)
  if type(padding) == "string" then
    local u = string.upper(padding)
    if u ~= "SAME" and u ~= "VALID" then
      error(("unknown padding %q, only 'SAME'/'VALID'"):format(padding), 3)
    end
    local zeros = {}
    for _ = 1, ndim do zeros[#zeros + 1] = 0 end
    return zeros, u
  end
  if type(padding) == "table" then
        -- pair-list: len == 2 + ndim, first element is a table -> strip batch/channel
    if #padding == 2 + ndim and type(padding[1]) == "table" then
      local flat, keep, skip = {}, {}, {}
      if channel_last then
        for i = 2, 1 + ndim do keep[#keep + 1] = i end
        skip = { 1, 2 + ndim }
      else
        for i = 3, 2 + ndim do keep[#keep + 1] = i end
        skip = { 1, 2 }
      end
      for _, i in ipairs(skip) do
        if padding[i][1] ~= 0 or padding[i][2] ~= 0 then
          error("non-zero padding in batch/channel dimension is "
            .. "not supported", 3)
        end
      end
      for _, i in ipairs(keep) do
        flat[#flat + 1] = padding[i][1]
        flat[#flat + 1] = padding[i][2]
      end
      padding = flat
    end
        -- symmetric collapse: pairwise equal -> take the first of each pair (_is_symmetric_padding)
    if #padding == 2 * ndim and type(padding[1]) == "number" then
      local sym = true
      for i = 1, ndim do
        if padding[i * 2 - 1] ~= padding[i * 2] then sym = false end
      end
      if sym then
        local half = {}
        for i = 1, ndim do half[#half + 1] = padding[i * 2 - 1] end
        padding = half
      end
    end
    if #padding ~= ndim and #padding ~= 2 * ndim then
      error(("invalid padding table (len %d, want %d or %d)")
        :format(#padding, ndim, 2 * ndim), 3)
    end
  else
        -- integer -> same value per dim (convert_to_list(padding, num_dims))
    local lst = {}
    for _ = 1, ndim do lst[#lst + 1] = padding end
    padding = lst
  end
  for _, p in ipairs(padding) do
    if p < 0 then
      error("padding must be >= 0", 3)
    end
  end
  return padding, "EXPLICIT"
end

-- scalar -> a list of ndim same values; a table returned as-is (for stride/dilation)
M.to_list = function(v, ndim)
  if type(v) == "table" then return v end
  local lst = {}
  for _ = 1, ndim do lst[#lst + 1] = v end
  return lst
end

-- reshape bias to [1,-1,1,1] (NCHW family) then add (conv.py:259-262).
-- channel_dim is the 0-based channel axis (set by data_format; NCHW=1, NHWC=3).
M.add_bias = function(out, bias, ndim, channel_dim)
  local new_shape = {}
  for _ = 1, ndim + 2 do new_shape[#new_shape + 1] = 1 end
  new_shape[channel_dim + 1] = -1
  local b = paddle_core.pd_op_reshape(bias, new_shape)
  return paddle_core.pd_op_add(out, b)
end

return M
