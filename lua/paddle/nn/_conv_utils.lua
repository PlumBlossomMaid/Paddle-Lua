-- lua/paddle/nn/_conv_utils.lua -- conv 家族共享 helper(conv.py 的
-- padding/bias 归一化逻辑)。
--
-- 单一来源(D 系列反复制):`nn.functional.conv2d`(functional.lua)与
-- `nn.Conv1D/2D/3D(+Transpose)`(layers/conv.lua)都要做同一件事 ——
-- 把 Python 侧 `_update_padding_nd`(conv.py:83-136)的 padding 语义与
-- bias 的 reshape+add(conv.py:259-262)照抄过来。以前只有 conv.lua 用,
-- functional.lua 需要它后抽出成本模块,避免复制一份。
--
-- 只依赖 paddle_core(不 require paddle.*),所以 functional.lua 与
-- layers/conv.lua 同时 require 也不会引出加载环。

local paddle_core = require "paddle_core"

local M = {}

-- _update_padding_nd(conv.py:83-136)的 Lua 版。返回 (padding_list,
-- padding_algorithm)。支持:
--   "SAME" / "VALID"                     → 算法字符串 + 零 padding
--   number                                → 每维同值,EXPLICIT
--   {pH, pW}                              → EXPLICIT
--   {t,b,l,r}                             → 对称则折叠成 {pH,pW}
--   {{t,b},{l,r}}                         → 剔除 batch/channel 对(必须全零)
-- channel_last 决定"剔哪一对"(NHWC: 首尾;NCHW/NCL/NCDHW: 前两对)。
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
    -- pair-list: len == 2 + ndim,首元素是表 → 剔除 batch/channel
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
    -- 对称折叠:成对相等 → 取每对第 1 个(_is_symmetric_padding)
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
    -- 整数 → 每维同值(convert_to_list(padding, num_dims))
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

-- 标量 → ndim 个同值的列表;表原样返回(stride/dilation 用)
M.to_list = function(v, ndim)
  if type(v) == "table" then return v end
  local lst = {}
  for _ = 1, ndim do lst[#lst + 1] = v end
  return lst
end

-- reshape bias 成 [1,-1,1,1](NCHW 系)后 add(conv.py:259-262)。
-- channel_dim 是 **0-based** 通道轴(由 data_format 决定;NCHW=1,NHWC=3)。
M.add_bias = function(out, bias, ndim, channel_dim)
  local new_shape = {}
  for _ = 1, ndim + 2 do new_shape[#new_shape + 1] = 1 end
  new_shape[channel_dim + 1] = -1
  local b = paddle_core.pd_op_reshape(bias, new_shape)
  return paddle_core.pd_op_add(out, b)
end

return M
