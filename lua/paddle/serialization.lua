-- lua/paddle/serialization.lua -- paddle.save / paddle.load
-- Stage: P7 / M1 (WORKPLAN 2.7). After autograd/scope (same M1 run).
--
-- Design: docs/migration/plan/modules/07-serialization.md + api/inventory.md
-- :439-440. Top-level table-call API:
--   paddle.save{tensor, path}          single tensor -> SaveTensor wire format
--   paddle.load{path}                  single tensor <- LoadTensor
--   state_dict / nested structures     -> lua-pickle (soft dep; M2/P9)
-- The wire format is Paddle's own (D19; T-M0-19 verified versioned,
-- lossless, byte-identical re-save). Lua 5.1 subset (C3).

local paddle_core = require "paddle_core"

local M = {}

-- ---------------------------------------------------------------------
-- argrule contracts (2026-12-04, ③): the top-level save/load are rules
-- too (self-less, the same form top_ops uses). `overwrite` keeps pybind's
-- 0/1 tolerance with Python truthiness (0 is false).
-- ---------------------------------------------------------------------
local argrule = require "argrule"
local rule = require "argrule.rule"

local probe = paddle_core.tensor{ 1 }
local TENSOR_MT = getmetatable(probe)
probe = nil

local function is_tensor(v)
  return type(v) == "userdata" and getmetatable(v) == TENSOR_MT
end

local BoolLike = argrule.Union { argrule.boolean, argrule.number }

local function boolish(v, default)
  if v == nil then return default end
  if type(v) == "number" then return v ~= 0 end
  return v == true
end

-- paddle.save{obj, path, overwrite=true} (or the positional
-- paddle.save(obj, path)) -- obj = a paddle.Tensor | state_dict-ish table
-- (lua-pickle, M2). Single-tensor path: core.save_tensor ->
-- pd_tensor_save -> SaveTensor.
M.save = rule {
  { name = "obj", type = argrule.Union { is_tensor, argrule.table },
    doc = "the tensor to save (state_dict lands with lua-pickle, P9/M2)" },
  { name = "path", type = argrule.string, doc = "destination file path" },
  { name = "overwrite", type = BoolLike, opt = true, default = true,
    doc = "overwrite an existing file" },
}(function(obj, path, overwrite)
  if is_tensor(obj) then
    -- Single tensor: Paddle's own wire format (D19). sol binding defaults
    -- overwrite=true, matching upstream save semantics (io.py:790).
    return paddle_core.save_tensor(obj, path, boolish(overwrite, true))
  end
  -- state_dict / nested structures land here in M2 via lua-pickle
  -- (inventory.md:439); reject loudly now rather than silently corrupting.
  error("paddle.save: only single tensors are supported in M1 "
        .. "(state_dict via lua-pickle lands with P9/M2)", 2)
end)

-- paddle.load{path} -> paddle.Tensor (or the positional paddle.load(path))
-- Single-tensor path: core.load_tensor -> pd_tensor_load -> LoadTensor.
-- pickle files (.pdparams) dispatch to lua-pickle (soft dep; M2).
M.load = rule {
  { name = "path", type = argrule.string, doc = "source file path" },
}(function(path)
  return paddle_core.load_tensor(path)
end)

return M