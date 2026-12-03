-- busted helper: put the repo lua/ tree (incl. the vendored luacheck AST
-- used by paddle.jit script tooling) on package.path, so specs can
-- require "paddle.*" / "luacheck.*" without the caller exporting LUA_PATH.
-- Also adds ./spec so `require "spec_helper"` resolves from every spec.
package.path = "./spec/?.lua;./lua/?.lua;./lua/?/init.lua;"
  .. "./lua/paddle/_vendor/?.lua;" .. package.path

local M = {}

-- pcall + expect failure whose message contains needle (plain find), the
-- project's established error-assertion shape (tools/smoke convention).
function M.error_containing(fn, needle)
  local ok, err = pcall(fn)
  assert(ok == false, "expected failure, got success")
  assert(
    tostring(err):find(needle, 1, true) ~= nil,
    "expected error containing '" .. needle .. "', got " .. tostring(err)
  )
  return err
end

return M
