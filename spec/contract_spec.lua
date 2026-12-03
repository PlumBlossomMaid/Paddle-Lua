-- busted port of tools/smoke/contract_smoke.lua.
-- Source-contract for script mode (lua/paddle/jit/_contract.lua):
-- extract -> line-aligned re-load -> string.dump byte-compare
-- (plan/modules/18-script.md sec.2.3). Pure Lua; needs no paddle runtime.

local contract = require "paddle.jit._contract"

describe("paddle.jit source contract", function()
  it("verifies multi-line anonymous functions assigned to a local", function()
    local probe_self = function(a, b)
      local s = a + b
      if s > 0 then
        return s
      end
      return -s
    end
    local ok, why = contract.verify(probe_self)
    assert(ok, "expected match: " .. tostring(why))
  end)

  it("verifies one-liners, varargs and local-function statements", function()
    local one_line = function(x) return x * 2 end
    local ok, why = contract.verify(one_line)
    assert(ok, "one-liner: " .. tostring(why))

    local varargs = function(...)
      return select("#", ...)
    end
    ok, why = contract.verify(varargs)
    assert(ok, "vararg: " .. tostring(why))

    local function helper_fn(a, b)
      return a * b + 1
    end
    ok, why = contract.verify(helper_fn)
    assert(ok, "local function (non-recursive helper): " .. tostring(why))
  end)

  it("verifies control-flow heavy bodies", function()
    local deep = function(t)
      local acc = 0
      for i = 1, #t do
        if t[i] > 0 then
          acc = acc + t[i]
        else
          acc = acc - t[i]
        end
      end
      return acc
    end
    local ok, why = contract.verify(deep)
    assert(ok, "control-flow heavy: " .. tostring(why))
  end)

  it("rejects a function defined from a string chunk (no file source)", function()
    local from_string = (loadstring or load)(
      "local x = 1 return function(y) return x + y end")()
    -- verify does not raise on a bad function: it returns false + reason
    local ok, why = contract.verify(from_string)
    assert(not ok, "expected rejection, got success")
    assert(tostring(why):find("no source file", 1, true) ~= nil,
      "reason should mention the missing source file, got " .. tostring(why))
  end)
end)
