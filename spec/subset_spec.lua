-- busted port of tools/smoke/subset_checker_smoke.lua.
-- Subset-checker for script mode (lua/paddle/jit/_subset.lua): supported
-- constructs PASS; each rejected construct FAILS with a line number + hint.
-- Pure Lua (vendored luacheck AST); needs no paddle runtime.

local parser = require "luacheck.parser"
local decoder = require "luacheck.decoder"
local checker = require "paddle.jit._subset"

-- Wrap as a function, then hand the Function NODE to the checker (the
-- scripted fn itself is depth-0 and must not be flagged as a closure).
local function check(src)
  local ast = parser.parse(
    decoder.decode("local _fn = function(x) " .. src .. " end"))
  return checker.check(ast[1][2][1])
end

describe("paddle.jit script subset", function()
  it("accepts every supported construct", function()
    local pass_cases = {
      "local y = x + 1",
      "local z = a < b and c > d",
      "if y > 0 then return y end",
      "if y > 0 then return 1 elseif y < 0 then return -1 else return 0 end",
      "local y = x",
      "local y = x while y > 0 do y = y - 1 end",
      "local y = x for i = 1, 10 do y = y + i end",
      "local y = x for i = 1, 10, 2 do y = y + i end",
      "local t = {1, 2, 3}",
      "local t = {a = 1, b = 2}",
      "return x * 2",
      "local w = f(x)",
      "x = x + 1", -- x is the parameter (local), so a local write -> ok
    }
    for i = 1, #pass_cases do
      local src = pass_cases[i]
      local ok, errs = check(src)
      local first = (type(errs) == "table") and errs[1]
      assert(ok, "expected PASS for '" .. src .. "' but got "
        .. (first and first.msg or tostring(first)))
    end
  end)

  it("rejects each unsupported construct with a line number and hint", function()
    local reject_cases = {
      { "for k, v in pairs(t) do y = k end", "Forin" },
      { "for k in ipairs(t) do y = k end", "Forin" },
      { "goto done", "Goto" },
      { "::done::", "Label" },
      { "local g = function(a) return x + a end", "Closure" },
      { "coroutine.create(f)", "Coroutine" },
      { "setmetatable(t, mt)", "Metatable" },
      { "local t = {a = x}", "DynTable" }, -- dynamic table item (non-constant)
      { "y2 = 5", "GlobalWrite" }, -- y2 is not a local/param
    }
    for i = 1, #reject_cases do
      local src = reject_cases[i][1]
      local want = reject_cases[i][2]
      local ok, errs = check(src)
      assert(not ok, "expected REJECT for '" .. src .. "' but it passed")
      local found = false
      for j = 1, #errs do
        if errs[j].kind == want and errs[j].line and errs[j].hint ~= "" then
          found = true
        end
      end
      assert(found, "expected kind '" .. want .. "' with a line+hint for '"
        .. src .. "'")
    end
  end)

  it("reports the line the bad construct sits on", function()
    -- a 2-line body: the goto is on body line 2 -> the reported line
    -- reflects it (lines are 1-based inside the scripted function)
    local ok, errs = check("\n  goto done")
    assert(not ok, "expected REJECT for goto on line 2")
    assert(errs[1].line == 2,
      "expected line 2 for the goto, got " .. tostring(errs[1].line))
  end)
end)
