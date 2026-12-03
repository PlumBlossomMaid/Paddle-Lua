-- busted port of tools/smoke/printer_roundtrip_smoke.lua.
-- Property: parse(print(parse(src))) is structurally equal to parse(src),
-- ignoring the line/offset/end_offset range fields the parser attaches.
-- Pure Lua (vendored luacheck AST); needs no paddle runtime.

local parser = require "luacheck.parser"
local decoder = require "luacheck.decoder"
local printer = require "paddle.jit._printer"

-- Compare two ASTs ignoring range fields. The printer adds precedence parens
-- the parser later drops (tree shape already encodes precedence), so unwrap
-- Paren nodes first. Number nodes compare by value ("1" == "1.0").
local function deep_eq(a, b, path)
  while type(a) == "table" and a.tag == "Paren" do a = a[1] end
  while type(b) == "table" and b.tag == "Paren" do b = b[1] end
  if type(a) ~= type(b) then
    return false, path .. ": type " .. tostring(type(a)) .. " vs "
      .. tostring(type(b))
  end
  if type(a) ~= "table" then
    if a ~= b then
      return false, path .. ": " .. tostring(a) .. " vs " .. tostring(b)
    end
    return true
  end
  if a.tag ~= b.tag then
    return false, path .. ": tag " .. tostring(a.tag) .. " vs "
      .. tostring(b.tag)
  end
  if a.tag == "Number" then
    local av, bv = tonumber(a[1]), tonumber(b[1])
    if av ~= bv then
      return false, path .. ": number " .. tostring(av) .. " vs " .. tostring(bv)
    end
    return true
  end
  local function keys(t)
    local set = {}
    for k in pairs(t) do
      -- drop range fields (re-derived on re-parse) and `implicit` (linter
      -- metadata the printer legitimately does not carry)
      if k ~= "line" and k ~= "offset" and k ~= "end_offset"
        and k ~= "end_range" and k ~= "implicit" then
        set[k] = true
      end
    end
    return set
  end
  local ak, bk = keys(a), keys(b)
  for k in pairs(ak) do
    if not bk[k] then return false, path .. "[" .. tostring(k) .. "]: missing in 2nd" end
  end
  for k in pairs(bk) do
    if not ak[k] then return false, path .. "[" .. tostring(k) .. "]: missing in 1st" end
  end
  for k in pairs(ak) do
    local ok, why = deep_eq(a[k], b[k], path .. "[" .. tostring(k) .. "]")
    if not ok then return false, why end
  end
  return true
end

local function roundtrip(src)
  local ast1 = parser.parse(decoder.decode(src))
  local printed = printer.print(ast1)
  local ast2 = parser.parse(decoder.decode(printed))
  local ok, why = deep_eq(ast1, ast2, "ast")
  assert(ok, "round-trip failed for '" .. src .. "' -> "
    .. printed:gsub("\n", "\\n") .. " : " .. tostring(why))
end

describe("paddle.jit printer round-trip", function()
  it("round-trips declarations and functions", function()
    local cases = {
      "local x = 1",
      "local a, b = 1, 2",
      "local y = x + 1",
      "local s = 'hello'",
      'local t = "wor\\"ld\\n"',
      "local f = function(x) return x end",
      "local function g(a, b) return a + b end",
      "local function h(...) return select('#', ...) end",
      "local function outer(a) return function(b) return a + b end end",
      "local t = {f = function(x) return x end}",
    }
    for i = 1, #cases do roundtrip(cases[i]) end
  end)

  it("round-trips control flow", function()
    local cases = {
      "if a then return 1 end",
      "if a then return 1 elseif b then return 2 else return 3 end",
      "if a then return 1 elseif b then return 2 end",
      "while a < 10 do a = a + 1 end",
      "for i = 1, 10 do print(i) end",
      "for i = 1, 10, 2 do print(i) end",
      "for i, v in pairs(t) do print(i, v) end",
      "repeat a = a - 1 until a == 0",
      "do local z = 1 end",
    }
    for i = 1, #cases do roundtrip(cases[i]) end
  end)

  it("round-trips tables, calls, indexing and operators", function()
    local cases = {
      "local t = {1, 2, 3}",
      "local t = {a = 1, b = 2}",
      'local t = {["and"] = 1, [1] = 2, x = 3}',
      "local t = {[k] = v}",
      "a.b.c = 1",
      'a["b"] = 1',
      "a[i] = v",
      "f()",
      "f(1, 2)",
      "obj:m(1, 2)",
      "local x = f(1)(2)",
      "local x = (f())()",
      "local x = -a^2",
      "local x = 2^-a",
      "local x = a..b..c",
      "local x = a^b^c",
      "local x = (a + b) * c",
      "local x = a and b or c",
      "local x = not a",
      "local x = #t",
      "local x = ~a",
      "local x = a ~= b",
      "local x = a < b and c > d",
      "return",
      "return 1, 2, 3",
      "local t = {f(1), g(2)}",
      "local x = a[1][2]",
      "local x = t.x.y",
    }
    for i = 1, #cases do roundtrip(cases[i]) end
  end)
end)
