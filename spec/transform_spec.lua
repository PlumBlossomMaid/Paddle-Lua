-- busted port of tools/smoke/transform_expand_smoke.lua.
-- The EXPAND half of the script-mode control-flow transform
-- (lua/paddle/jit/_transform.lua): a numeric `for` with constant bounds is
-- unrolled, constant conditions fold, and the transformed function stays
-- semantically identical to the original. Pure Lua (vendored luacheck AST);
-- needs no paddle runtime.

local parser = require "luacheck.parser"
local decoder = require "luacheck.decoder"
local printer = require "paddle.jit._printer"
local transform = require "paddle.jit._transform"

-- 5.1: loadstring(str); 5.2+: load(str)
local load_chunk = loadstring or load

-- Build a callable from a body: return function(x) BODY end, transformed.
-- Returns the loaded function, the transform report, and the printed source.
local function build(body_src)
  local src = "return function(x)\n" .. body_src .. "\nend"
  local ast = parser.parse(decoder.decode(src))
  local func_node = ast[1][1]      -- Return's value = the Function node
  local _, report = transform.transform(func_node)
  local printed = printer.print(ast)
  local loader = assert(load_chunk(printed, "=transformed"))
  return loader(), report, printed
end

local CASES = {
  { name = "sum i=1,5",
    body = "local acc = 0\nfor i = 1, 5 do\n  acc = acc + i * x\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 5 do
        acc = acc + i * x
      end
      return acc
    end },
  { name = "reverse step for i=5,1,-1",
    body = "local acc = 0\nfor i = 5, 1, -1 do\n  acc = acc + i\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 5, 1, -1 do
        acc = acc + i
      end
      return acc
    end },
  { name = "zero-trip for i=5,1 (no step)",
    body = "local acc = 0\nfor i = 5, 1 do\n  acc = acc + 1\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 5, 1 do
        acc = acc + 1
      end
      return acc
    end },
  { name = "nested constant loops",
    body = "local acc = 0\nfor i = 1, 3 do\n  for j = 1, 2 do\n    acc = acc + i * j\n  end\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 3 do
        for j = 1, 2 do
          acc = acc + i * j
        end
      end
      return acc
    end },
  { name = "step 2 for i=1,9,2",
    body = "local acc = 0\nfor i = 1, 9, 2 do\n  acc = acc + i\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 9, 2 do
        acc = acc + i
      end
      return acc
    end },
  { name = "folded add bound for i=1, 2+3",
    body = "local acc = 0\nfor i = 1, 2 + 3 do\n  acc = acc + i * x\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 2 + 3 do
        acc = acc + i * x
      end
      return acc
    end },
  { name = "folded step for i=1,10,1+1",
    body = "local acc = 0\nfor i = 1, 10, 1 + 1 do\n  acc = acc + i\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 10, 1 + 1 do
        acc = acc + i
      end
      return acc
    end },
  { name = "body break keeps the for loop",
    body = "local acc = 0\nfor i = 1, 5 do\n  if i > 2 then\n    break\n  end\n  acc = acc + i\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 5 do
        if i > 2 then
          break
        end
        acc = acc + i
      end
      return acc
    end },
  { name = "outer expand + inner break preserved",
    body = "local acc = 0\nfor i = 1, 2 do\n  for j = 1, 5 do\n    if j > 3 then\n      break\n    end\n    acc = acc + i * j\n  end\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 2 do
        for j = 1, 5 do
          if j > 3 then
            break
          end
          acc = acc + i * j
        end
      end
      return acc
    end },
  { name = "constant-true if resolves (1 < 2)",
    body = "if 1 < 2 then\n  return x * 10\nend\nreturn -1",
    f = function(x)
      if 1 < 2 then
        return x * 10
      end
      return -1
    end },
  { name = "constant-false if falls to else (1 > 2)",
    body = "if 1 > 2 then\n  return x\nelse\n  return x * 7\nend",
    f = function(x)
      if 1 > 2 then
        return x
      else
        return x * 7
      end
    end },
  { name = "constant-false if + elseif constant-true",
    body = "if 1 > 2 then\n  return x\nelseif 3 > 2 then\n  return x + 1\nend\nreturn -1",
    f = function(x)
      if 1 > 2 then
        return x
      elseif 3 > 2 then
        return x + 1
      end
      return -1
    end },
  { name = "dead while false eliminated",
    body = "local acc = x\nwhile false do\n  acc = acc + 999\nend\nreturn acc",
    f = function(x)
      local acc = x
      while false do
        acc = acc + 999
      end
      return acc
    end },
  { name = "repeat until true runs once",
    body = "local acc = 0\nrepeat\n  acc = acc + 1\nuntil true\nreturn acc",
    f = function(x)
      local acc = 0
      repeat
        acc = acc + 1
      until true
      return acc
    end },
  { name = "repeat until constant-true expr (1 == 1)",
    body = "local acc = 0\nrepeat\n  acc = acc + x\nuntil 1 == 1\nreturn acc",
    f = function(x)
      local acc = 0
      repeat
        acc = acc + x
      until 1 == 1
      return acc
    end },
  { name = "repeat until runtime cond kept",
    body = "local acc = 0\nrepeat\n  acc = acc + 1\nuntil acc >= 3\nreturn acc",
    f = function(x)
      local acc = 0
      repeat
        acc = acc + 1
      until acc >= 3
      return acc
    end },
  { name = "repeat until true with own break kept",
    body = "local acc = 0\nrepeat\n  acc = acc + 1\n  if acc >= 2 then\n    break\n  end\nuntil true\nreturn acc",
    f = function(x)
      local acc = 0
      repeat
        acc = acc + 1
        if acc >= 2 then
          break
        end
      until true
      return acc
    end },
  { name = "repeat until true folds body with nested constant for",
    body = "local acc = 0\nrepeat\n  for i = 1, 3 do\n    acc = acc + i\n  end\nuntil true\nreturn acc",
    f = function(x)
      local acc = 0
      repeat
        for i = 1, 3 do
          acc = acc + i
        end
      until true
      return acc
    end },
  -- ---- systematic semantic-equivalence matrix: nested constant
  -- for/if/repeat combinations, all compared on {0, 1, 2, -3, 0.5}.
  { name = "matrix: for + constant-if inside",
    body = "local acc = 0\nfor i = 1, 4 do\n  if 1 < 2 then\n    acc = acc + i\n  end\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 4 do
        if 1 < 2 then
          acc = acc + i
        end
      end
      return acc
    end },
  { name = "matrix: constant-if guarding a for",
    body = "local acc = 0\nif 2 > 1 then\n  for i = 1, 3 do\n    acc = acc + i\n  end\nend\nreturn acc",
    f = function(x)
      local acc = 0
      if 2 > 1 then
        for i = 1, 3 do
          acc = acc + i
        end
      end
      return acc
    end },
  { name = "matrix: dead constant-if branch dropped",
    body = "local acc = 0\nif 1 > 2 then\n  for i = 1, 3 do\n    acc = acc + 999\n  end\nend\nreturn acc",
    f = function(x)
      local acc = 0
      if 1 > 2 then
        for i = 1, 3 do
          acc = acc + 999
        end
      end
      return acc
    end },
  { name = "matrix: three-level nested for",
    body = "local acc = 0\nfor i = 1, 2 do\n  for j = 1, 2 do\n    for k = 1, 2 do\n      acc = acc + 1\n    end\n  end\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 2 do
        for j = 1, 2 do
          for k = 1, 2 do
            acc = acc + 1
          end
        end
      end
      return acc
    end },
  { name = "matrix: repeat inside for",
    body = "local acc = 0\nfor i = 1, 3 do\n  repeat\n    acc = acc + i\n  until true\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 1, 3 do
        repeat
          acc = acc + i
        until true
      end
      return acc
    end },
  { name = "matrix: while-false containing for (dead)",
    body = "local acc = 0\nwhile false do\n  for i = 1, 3 do\n    acc = acc + 1\n  end\nend\nreturn acc",
    f = function(x)
      local acc = 0
      while false do
        for i = 1, 3 do
          acc = acc + 1
        end
      end
      return acc
    end },
  { name = "matrix: constant elseif chain",
    body = "local acc = 0\nif 1 > 2 then\n  acc = acc + 1\nelseif 2 > 1 then\n  acc = acc + 2\nelse\n  acc = acc + 3\nend\nreturn acc",
    f = function(x)
      local acc = 0
      if 1 > 2 then
        acc = acc + 1
      elseif 2 > 1 then
        acc = acc + 2
      else
        acc = acc + 3
      end
      return acc
    end },
  { name = "matrix: not/and/or constant conds",
    body = "local acc = 0\nif not (1 > 2) then\n  acc = acc + 5\nend\nif 1 < 2 and 2 < 3 then\n  acc = acc + 7\nend\nif false or (3 > 2) then\n  acc = acc + 11\nend\nreturn acc",
    f = function(x)
      local acc = 0
      if not (1 > 2) then
        acc = acc + 5
      end
      if 1 < 2 and 2 < 3 then
        acc = acc + 7
      end
      if false or (3 > 2) then
        acc = acc + 11
      end
      return acc
    end },
  { name = "matrix: folded bounds + step (2-1, 2*3, 4/2)",
    body = "local acc = 0\nfor i = 2 - 1, 2 * 3, 4 / 2 do\n  acc = acc + i\nend\nreturn acc",
    f = function(x)
      local acc = 0
      for i = 2 - 1, 2 * 3, 4 / 2 do
        acc = acc + i
      end
      return acc
    end },
}

describe("paddle.jit transform (expand half)", function()
  it("expands each case and stays semantically equal on sample inputs", function()
    for i = 1, #CASES do
      local c = CASES[i]
      local f2 = build(c.body)
      for _, x in ipairs({ 0, 1, 2, -3, 0.5 }) do
        local a, b = c.f(x), f2(x)
        assert(a == b, c.name .. " x=" .. tostring(x) .. ": orig="
          .. tostring(a) .. " transformed=" .. tostring(b))
      end
    end
  end)

  it("reports the expanded trip count (sum i=1,5 -> 5 trips)", function()
    local _, report = build(
      "local acc = 0\nfor i = 1, 5 do\n  acc = acc + i * x\nend\nreturn acc")
    assert(#report.expanded == 1, "expected 1 expansion, got "
      .. #report.expanded)
    assert(report.expanded[1].trips == 5, "expected 5 trips, got "
      .. tostring(report.expanded[1].trips))
  end)

  it("expands a constant-folded bound (for i = 1, 2+3 -> 5 trips)", function()
    local _, rfold = build(
      "local acc = 0\nfor i = 1, 2 + 3 do\n  acc = acc + i\nend\nreturn acc")
    assert(#rfold.expanded == 1 and rfold.expanded[1].trips == 5,
      "expected folded 2+3 -> 5 trips")
  end)

  it("skips a non-constant bound and leaves the for loop", function()
    local _, rep = build(
      "local acc = 0\nlocal n = x\nfor i = 1, n do\n  acc = acc + i\nend\nreturn acc")
    assert(#rep.skipped >= 1, "expected the loop to be skipped")
    assert(rep.skipped[1].why:find("non-constant", 1, true) ~= nil,
      "skip reason should mention non-constant, got "
      .. tostring(rep.skipped[1].why))
  end)

  it("skips a body that assigns the loop variable", function()
    local _, rep = build(
      "local acc = 0\nfor i = 1, 5 do\n  i = i + 1\n  acc = acc + i\nend\nreturn acc")
    assert(#rep.skipped >= 1, "expected the loop to be skipped")
    assert(rep.skipped[1].why:find("assigns the loop variable", 1, true) ~= nil,
      "skip reason should mention the loop-variable assignment")
  end)

  it("records an eliminated constant if", function()
    local _, relim = build("if 1 < 2 then\n  return x\nend\nreturn -1")
    assert(#relim.eliminated >= 1, "expected 1 elimination")
  end)

  it("skips a break-containing body (unrolling would lose its loop)", function()
    local _, rbrk = build(
      "local acc = 0\nfor i = 1, 5 do\n  if i > 2 then\n    break\n  end\n  acc = acc + i\nend\nreturn acc")
    assert(#rbrk.expanded == 0, "a break body must not be unrolled")
    assert(#rbrk.skipped >= 1
      and rbrk.skipped[1].why:find("break", 1, true) ~= nil,
      "skip reason should mention break")
  end)

  it("eliminates a constant-true repeat and leaves no repeat behind", function()
    local _, rrep, prep = build(
      "local acc = 0\nrepeat\n  acc = acc + 1\nuntil true\nreturn acc")
    assert(#rrep.eliminated >= 1, "expected the repeat to be eliminated")
    assert(rrep.eliminated[1].what:find("repeat", 1, true) ~= nil,
      "elimination should record a repeat")
    assert(prep:find("repeat", 1, true) == nil,
      "no repeat should remain: " .. prep:gsub("\n", "\\n"))
  end)

  it("keeps a constant-false repeat (a real infinite loop)", function()
    local _, rrep, prep = build(
      "local acc = 0\nrepeat\n  acc = acc + 1\nuntil 1 > 2\nreturn acc")
    assert(#rrep.eliminated == 0, "must not fold an infinite loop")
    assert(prep:find("repeat", 1, true) ~= nil, "the repeat must remain")
  end)

  it("keeps a runtime-cond repeat (needs a while_loop operator)", function()
    local _, rrep, prep = build(
      "local acc = 0\nrepeat\n  acc = acc + 1\nuntil acc >= 3\nreturn acc")
    assert(#rrep.eliminated == 0, "must not fold a runtime condition")
    assert(prep:find("repeat", 1, true) ~= nil, "the repeat must remain")
  end)

  it("leaves no for behind after a full expand (straight-line body)", function()
    local printed = select(3, build(
      "local acc = 0\nfor i = 1, 3 do\n  acc = acc + i\nend\nreturn acc"))
    assert(printed:find("for ", 1, true) == nil,
      "no for should remain: " .. printed:gsub("\n", "\\n"))
  end)
end)
