-- Control-flow transform smoke for script mode (lua/paddle/jit/_transform.lua).
-- Verifies the EXPAND half: a numeric `for` with constant bounds is unrolled,
-- and the unrolled function is semantically identical to the original.
-- Run from E:\code\paddle-lua via luajit.

package.path = "lua/?.lua;lua/paddle/_vendor/?.lua;" .. package.path
local parser = require "luacheck.parser"
local decoder = require "luacheck.decoder"
local printer = require "paddle.jit._printer"
local transform = require "paddle.jit._transform"

local npass, nfail = 0, 0

local function ok(name, cond, detail)
   if cond then
      npass = npass + 1
   else
      nfail = nfail + 1
      print("FAIL " .. name .. (detail and (": " .. tostring(detail)) or ""))
   end
end

-- Build a callable from a body: return function(x) BODY end, transformed.
local function build(body_src)
   local src = "return function(x)\n" .. body_src .. "\nend"
   local ast = parser.parse(decoder.decode(src))
   local func_node = ast[1][1] -- Return's value = the Function node
   local _, report = transform.transform(func_node)
   local printed = printer.print(ast)
   local loader = assert(load(printed, "=transformed"))
   local f = loader()
   return f, report, printed
end

-- (1) constant-trip numeric for expands and stays semantically equal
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
   -- ---- systematic semantic-equivalence matrix (loop task #2): nested
   -- constant for/if/repeat combinations, every kind against every other
   -- kind, all compared on {0, 1, 2, -3, 0.5} like the cases above.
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

for i = 1, #CASES do
   local c = CASES[i]
   local f2, report = build(c.body)
   local good = true
   local detail
   for _, x in ipairs({ 0, 1, 2, -3, 0.5 }) do
      local a = c.f(x)
      local b = f2(x)
      if a ~= b then
         good = false
         detail = ("x=%s: orig=%s transformed=%s"):format(tostring(x), tostring(a), tostring(b))
         break
      end
   end
   ok(c.name .. " semantic", good, detail)
end

-- (2) report: the sum case expanded 5 trips
local _, report = build("local acc = 0\nfor i = 1, 5 do\n  acc = acc + i * x\nend\nreturn acc")
ok("expanded 5 trips", #report.expanded == 1 and report.expanded[1].trips == 5,
   tostring(#report.expanded) .. " expanded, trips="
   .. tostring(report.expanded[1] and report.expanded[1].trips))

-- (2b) constant-folded bound is expandable too: `for i = 1, 2 + 3` -> 5 trips
local _, rfold = build("local acc = 0\nfor i = 1, 2 + 3 do\n  acc = acc + i\nend\nreturn acc")
ok("folded bound 2+3 expands 5 trips", #rfold.expanded == 1 and rfold.expanded[1].trips == 5,
   tostring(#rfold.expanded) .. " expanded, trips="
   .. tostring(rfold.expanded[1] and rfold.expanded[1].trips))

-- (3) non-constant bound is SKIPPED (reported), left as a for loop
local _, rep2 = build("local acc = 0\nlocal n = x\nfor i = 1, n do\n  acc = acc + i\nend\nreturn acc")
ok("non-constant bound skipped", #rep2.skipped >= 1
   and rep2.skipped[1].why:find("non-constant", 1, true) ~= nil,
   tostring(#rep2.skipped) .. " skipped")

-- (4) body assigns the loop variable -> skipped
local _, rep3 = build("local acc = 0\nfor i = 1, 5 do\n  i = i + 1\n  acc = acc + i\nend\nreturn acc")
ok("body-assigns-loopvar skipped", #rep3.skipped >= 1
   and rep3.skipped[1].why:find("assigns the loop variable", 1, true) ~= nil,
   tostring(#rep3.skipped) .. " skipped")

-- (4b) constant-condition if is recorded as eliminated
local _, relim = build("if 1 < 2 then\n  return x\nend\nreturn -1")
ok("constant if eliminated", #relim.eliminated >= 1,
   tostring(#relim.eliminated) .. " eliminated")

-- (4c) a `break` in the body prevents unrolling (it would lose its loop)
local _, rbrk = build("local acc = 0\nfor i = 1, 5 do\n  if i > 2 then\n    break\n  end\n  acc = acc + i\nend\nreturn acc")
ok("break in body skipped", #rbrk.expanded == 0 and #rbrk.skipped >= 1
   and rbrk.skipped[1].why:find("break", 1, true) ~= nil,
   tostring(#rbrk.expanded) .. " expanded, " .. tostring(#rbrk.skipped) .. " skipped")

-- (4d) constant-true repeat is eliminated and leaves no `repeat` behind
local _, rrep, prep = build("local acc = 0\nrepeat\n  acc = acc + 1\nuntil true\nreturn acc")
ok("constant-true repeat eliminated", #rrep.eliminated >= 1
   and rrep.eliminated[1].what:find("repeat", 1, true) ~= nil,
   tostring(#rrep.eliminated) .. " eliminated")
ok("no repeat remains after fold", not prep:find("repeat", 1, true),
   prep:gsub("\n", "\\n"))

-- (4e) constant-false repeat (a REAL infinite loop) is kept, not folded
local _, rrep2, prep2 = build("local acc = 0\nrepeat\n  acc = acc + 1\nuntil 1 > 2\nreturn acc")
ok("constant-false repeat kept", #rrep2.eliminated == 0
   and prep2:find("repeat", 1, true) ~= nil,
   tostring(#rrep2.eliminated) .. " eliminated")

-- (4f) runtime-cond repeat is kept (it needs a while_loop operator)
local _, rrep3, prep3 = build("local acc = 0\nrepeat\n  acc = acc + 1\nuntil acc >= 3\nreturn acc")
ok("runtime-cond repeat kept", #rrep3.eliminated == 0
   and prep3:find("repeat", 1, true) ~= nil,
   tostring(#rrep3.eliminated) .. " eliminated")

-- (5) expanded output has no `for` left (it is straight-line)
local printed = select(3, build("local acc = 0\nfor i = 1, 3 do\n  acc = acc + i\nend\nreturn acc"))
ok("no for remains after expand", not printed:find("for ", 1, true),
   printed:gsub("\n", "\\n"))

print(("transform_expand: %d checks, %d fail"):format(npass + nfail, nfail))
if nfail == 0 then
   print("TRANSFORM_EXPAND SMOKE PASS")
end
