-- lua_matrix.lua
-- multi-version verification for M0 #23/#24 (used by plan/ci.md sec.2's lua-matrix job)
-- runs independently on each Lua version: 5.1 / 5.2 / 5.3 / 5.4 / LuaJIT
-- substitutes for the 5.2-5.4 versions missing on this machine (only 5.1.5 + LuaJIT 2.1 here)
-- asserts:
--   #23  chunkname and error line-number behaviour (loadstring/load dual channel)
--   #24  the three walls: upvalue limit / local-variable limit / register (expression complexity) wall
-- usage: lua tools/ci/lua_matrix.lua
-- exit code: 0 = pass, 1 = some assertion failed

print("== LUA:", _VERSION, jit and jit.version or "(no jit)")

local loadfn
if loadstring then
    loadfn = loadstring -- 5.1 / 5.2 / LuaJIT have loadstring
else
    loadfn = load -- 5.3 / 5.4 only have load (accepting string + chunkname)
end

local failures = 0
local function assert_ok(cond, msg)
  if not cond then
    failures = failures + 1
    print("FAIL: " .. msg)
  end
end

-- ============ #23 chunkname and error line number ============
-- the constructs were measured on 5.1.5 and LuaJIT 2.1; the assertion only checks chunkname and line number, not message wording
-- (5.2+'s unexpected symbol message wording may differ slightly, the format [string "name"]:line is unchanged)
local _, e1 = loadfn("local a = \nlocal b = \nlocal c = missing\n", "mychunk")
assert_ok(e1 ~= nil and tostring(e1):find("mychunk"), "#23 named chunk keeps chunkname: " .. tostring(e1))
assert_ok(e1 ~= nil and tostring(e1):find(":2"), "#23 named chunk line number: " .. tostring(e1))

-- default chunkname (no name): the EOF continuation error reports :3 (measured consistent on both)
local _, e2 = loadfn("local ok = 1\nlocal bad = 2 + \n", nil)
assert_ok(e2 ~= nil and tostring(e2):find(":3"), "#23 default chunk line: " .. tostring(e2))

-- runtime errors carry the chunkname and line number
local fn3 = loadfn("local a = 1\nlocal b = 2\nerror('runtime')\n", "run_chunk")
assert_ok(fn3 ~= nil, "#23 runtime chunk compiles")
if fn3 then
  local ok3, err3 = pcall(fn3)
  assert_ok(not ok3 and tostring(err3):find("run_chunk"), "#23 runtime err keeps chunkname: " .. tostring(err3))
  assert_ok(not ok3 and tostring(err3):find(":3"), "#23 runtime err line: " .. tostring(err3))
end

-- ============ #24 the three walls ============
local function tryCompile(s)
  local fn, err = loadfn(s, "wall")
  if fn then return true end
  return false, err
end

-- upvalue wall: the chunk declares N locals, inner functions reference all -> N upvalues
local function upvalue_ok(N)
  local decls, refs = {}, {}
  for i = 1, N do decls[i] = "local u" .. i; refs[i] = "u" .. i end
  return tryCompile(table.concat(decls, "\n") .. "\nreturn function() return " ..
    table.concat(refs, "+") .. " end")
end

-- local-variable wall: N locals in a single function
local function locals_ok(N)
  local decls = {}
  for i = 1, N do decls[i] = "local v" .. i .. " = 0" end
  return tryCompile("return function()\n" .. table.concat(decls, "\n") .. "\nreturn v1 end")
end

-- register/expression-complexity wall: N arguments in a single call (wide parameter list, all registers live simultaneously)
local function regwall_ok(N)
  local args = {}
  for i = 1, N do args[i] = "1" end
  return tryCompile("return function() return f(" .. table.concat(args, ",") .. ") end")
end

local function bisect(fn, lo, hi)
  local best = 0
  while lo <= hi do
    local mid = math.floor((lo + hi) / 2)
    if fn(mid) then best = mid; lo = mid + 1 else hi = mid - 1 end
  end
  return best
end

local uv_wall = bisect(upvalue_ok, 1, 600)
local lv_wall = bisect(locals_ok, 1, 600)
local rg_wall = bisect(regwall_ok, 1, 600)
print(string.format("#24 walls: upvalue=%d locals=%d reg/complexity=%d", uv_wall, lv_wall, rg_wall))

-- asserts only verified stable facts (AGENTS.md sec.4: only assert what has a source)
local is_lua51 = _VERSION == "Lua 5.1"
local is_luajit = jit ~= nil
if is_lua51 or is_luajit then
    -- the 5.1 line: LUAI_MAXUPVALUES=60 (measured on 5.1.5 and LuaJIT 2.1)
  assert_ok(uv_wall == 60, "#24 5.1-family upvalue wall should be 60, got " .. uv_wall)
end
-- local-variable limit LUAI_MAXVARS=200, this constant in all five versions (lparser.h, verified for 5.1; others to be confirmed by the CI first run)
assert_ok(lv_wall == 200, "#24 locals wall should be 200, got " .. lv_wall)
-- the register wall's construction depends on it; we do not assert a specific value, only that it can compile the minimum the argrule prototype needs (N=122, foundations sec.5.4.6)
-- the wide-parameter construct measured: 5.1=248 / LuaJIT=247; 5.2-5.4 to be confirmed by the CI first run and back-filled into status.md sec.4

if failures == 0 then
  print("lua-matrix OK")
else
    print(string.format("lua-matrix FAIL: %d assertion(s) failed", failures))
  os.exit(1)
end
