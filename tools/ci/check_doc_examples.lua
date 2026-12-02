-- tools/ci/check_doc_examples.lua -- doc-example check (pure Lua 5.1 + lfs)
-- mirrors Paddle's xdoctest (sampcd_processor): doc examples are not "write and forget",
-- they are continuously verified.
--
-- usage:
--   lua tools/ci/check_doc_examples.lua            # syntax check (default, no paddle runtime)
--   lua tools/ci/check_doc_examples.lua --run       # real execution (needs paddle runtime + libpaddle; local dev)
--
-- notes: example snippets are executable Lua, "one file per API", sharing the same
-- content with the API reference pages (embedded by gen_api_docs at render time). The syntax
-- check only compiles (no top-level execution), guaranteeing valid Lua; the run check
-- really requires paddle. CI's docs-site job runs the syntax check by default (ubuntu runner
-- has no libpaddle, compiling takes hours); the run check goes to a local job / one with Paddle.

local lfs = require "lfs"

local EX = "tools/doc_examples"

local run_mode = false
for _, a in ipairs(arg) do
  if a == "--run" then run_mode = true end
end

local function scan_examples(root)
  local found = {}
  local function walk(rel)
    local abs = rel == "" and root or root .. "/" .. rel
    for entry in lfs.dir(abs) do
      if entry ~= "." and entry ~= ".." then
        local erel = rel == "" and entry or rel .. "/" .. entry
        local ea = abs .. "/" .. entry
        local attr = lfs.attributes(ea)
        if attr and attr.mode == "directory" then
          walk(erel)
        elseif entry:match("%.lua$") then
          found[#found + 1] = erel
        end
      end
    end
  end
  walk("")
  table.sort(found)
  return found
end

-- syntax check: loadstring compiles the snippet (no top-level execution), guaranteeing valid Lua 5.1
local function parse_ok(path)
  local fh = assert(io.open(path, "rb"))
  local src = fh:read("*a")
  fh:close()
  local chunk, err = loadstring(src, "@" .. path)
  if not chunk then
    io.stderr:write(("PARSE FAIL  %s: %s\n"):format(path, err or "?"))
    return false
  end
  return true
end

-- run check: spawn a subprocess per example and really run it (require paddle).
-- needs the environment: the caller sets PATH first (paddle DLL / sol lib / insight, see
-- build-test/dl-deps/run_docex_check.bat), LUA_PATH (the repo lua/ dir),
-- LUA_CPATH (build-test/ holding paddle_core.dll), and names the interpreter
-- (luajit by default; overridable with PADDLE_DOCEX_LUA). CI's ubuntu runner has no
-- libpaddle and can only run the syntax-check mode; the run check goes to a local job / one with Paddle.
local LUA_EXE = os.getenv("PADDLE_DOCEX_LUA") or "luajit"

-- note Lua 5.1/LuaJIT os.execute returns a numeric exit code (0 = success), not a boolean;
-- 5.2+ returns true/nil/false. Both must be judged correctly, else any exit code would pass (false green).
local function run_ok(path)
  local cmd = LUA_EXE .. " " .. path
  local code = os.execute(cmd)
  if code == true or code == 0 then
    return true
  end
  io.stderr:write(("RUN FAIL    %s: %s exited %s\n"):format(
    path, LUA_EXE, tostring(code)))
  return false
end

local examples = scan_examples(EX)
if #examples == 0 then
  print(("no examples found under %s"):format(EX))
  return
end

local fails = 0
local mode = run_mode and "run" or "parse"
for _, rel in ipairs(examples) do
  local path = EX .. "/" .. rel
  local ok
  if run_mode then
    ok = run_ok(path)
  else
    ok = parse_ok(path)
  end
  if not ok then
    fails = fails + 1
  else
    print(("ok [%s] %s"):format(mode, rel))
  end
end

print(("checked %d examples in %s mode: %s"):format(#examples, mode,
  fails == 0 and "ALL PASS" or (fails .. " FAIL")))
if fails > 0 then
  os.exit(1)
end
