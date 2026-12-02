-- check_doctree.lua
-- validates the link integrity of the docs/migration/WORKPLAN.md engineering tree (plan/ci.md sec.5)
-- usage: lua tools/ci/check_doctree.lua [workplan path]
-- rules:
--   done/in-progress nodes: the pointer target file must exist (relative to docs/migration/, with brace expansion)
--   todo/blocked nodes: existence not checked (the target is "output to be created")
--   pointers support `+` multi-target and {a,b}.md brace expansion; lines after `->` describing actions are skipped
-- exit code: 0 = pass, 1 = broken link
--
-- known boundary: ci.md sec.5's "leaf node must have completion-criteria/prereq sections" check is not implemented --
-- module docs (plan/modules/*.md) use the six-section skeleton (modules/README.md) and lack these two field names,
-- a blanket check would be red from day one. Revisit after the module-doc skeleton is unified.

local path = arg[1] or "docs/migration/WORKPLAN.md"
local f, err = io.open(path, "r")
if not f then
  io.stderr:write("cannot open " .. path .. ": " .. tostring(err) .. "\n")
  os.exit(1)
end
local content = f:read("*a")
f:close()

local tree_header = content:find("## 4%. 工程树")
if not tree_header then
  io.stderr:write("no '## 4. 工程树' section\n")
  os.exit(1)
end
local fence_open = content:find("```", tree_header)
if not fence_open then
  io.stderr:write("no tree fence\n")
  os.exit(1)
end
local fence_close = content:find("```", fence_open + 3)
if not fence_close then
  io.stderr:write("tree fence not closed\n")
  os.exit(1)
end
local block = content:sub(fence_open + 3, fence_close - 1)

-- expand {a,b}.md braces -> a.md b.md
local function expand_braces_all(s)
  local results = { s }
  while true do
    local changed = false
    local next_results = {}
    for _, item in ipairs(results) do
      local start_pos = item:find("{", 1, true)
      if start_pos then
        local close_pos = item:find("}", start_pos + 1, true)
        if close_pos then
          changed = true
          local prefix = item:sub(1, start_pos - 1)
          local inner = item:sub(start_pos + 1, close_pos - 1)
          local suffix = item:sub(close_pos + 1)
          for part in inner:gmatch("[^,]+") do
            next_results[#next_results + 1] = prefix .. part .. suffix
          end
        else
          next_results[#next_results + 1] = item
        end
      else
        next_results[#next_results + 1] = item
      end
    end
    results = next_results
    if not changed then break end
  end
  return results
end

-- extract the target paths from the pointer text. pointer = after `->`, before `★`:
-- multiple targets separated by `+`; each target takes the first whitespace-separated token and brace-expands it.
-- bare .md file names in the prose after ★ (like "nn.md base class/containers") are not links,
-- not treated as targets -- early versions extracted from the whole line and misflagged these prose words as broken (2026-11-28 fix).
local function target_paths(ptr)
  local spec = ptr
  local star = spec:find("★", 1, true)
  if star then spec = spec:sub(1, star - 1) end
  local out = {}
  for part in spec:gmatch("[^+]+") do
    local token = part:match("^%s*(%S+)")
    if token then
      for _, expanded in ipairs(expand_braces_all(token)) do
        if expanded:sub(-3) == ".md" then
          out[#out + 1] = expanded
        end
      end
    end
  end
  return out
end

local STATUS = { ["✅"] = true, ["🔵"] = true, ["⬜"] = true, ["⛔"] = true }
local function node_status(line)
  for st in pairs(STATUS) do
    if line:find("[" .. st .. "]", 1, true) then return st end
  end
  return nil
end

local errors = {}
local checked, skipped = 0, 0
local lineno = 0
for line in block:gmatch("[^\n]+") do
  lineno = lineno + 1
  local st = node_status(line)
  local arrow = line:find("->", 1, true)
  if st and arrow then
    local ptr = line:sub(arrow + 2)
    local paths = target_paths(ptr)
    if #paths == 0 then
            skipped = skipped + 1 -- pointer targets an action description (like 1.7.0's "go to luarocks placeholder"), skip
    else
      for _, p in ipairs(paths) do
        if st == "✅" or st == "🔵" then
          checked = checked + 1
          local full = p
          local prefix = "docs/migration/"
          if p:sub(1, #prefix) ~= prefix then full = prefix .. p end
          local fp = io.open(full, "r")
          if not fp then
                        errors[#errors + 1] = string.format("line %d [%s] broken link -> %s", lineno, st, full)
          else
            fp:close()
          end
        else
          skipped = skipped + 1
        end
      end
    end
  end
end

if #errors > 0 then
  for _, e in ipairs(errors) do io.stderr:write(e, "\n") end
    io.stderr:write(string.format("doctree FAIL: %d broken links (done/in-progress checked=%d)\n", #errors, checked))
  os.exit(1)
end
io.write(string.format("doctree OK: %d done/in-progress pointers all exist, %d todo/skipped\n", checked, skipped))
