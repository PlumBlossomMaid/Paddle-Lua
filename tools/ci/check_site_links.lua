-- tools/ci/check_site_links.lua -- doc-site internal link check (pure Lua 5.1 + lfs)
-- scans every href=/src= in the html under site/, resolves relative links, verifies targets exist.
-- usage: run from the repo root  lua tools/ci/check_site_links.lua
-- exit code 0 = all resolvable; 1 = broken links (prints the list).

local lfs = require "lfs"

local SITE = "docs/web/site"

local function scan_dir(root, filter)
  local found = {}
  local function walk(rel)
    local abs = root .. (rel ~= "" and "/" .. rel or "")
    for entry in lfs.dir(abs) do
      if entry ~= "." and entry ~= ".." then
        local erel = rel ~= "" and rel .. "/" .. entry or entry
        local ea = root .. "/" .. erel
        local attr = lfs.attributes(ea)
        if attr and attr.mode == "directory" then
          walk(erel)
        elseif filter(ea) then
          found[#found + 1] = erel
        end
      end
    end
  end
  walk("")
  table.sort(found)
  return found
end

local function read_file(p)
  local fh = assert(io.open(p, "rb"))
  local s = fh:read("*a")
  fh:close()
  return s
end

-- resolve a relative href in a.html against that html's directory to the actual path
local function resolve(page_rel, href)
    -- only handle in-site relative links
  if href:match("^%a+://") or href:match("^#") or href:match("^mailto:") then
    return nil
  end
  local page_dir = page_rel:match("^(.*)/[^/]+$") or ""
  local target = href
  if target:sub(1, 1) == "/" then
        return nil -- absolute path, left to the deploy root, not checked
  end
    -- join page_dir + target, normalise ../
  local parts = {}
  if page_dir ~= "" then
    for seg in page_dir:gmatch("[^/]+") do parts[#parts + 1] = seg end
  end
  local base = target:match("^[^#]*")
  for seg in base:gmatch("[^/]+") do
    if seg == ".." then
      parts[#parts] = nil
    elseif seg ~= "." and seg ~= "" then
      parts[#parts + 1] = seg
    end
  end
  return table.concat(parts, "/")
end

local function file_exists(rel)
  if rel == "" then return true end
  local attr = lfs.attributes(SITE .. "/" .. rel)
  if attr then return true end
    -- directory: check index.html
  if lfs.attributes(SITE .. "/" .. rel .. "/index.html") then return true end
  return false
end

local dead = {}
local total = 0
local pages = scan_dir(SITE, function(p) return p:match("%.html$") ~= nil end)

for _, page in ipairs(pages) do
  local html = read_file(SITE .. "/" .. page)
  for href in html:gmatch('href%s*=%s*"([^"]+)"') do
    local target = resolve(page, href)
    if target then
      total = total + 1
      if not file_exists(target) then
        dead[#dead + 1] = page .. " -> " .. href
      end
    end
  end
  for src in html:gmatch('src%s*=%s*"([^"]+)"') do
    local target = resolve(page, src)
    if target then
      total = total + 1
      if not file_exists(target) then
        dead[#dead + 1] = page .. " -> " .. src .. " (resource)"
      end
    end
  end
end

print(("checked %d links across %d pages"):format(total, #pages))
if #dead == 0 then
  print("all internal links resolve")
else
  print("DEAD LINKS:")
  for _, d in ipairs(dead) do print("  " .. d) end
  os.exit(1)
end
