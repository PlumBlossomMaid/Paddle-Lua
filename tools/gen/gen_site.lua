-- tools/gen/gen_site.lua -- paddle-lua 文档站生成器(纯 Lua 5.1 子集 + lfs)
-- 输入: docs/web/src/**/*.md(手写内容) + 本文件内联的模板与样式
-- 输出: docs/web/site/**/*.html(纯静态,零 JS/零 CDN,任意静态托管直接部署)
-- 用法: 仓库根目录执行  lua tools/gen/gen_site.lua
-- 站点源与部署说明: docs/web/README.md
--
-- 支持的 markdown 子集(覆盖 docs/web/src 实际使用的全部特性):
--   ATX 标题 / 围栏代码块 / 表格 / 无序+有序列表(递归嵌套) /
--   blockquote / 水平线 / 行内 code、加粗、斜体、删除线、链接、图片
-- 站内 .md 链接自动改写为 .html 链接。

local lfs = require "lfs"

local SRC = "docs/web/src"
local OUT = "docs/web/site"
local SITE_NAME = "paddle.lua"
local SITE_TAGLINE = "PaddlePaddle 的 Lua 前端 —— 无需 Python 运行时"

-- ---------------------------------------------------------------------
-- 小工具
-- ---------------------------------------------------------------------

local function read_file(path)
  local fh = assert(io.open(path, "rb"))
  local s = fh:read("*a")
  fh:close()
  return s
end

local function write_file(path, s)
  local fh = assert(io.open(path, "wb"))
  fh:write(s)
  fh:close()
end

local function dirname(path)
  return (path:gsub("[^/]+$", ""))
end

-- 递归建目录(接受 "docs/web/src" 或 Windows "E:\a\b",内部统一 /)
local function mkdirs(path)
  path = path:gsub("\\", "/")
  local parts = {}
  for seg in path:gmatch("[^/]+") do
    parts[#parts + 1] = seg
  end
  local cur = ""
  local first_drive = parts[1] and parts[1]:match("^%a:$") ~= nil
  for i = 1, #parts do
    local seg = parts[i]
    if i == 1 and first_drive then
      cur = seg
    elseif cur == "" then
      cur = seg
    else
      cur = cur .. "/" .. seg
    end
    lfs.mkdir(cur)
  end
end

-- 递归收集目录下全部相对路径(统一 / 分隔),按路径排序
local function scan_dir(root, filter)
  root = root:gsub("\\", "/")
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

local function copy_file(src, dst)
  local i = assert(io.open(src, "rb"))
  local o = assert(io.open(dst, "wb"))
  o:write(i:read("*a"))
  i:close()
  o:close()
end

-- ---------------------------------------------------------------------
-- HTML 转义
-- ---------------------------------------------------------------------

local function escape_html(s)
  s = s:gsub("&", "&amp;")
  s = s:gsub("<", "&lt;")
  s = s:gsub(">", "&gt;")
  s = s:gsub('"', "&quot;")
  return s
end

local function esc_attr(s)
  return escape_html(s)
end

local function esc_url(s)
  return (s:gsub('"', "&quot;"):gsub("<", "&lt;"):gsub(">", "&gt;"))
end

-- 标题 slug(id 锚点):小写、空格->-、去掉不适合 id 的标点;中文保留
local function slug(s)
  s = s:lower():gsub("%s+", "-")
  s = s:gsub("[`*_~%[%]()#!]", "")
  s = s:gsub("%-%-+", "-")
  s = s:gsub("^%-+", ""):gsub("%-+$", "")
  if s == "" then s = "section" end
  return s
end

-- ---------------------------------------------------------------------
-- 行内 markdown -> html(输入为原始 md 文本,内部先转义)
-- ---------------------------------------------------------------------

local function inline_html(raw)
  local s = escape_html(raw)
  local codes = {}
  -- 1. 先摘出 `code` / ``code`` 保护(占位符 \1 n \2,避开 NUL 的 pattern 怪异)
  s = s:gsub("(``)(.-)(``)", function(_, body)
    codes[#codes + 1] = "<code>" .. body .. "</code>"
    return "\1" .. #codes .. "\2"
  end)
  s = s:gsub("(`)(.-)(`)", function(_, body)
    codes[#codes + 1] = "<code>" .. body .. "</code>"
    return "\1" .. #codes .. "\2"
  end)
  -- 2. 图片 ![alt](src)
  s = s:gsub("!%[(.-)%]%((.-)%)", function(alt, src)
    return '<img src="' .. esc_url(src) .. '" alt="' .. esc_attr(alt) .. '">'
  end)
  -- 3. 链接 [text](url);站内 .md 链接改写为 .html
  s = s:gsub("%[(.-)%]%((.-)%)", function(text, u)
    u = u:gsub("%.md(#)", ".html%1"):gsub("%.md$", ".html")
    return '<a href="' .. esc_url(u) .. '">' .. text .. "</a>"
  end)
  -- 4. 加粗 / 删除线 / 斜体
  s = s:gsub("%*%*(.-)%*%*", "<strong>%1</strong>")
  s = s:gsub("~~(.-)~~", "<del>%1</del>")
  s = s:gsub("%*(.-)%*", "<em>%1</em>")
  -- 5. 放回行内代码
  return (s:gsub("\1(%d+)\2", function(n)
    return codes[tonumber(n)]
  end))
end

-- ---------------------------------------------------------------------
-- 表格辅助
-- ---------------------------------------------------------------------

-- 表格行拆单元格(逐字符扫描,稳定处理空单元格与行尾 |)
local function split_row(line)
  line = line:gsub("^%s*", "")
  if line:sub(1, 1) == "|" then line = line:sub(2) end
  if line:match("|%s*$") then line = line:gsub("|%s*$", "") end
  local cells, cur = {}, ""
  for ch in line:gmatch(".") do
    if ch == "|" then
      cells[#cells + 1] = cur
      cur = ""
    else
      cur = cur .. ch
    end
  end
  cells[#cells + 1] = cur
  return cells
end

-- 判定是否为表格分隔行(|---|---|)
local function is_table_sep(line)
  line = line:gsub("^%s*", "")
  if line:sub(1, 1) == "|" then line = line:sub(2) end
  if line:match("|%s*$") then line = line:gsub("|%s*$", "") end
  local segs, cur = {}, ""
  for ch in line:gmatch(".") do
    if ch == "|" then
      segs[#segs + 1] = cur
      cur = ""
    else
      cur = cur .. ch
    end
  end
  segs[#segs + 1] = cur
  if #segs == 0 then return false end
  for _, sg in ipairs(segs) do
    if not sg:match("^%s*:?%-+:?%s*$") then return false end
  end
  return true
end

-- ---------------------------------------------------------------------
-- 列表(递归嵌套)
-- ---------------------------------------------------------------------

local function render_list(items)
  local function is_item(line)
    return line:match("^%s*[%-%*%+]%s+") ~= nil or line:match("^%s*%d+%.%s+") ~= nil
  end
  local top_type = items[1]:match("^%s*%d+%.%s") and "ol" or "ul"
  local html = { "<" .. top_type .. ">" }
  local i, n = 1, #items
  while i <= n do
    local line = items[i]
    if not is_item(line) then
      i = i + 1
    else
      local indent = #line:match("^%s*")
      local text = line:match("^%s*[%-%*%+]%s+(.*)$") or
                   line:match("^%s*%d+%.%s+(.*)$")
      i = i + 1
      -- 收集属于本项的续行/嵌套(缩进 > indent 或空行)
      local sub = {}
      while i <= n do
        local l2 = items[i]
        if l2 == "" or l2:match("^%s*$") then
          sub[#sub + 1] = l2
          i = i + 1
        elseif #l2:match("^%s*") > indent then
          sub[#sub + 1] = l2
          i = i + 1
        else
          break
        end
      end
      while #sub > 0 and sub[#sub]:match("^%s*$") do
        table.remove(sub)
      end
      -- 判断 sub 里是否含更深层列表项
      local has_sublist = false
      for _, l2 in ipairs(sub) do
        if #l2:match("^%s*") > indent and is_item(l2) then
          has_sublist = true
          break
        end
      end
      local li = { inline_html(text) }
      if has_sublist then
        li[#li + 1] = render_list(sub)
      else
        for _, l2 in ipairs(sub) do
          li[#li + 1] = " " .. inline_html(l2:match("^%s*(.-)%s*$"))
        end
      end
      html[#html + 1] = "<li>" .. table.concat(li) .. "</li>"
    end
  end
  html[#html + 1] = "</" .. top_type .. ">"
  return table.concat(html, "\n")
end

-- ---------------------------------------------------------------------
-- 块级 markdown -> html
-- ---------------------------------------------------------------------

local function md_to_html(md)
  local out = {}
  local seen_ids = {}

  local lines = {}
  for line in md:gmatch("([^\r\n]*)\r?\n?") do
    lines[#lines + 1] = line
  end
  while #lines > 0 and lines[#lines]:match("^%s*$") do
    lines[#lines] = nil
  end

  local function emit(s) out[#out + 1] = s end
  local function unique_id(base)
    local id = base
    local k = 2
    while seen_ids[id] do
      id = base .. "-" .. k
      k = k + 1
    end
    seen_ids[id] = true
    return id
  end

  local i, n = 1, #lines
  while i <= n do
    local line = lines[i]

    -- 空行
    if line:match("^%s*$") then
      i = i + 1

    -- 围栏代码块
    elseif line:match("^%s*```") then
      local lang = line:match("^%s*```(%S*)")
      emit('<pre data-lang="' .. esc_attr(lang) .. '"><code>')
      i = i + 1
      while i <= n and not lines[i]:match("^%s*```") do
        emit(escape_html(lines[i]) .. "\n")
        i = i + 1
      end
      emit("</code></pre>")
      i = i + 1

    -- ATX 标题
    elseif line:match("^#+%s") or line:match("^#+$") then
      local marks, text = line:match("^(#+)%s*(.-)%s*$")
      local level = math.min(#marks, 6)
      local body = text ~= "" and text or ""
      local id = unique_id(slug(body))
      local inner = body ~= "" and inline_html(body) or ""
      emit(string.format('<h%d id="%s">%s</h%d>', level, id, inner, level))
      i = i + 1

    -- 水平线(不在表格分隔语境)
    elseif line:match("^%s*%-%-%-+%-*$") or line:match("^%s*%*%s*%*%s*%*[%s%-*]*$") then
      emit("<hr>")
      i = i + 1

    -- blockquote(连续 > 行,内容递归)
    elseif line:match("^%s*>") then
      local buf = {}
      while i <= n and lines[i]:match("^%s*>") do
        buf[#buf + 1] = lines[i]:gsub("^%s*>%s?", "")
        i = i + 1
      end
      emit("<blockquote>" .. md_to_html(table.concat(buf, "\n")) .. "</blockquote>")

    -- 表格(当前行 | 开头,下一行分隔行)
    elseif line:match("^%s*|") and i < n and is_table_sep(lines[i + 1]) then
      local header = split_row(line)
      i = i + 2
      local rows = {}
      while i <= n and lines[i]:match("^%s*|") do
        rows[#rows + 1] = split_row(lines[i])
        i = i + 1
      end
      emit("<table><thead><tr>")
      for _, c in ipairs(header) do
        emit("<th>" .. inline_html(c:match("^%s*(.-)%s*$")) .. "</th>")
      end
      emit("</tr></thead><tbody>")
      for _, r in ipairs(rows) do
        emit("<tr>")
        for _, c in ipairs(r) do
          emit("<td>" .. inline_html(c:match("^%s*(.-)%s*$")) .. "</td>")
        end
        emit("</tr>")
      end
      emit("</tbody></table>")

    -- 列表块(无序/有序,递归嵌套)
    elseif line:match("^%s*[%-%*%+]%s+") or line:match("^%s*%d+%.%s+") then
      local items = {}
      while i <= n do
        local l = lines[i]
        if l:match("^%s*$") then
          -- 空行:前瞻,若下一个非空行仍是列表项则纳入同块,否则结束
          local j = i + 1
          while j <= n and lines[j]:match("^%s*$") do j = j + 1 end
          if j <= n and (lines[j]:match("^%s*[%-%*%+]%s+") or
                         lines[j]:match("^%s*%d+%.%s+")) then
            items[#items + 1] = ""
            i = i + 1
          else
            break
          end
        elseif l:match("^%s*[%-%*%+]%s+") or l:match("^%s*%d+%.%s+") then
          items[#items + 1] = l
          i = i + 1
        elseif l:match("^%s+%S") then
          items[#items + 1] = l
          i = i + 1
        else
          break
        end
      end
      emit(render_list(items))

    -- 普通段落(连续非空、非其他块标记的行)
    else
      local buf = { line }
      i = i + 1
      while i <= n and not lines[i]:match("^%s*$") and
            not lines[i]:match("^%s*#") and
            not lines[i]:match("^%s*```") and
            not lines[i]:match("^%s*>") and
            not lines[i]:match("^%s*|") and
            not lines[i]:match("^%s*%-%-%-+%-*$") and
            not lines[i]:match("^%s*[%-%*%+]%s+") and
            not lines[i]:match("^%s*%d+%.%s+") do
        buf[#buf + 1] = lines[i]
        i = i + 1
      end
      emit("<p>" .. inline_html(table.concat(buf, "\n")) .. "</p>")
    end
  end
  return table.concat(out)
end

-- ---------------------------------------------------------------------
-- 站点结构
-- ---------------------------------------------------------------------

-- 首个 # 标题作为页面标题;无则用文件名
local function page_title(md, relpath)
  for line in md:gmatch("[^\r\n]+") do
    local t = line:match("^#%s+(.-)%s*$")
    if t then return t end
  end
  return relpath:gsub("%.md$", "")
end

local function nav_group(relpath)
  return relpath:match("^(.*)/[^/]+$") or ""
end

-- ---------------------------------------------------------------------
-- 模板与样式
-- ---------------------------------------------------------------------

local CSS = [[
:root{--bg:#fff;--fg:#24292f;--muted:#57606a;--border:#d0d7de;--accent:#2955c9;
--code-bg:#f6f8fa;--sidebar-bg:#f6f8fa;--block:#eff3f8}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,"Segoe UI","PingFang SC",
"Hiragino Sans GB","Microsoft YaHei",sans-serif;color:var(--fg);
line-height:1.7;font-size:16px}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
header.site{display:flex;align-items:baseline;gap:16px;padding:14px 24px;
border-bottom:1px solid var(--border);flex-wrap:wrap}
header.site .brand{font-size:20px;font-weight:700;color:var(--fg)}
header.site .brand .dot{color:var(--accent)}
header.site .tagline{color:var(--muted);font-size:13px}
.layout{display:flex;min-height:calc(100vh - 120px)}
nav.sidebar{width:280px;flex-shrink:0;border-right:1px solid var(--border);
padding:16px 10px;overflow-y:auto;max-height:calc(100vh - 120px);
position:sticky;top:0;background:var(--sidebar-bg)}
nav.sidebar .group{font-size:12px;font-weight:700;color:var(--muted);
text-transform:uppercase;letter-spacing:.05em;margin:14px 8px 4px}
nav.sidebar a{display:block;padding:4px 10px;border-radius:6px;color:var(--fg);
font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
nav.sidebar a:hover{background:var(--border);text-decoration:none}
nav.sidebar a.active{background:var(--accent);color:#fff}
main.content{flex:1;padding:24px 40px;max-width:980px;min-width:0}
footer.site{border-top:1px solid var(--border);color:var(--muted);
font-size:13px;padding:12px 24px}
h1,h2,h3,h4,h5,h6{line-height:1.3;margin:1.4em 0 .5em}
h1{font-size:1.9em;border-bottom:1px solid var(--border);padding-bottom:.3em}
h2{font-size:1.45em;border-bottom:1px solid var(--border);padding-bottom:.25em}
h3{font-size:1.2em}h4{font-size:1.05em}
code{font-family:ui-monospace,Consolas,"Cascadia Mono",Menlo,monospace;
background:var(--code-bg);padding:.15em .35em;border-radius:4px;font-size:.9em}
pre{background:var(--code-bg);border:1px solid var(--border);border-radius:8px;
padding:14px;overflow-x:auto;line-height:1.5}
pre code{background:none;padding:0;font-size:.875em}
table{border-collapse:collapse;margin:1em 0;display:block;overflow-x:auto;
max-width:100%}
th,td{border:1px solid var(--border);padding:6px 12px;text-align:left;
vertical-align:top}
th{background:var(--block)}
blockquote{border-left:4px solid var(--accent);background:var(--block);
margin:1em 0;padding:8px 16px;border-radius:0 8px 8px 0}
blockquote p{margin:.3em 0}
hr{border:none;border-top:1px solid var(--border);margin:1.5em 0}
img{max-width:100%}
@media (max-width:860px){
nav.sidebar{position:static;width:auto;max-height:none;border-right:none;
border-bottom:1px solid var(--border)}
.layout{flex-direction:column}
main.content{padding:16px}
}
]]

local function render_page(title, body_html, sidebar_html, rel_depth)
  local root = rel_depth == 0 and "./" or string.rep("../", rel_depth)
  return [[<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>]] .. escape_html(title) .. [[ · ]] .. SITE_NAME .. [[</title>
<link rel="stylesheet" href="]] .. root .. [[assets/style.css">
</head>
<body>
<header class="site">
<a class="brand" href="]] .. root .. [[index.html">paddle<span class="dot">.lua</span></a>
<span class="tagline">]] .. SITE_TAGLINE .. [[</span>
</header>
<div class="layout">
<nav class="sidebar">
]] .. sidebar_html .. [[
</nav>
<main class="content">
]] .. body_html .. [[
</main>
</div>
<footer class="site">paddle.lua · 由 <code>tools/gen/gen_site.lua</code> 从 markdown 生成(纯 Lua,零依赖) · 源:<code>docs/web/src/</code></footer>
</body>
</html>
]]
end

-- 侧边栏:按目录分组(组名取目录最后一段的友好名),当前页高亮
local function group_label(dir)
  if dir == "" then return "指南" end
  local last = dir:match("[^/]+$") or dir
  local map = {
    api = "API 参考", nn = "paddle.nn", layers = "层类", tutorials = "教程",
  }
  return map[last] or last
end

local function render_sidebar(pages, current_rel, depth)
  local groups = {}
  local index = {}
  for _, rel in ipairs(pages) do
    local g = nav_group(rel)
    local gi = index[g]
    if not gi then
      gi = { name = g, pages = {} }
      index[g] = gi
      groups[#groups + 1] = gi
    end
    local md = read_file(SRC .. "/" .. rel)
    gi.pages[#gi.pages + 1] = { rel = rel, title = page_title(md, rel) }
  end
  table.sort(groups, function(a, b) return a.name < b.name end)

  -- 侧边栏链接是站点根相对路径;子目录页面需 ../ 前缀才能正确解析
  local prefix = depth > 0 and string.rep("../", depth) or ""
  local parts = {}
  for _, g in ipairs(groups) do
    parts[#parts + 1] = '<div class="group">' .. escape_html(group_label(g.name)) .. "</div>"
    for _, p in ipairs(g.pages) do
      local cls = p.rel == current_rel and ' class="active"' or ""
      parts[#parts + 1] = string.format('<a href="%s%s"%s>%s</a>',
        prefix, esc_url(p.rel:gsub("%.md$", ".html")), cls, escape_html(p.title))
    end
  end
  return table.concat(parts, "\n")
end

-- ---------------------------------------------------------------------
-- 构建
-- ---------------------------------------------------------------------

local function build()
  mkdirs(OUT)
  mkdirs(OUT .. "/assets")

  local pages = scan_dir(SRC, function(p) return p:match("%.md$") ~= nil end)
  if #pages == 0 then
    print("no .md pages found under " .. SRC)
    return
  end

  -- 非 md 文件(图片等)拷贝
  local assets = scan_dir(SRC, function(p) return p:match("%.md$") == nil end)
  for _, rel in ipairs(assets) do
    local dst = OUT .. "/" .. rel
    mkdirs(dirname(dst))
    copy_file(SRC .. "/" .. rel, dst)
    print("copy  " .. rel)
  end
  write_file(OUT .. "/assets/style.css", CSS)
  print("write assets/style.css")

  for _, rel in ipairs(pages) do
    local md = read_file(SRC .. "/" .. rel)
    local title = page_title(md, rel)
    local body = md_to_html(md)
    local depth = 0
    for _ in rel:gmatch("/") do depth = depth + 1 end
    local sidebar = render_sidebar(pages, rel, depth)
    local html = render_page(title, body, sidebar, depth)
    local dst = OUT .. "/" .. rel:gsub("%.md$", ".html")
    mkdirs(dirname(dst))
    write_file(dst, html)
    print("build " .. rel .. " -> site/" .. rel:gsub("%.md$", ".html"))
  end
  print(("done: %d pages"):format(#pages))
end

build()
