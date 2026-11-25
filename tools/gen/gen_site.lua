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
--code-bg:#f6f8fa;--sidebar-bg:#f6f8fa;--block:#eff3f8;--hover:#eaeef2}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,"Segoe UI","PingFang SC",
"Hiragino Sans GB","Microsoft YaHei",sans-serif;color:var(--fg);
line-height:1.7;font-size:16px}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
header.site{display:flex;align-items:center;gap:16px;padding:10px 24px;
border-bottom:1px solid var(--border);flex-wrap:wrap;position:sticky;top:0;
background:var(--bg);z-index:20}
header.site .brand{font-size:20px;font-weight:700;color:var(--fg)}
header.site .brand .dot{color:var(--accent)}
header.site .tagline{color:var(--muted);font-size:13px;flex:1;min-width:120px}
.searchbox{position:relative;min-width:260px}
.searchbox input{width:100%;padding:6px 12px;border:1px solid var(--border);
border-radius:8px;font-size:14px;font-family:inherit;color:var(--fg);
background:var(--code-bg)}
.searchbox input:focus{outline:2px solid var(--accent);outline-offset:-1px}
.searchbox .results{display:none;position:absolute;top:100%;left:0;right:0;
background:var(--bg);border:1px solid var(--border);border-radius:8px;
margin-top:4px;max-height:340px;overflow-y:auto;z-index:30;box-shadow:0 4px 14px rgba(0,0,0,.12)}
.searchbox .results.show{display:block}
.searchbox .results a{display:block;padding:6px 12px;font-size:14px;color:var(--fg);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.searchbox .results a:hover{background:var(--hover);text-decoration:none}
.searchbox .results a .crumb{color:var(--muted);font-size:12px;margin-left:6px}
.searchbox .results .empty{padding:6px 12px;color:var(--muted);font-size:13px}
.layout{display:flex;min-height:calc(100vh - 110px)}
nav.sidebar{width:290px;flex-shrink:0;border-right:1px solid var(--border);
padding:12px 8px;overflow-y:auto;max-height:calc(100vh - 110px);
position:sticky;top:56px;background:var(--sidebar-bg)}
nav.sidebar details{margin:1px 0}
nav.sidebar summary{cursor:pointer;padding:4px 8px;border-radius:6px;
font-size:14px;font-weight:600;color:var(--fg);list-style:none;user-select:none}
nav.sidebar summary::-webkit-details-marker{display:none}
nav.sidebar summary::before{content:"\25B8";display:inline-block;width:12px;
color:var(--muted);transition:transform .12s}
nav.sidebar details[open]>summary::before{transform:rotate(90deg)}
nav.sidebar summary:hover{background:var(--border)}
nav.sidebar summary a{color:var(--fg);font-weight:600}
nav.sidebar a{display:block;padding:3px 10px 3px 26px;border-radius:6px;
color:var(--fg);font-size:13.5px;overflow:hidden;text-overflow:ellipsis;
white-space:nowrap}
nav.sidebar a:hover{background:var(--border);text-decoration:none}
nav.sidebar a.active{background:var(--accent);color:#fff}
main.wrap{flex:1;min-width:0;padding:20px 28px;display:flex;gap:20px}
main.content{flex:1;min-width:0;max-width:860px}
aside.toc{width:200px;flex-shrink:0;position:sticky;top:76px;
align-self:flex-start;max-height:calc(100vh - 96px);overflow-y:auto;
font-size:13px}
aside.toc .toc-title{font-weight:700;color:var(--muted);margin-bottom:6px}
aside.toc a{display:block;color:var(--muted);padding:2px 0 2px 10px;
border-left:2px solid var(--border)}
aside.toc a:hover{color:var(--accent);text-decoration:none}
.pager{display:flex;justify-content:space-between;gap:12px;margin-top:32px;
padding-top:12px;border-top:1px solid var(--border)}
.pager a{font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:48%}
.crumbs{font-size:13px;color:var(--muted);margin-bottom:10px}
.crumbs a{color:var(--muted)}
.crumbs a:hover{color:var(--accent)}
.crumbs .sep{margin:0 6px;color:var(--border)}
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
@media (max-width:1100px){aside.toc{display:none}}
@media (max-width:860px){
nav.sidebar{position:static;width:auto;max-height:none;border-right:none;
border-bottom:1px solid var(--border)}
.layout{flex-direction:column}
main.wrap{flex-direction:column;padding:16px}
main.content{max-width:100%}
}
]]

-- 目录显示名:目录的 index.md 标题(无则目录名)
local function dir_label(dir, cache)
  if cache[dir] then return cache[dir] end
  local idx = dir .. "/index.md"
  local label = dir:match("[^/]+$") or "首页"
  if dir == "" then label = SITE_NAME end
  cache[dir] = label
  return label
end

-- 页面标题缓存
local function titles_cache(pages)
  local t = {}
  for _, rel in ipairs(pages) do
    t[rel] = page_title(read_file(SRC .. "/" .. rel), rel)
  end
  return t
end

local function render_page(args)
  local title, body_html, sidebar_html, rel_depth = args.title, args.body, args.sidebar, args.depth
  local root = rel_depth == 0 and "./" or string.rep("../", rel_depth)
  local crumbs, toc_html, pager = args.crumbs, args.toc, args.pager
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
<div class="searchbox">
<input id="search-input" type="search" placeholder="搜索文档(Ctrl+K)…"
 autocomplete="off" aria-label="搜索文档">
<div class="results" id="search-results"></div>
</div>
</header>
<div class="layout">
<nav class="sidebar">
]] .. sidebar_html .. [[
</nav>
<div class="wrap">
<main class="content">
<div class="crumbs">]] .. crumbs .. [[</div>
]] .. body_html .. [[
<div class="pager">]] .. pager .. [[</div>
</main>
]] .. toc_html .. [[
</div>
</div>
<footer class="site">paddle.lua · 由 <code>tools/gen/gen_site.lua</code> 从 markdown 生成(纯 Lua,零依赖) · 源:<code>docs/web/src/</code></footer>
<script src="]] .. root .. [[assets/search-index.js"></script>
<script>
(function(){
"use strict";
var IDX = window.__SEARCH_INDEX__ || [];
var input = document.getElementById("search-input");
var box = document.getElementById("search-results");
function esc(s){return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;")}
function open_(){
  var q = input.value.trim().toLowerCase();
  box.innerHTML = "";
  if(!q){box.classList.remove("show");return}
  var hits = [];
  for(var i=0;i<IDX.length;i++){
    var e = IDX[i];
    var score = -1;
    if(e.t.toLowerCase().indexOf(q)===0) score=0;
    else if(e.t.toLowerCase().indexOf(q)>=0) score=1;
    else if(e.k.indexOf(q)>=0) score=2;
    if(score>=0) hits.push([score,e]);
  }
  hits.sort(function(a,b){return a[0]-b[0]});
  if(!hits.length){
    box.innerHTML = '<div class="empty">无匹配: '+esc(input.value)+"</div>";
  } else {
    for(var j=0;j<hits.length && j<30;j++){
      var e=hits[j][1];
      var a=document.createElement("a");
      a.href=e.u;
      a.innerHTML=esc(e.t)+(e.c?'<span class="crumb">'+esc(e.c)+"</span>":"");
      box.appendChild(a);
    }
  }
  box.classList.add("show");
}
input.addEventListener("input", open_);
input.addEventListener("focus", open_);
document.addEventListener("keydown", function(ev){
  if((ev.ctrlKey||ev.metaKey)&&ev.key.toLowerCase()==="k"){
    ev.preventDefault(); input.focus(); input.select();
  }
});
document.addEventListener("click", function(ev){
  if(!box.contains(ev.target) && ev.target!==input) box.classList.remove("show");
});
})();
</script>
</body>
</html>
]]
end

-- ---------------------------------------------------------------------
-- 树形侧边栏(details 折叠,零 JS 依赖)
-- ---------------------------------------------------------------------

local function build_tree(pages, titles)
  local root = { dir = "", children = {} }
  for _, rel in ipairs(pages) do
    local segs = {}
    for seg in rel:gmatch("[^/]+") do segs[#segs + 1] = seg end
    local fname = table.remove(segs)
    local node = root
    for _, d in ipairs(segs) do
      node.children[d] = node.children[d] or { dir = d, children = {} }
      node = node.children[d]
    end
    if fname == "index.md" then
      node.page = rel
    else
      node.children[fname] = { file = rel, leaf = true }
    end
  end
  return root
end

-- 渲染树节点:<details> 折叠;当前页路径展开;当前页高亮
local function render_tree(node, prefix, current_rel, is_open, label_cache, titles)
  local parts = {}
  -- 子项:目录在前,文件在后
  local dirs, files = {}, {}
  for name, child in pairs(node.children) do
    if child.leaf then
      files[#files + 1] = { name = name, child = child }
    else
      dirs[#dirs + 1] = { name = name, child = child }
    end
  end
  table.sort(dirs, function(a, b) return a.name < b.name end)
  table.sort(files, function(a, b)
    return (titles[a.child.file] or a.name) < (titles[b.child.file] or b.name)
  end)
  for _, d in ipairs(dirs) do
    local child = d.child
    local cpath = node.dir == "" and d.name or node.dir .. "/" .. d.name
    local open_attr = is_open[cpath] and " open" or ""
    local link = ""
    if child.page then
      link = string.format('<a href="%s%s">%s</a>', prefix,
        esc_url(child.page:gsub("%.md$", ".html")),
        escape_html(dir_label(cpath, label_cache)))
    else
      link = escape_html(dir_label(cpath, label_cache))
    end
    parts[#parts + 1] = "<details" .. open_attr .. "><summary>" .. link .. "</summary>"
    parts[#parts + 1] = render_tree(child, prefix, current_rel, is_open, label_cache, titles)
    parts[#parts + 1] = "</details>"
  end
  for _, f in ipairs(files) do
    local rel = f.child.file
    local cls = rel == current_rel and ' class="active"' or ""
    parts[#parts + 1] = string.format('<a href="%s%s"%s>%s</a>', prefix,
      esc_url(rel:gsub("%.md$", ".html")), cls,
      escape_html(titles[rel] or f.name))
  end
  return table.concat(parts, "\n")
end

-- ---------------------------------------------------------------------
-- 面包屑 / 本页目录 / 上下页
-- ---------------------------------------------------------------------

local function render_crumbs(rel, titles, label_cache, prefix)
  local segs = {}
  for seg in rel:gmatch("[^/]+") do segs[#segs + 1] = seg end
  local fname = table.remove(segs)
  local parts = {}
  local acc = ""
  for _, d in ipairs(segs) do
    acc = acc == "" and d or acc .. "/" .. d
    local href = prefix .. acc .. "/index.html"
    parts[#parts + 1] = string.format('<a href="%s">%s</a>',
      esc_url(href), escape_html(dir_label(acc, label_cache)))
    parts[#parts + 1] = '<span class="sep">/</span>'
  end
  parts[#parts + 1] = escape_html(titles[rel] or fname)
  return table.concat(parts)
end

-- 本页目录(## 标题;id 与 md_to_html 的 slug 一致)
local function render_toc(md)
  local seen = {}
  local items = {}
  for line in md:gmatch("[^\r\n]+") do
    if line:match("^##%s") then
      local text = line:match("^##%s+(.-)%s*$")
      if text then
        local id = slug(text)
        local k = 2
        while seen[id] do id = slug(text) .. "-" .. k k = k + 1 end
        seen[id] = true
        items[#items + 1] = { id = id, text = text }
      end
    end
  end
  if #items == 0 then return "" end
  local parts = { '<aside class="toc"><div class="toc-title">本页目录</div>' }
  for _, it in ipairs(items) do
    parts[#parts + 1] = string.format('<a href="#%s">%s</a>',
      esc_attr(it.id), escape_html(it.text))
  end
  parts[#parts + 1] = "</aside>"
  return table.concat(parts, "\n")
end

local function render_pager(pages, i, titles, prefix)
  local prev, next = pages[i - 1], pages[i + 1]
  local function cell(p, label)
    if not p then return "<span></span>" end
    return string.format('<a href="%s">%s %s</a>',
      esc_url(prefix .. p:gsub("%.md$", ".html")), label, escape_html(titles[p] or p))
  end
  return cell(prev, "←") .. cell(next, "→")
end

-- ---------------------------------------------------------------------
-- 搜索索引
-- ---------------------------------------------------------------------

-- md -> 检索关键字(小写,去 markdown 语法噪音)
local function search_keywords(md)
  local s = md:lower()
  s = s:gsub("```.-```", " ")
  s = s:gsub("`", " ")
  s = s:gsub("%[([^%]]*)%]%([^%)]*%)", "%1")
  s = s:gsub("[|#*_>%-]", " ")
  s = s:gsub("%s+", " ")
  return s:sub(1, 4000)
end

-- ---------------------------------------------------------------------
-- 示例指令(手写页引用 doc_examples 片段;单一示例来源)
-- <!-- example: <subdir>/<slug> --> -> ```lua <tools/doc_examples/...> ```
-- ---------------------------------------------------------------------

local EXAMPLES_DIR = "tools/doc_examples"

local function inline_examples(md)
  return (md:gsub("<!--%s*example:%s*([%w_/]+)%s*-->", function(slug)
    local fh = io.open(EXAMPLES_DIR .. "/" .. slug .. ".lua", "rb")
    if not fh then
      io.stderr:write("missing example: " .. slug .. "\n")
      return "> ⚠ 缺失示例片段 `" .. slug .. "`(见 tools/doc_examples/)"
    end
    local s = fh:read("*a")
    fh:close()
    s = s:gsub("\r\n", "\n"):gsub("%s+$", "")
    return "```lua\n" .. s .. "\n```"
  end))
end

local function render_search_index(pages, titles, label_cache)
  local parts = { "window.__SEARCH_INDEX__ = [" }
  for _, rel in ipairs(pages) do
    local d = rel:match("^(.*)/[^/]+$") or ""
    local crumb = d ~= "" and dir_label(d, label_cache) or ""
    local md = read_file(SRC .. "/" .. rel)
    parts[#parts + 1] = string.format(
      '{t:%s,u:%s,c:%s,k:%s},',
      js_str(titles[rel] or rel), js_str(rel:gsub("%.md$", ".html")),
      js_str(crumb), js_str(search_keywords(md)))
  end
  parts[#parts + 1] = "];"
  return table.concat(parts, "\n")
end

function js_str(s)
  return '"' .. (s:gsub("\\", "\\\\"):gsub('"', '\\"')
    :gsub("\n", " "):gsub("\r", " ")) .. '"'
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

  local titles = titles_cache(pages)
  local label_cache = {}
  -- 树 + 搜索索引(一次构建)
  local tree = build_tree(pages, titles)
  write_file(OUT .. "/assets/search-index.js", render_search_index(pages, titles, label_cache))
  print("write assets/search-index.js (" .. #pages .. " entries)")

  -- 页位置表(用于 pager)
  local pos = {}
  for i, rel in ipairs(pages) do pos[rel] = i end

  for i, rel in ipairs(pages) do
    local md = read_file(SRC .. "/" .. rel)
    md = inline_examples(md)   -- 手写页的 <!-- example: SLUG --> 展开
    local title = titles[rel]
    local body = md_to_html(md)
    local depth = 0
    for _ in rel:gmatch("/") do depth = depth + 1 end
    -- 当前页所在目录链展开
    local is_open = {}
    local acc = ""
    for seg in rel:gmatch("[^/]+/[^/]+$") do end
    local segs = {}
    for seg in rel:gmatch("[^/]+") do segs[#segs + 1] = seg end
    table.remove(segs)
    for _, d in ipairs(segs) do
      acc = acc == "" and d or acc .. "/" .. d
      is_open[acc] = true
    end
    local prefix = depth > 0 and string.rep("../", depth) or ""
    local sidebar = render_tree(tree, prefix, rel, is_open, label_cache, titles)
    local crumbs = render_crumbs(rel, titles, label_cache, prefix)
    local toc = render_toc(md)
    local pager = render_pager(pages, i, titles, prefix)
    local html = render_page { title = title, body = body, sidebar = sidebar,
      depth = depth, crumbs = crumbs, toc = toc, pager = pager }
    local dst = OUT .. "/" .. rel:gsub("%.md$", ".html")
    mkdirs(dirname(dst))
    write_file(dst, html)
  end
  print(("done: %d pages"):format(#pages))
end

build()
