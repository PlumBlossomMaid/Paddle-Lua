-- tools/gen/gen_api_docs.lua -- paddle-lua API 参考生成器(纯 Lua 5.1 子集)
-- 数据源: 各模块源码里 argrule 的 rule{} schema(每条规则带 name/type/opt/
--   default/doc= 字段,等价于 Paddle 的结构化 docstring)。
-- 输出: docs/web/src/api/*.md(站点 API 速查页,再由 gen_site.lua 渲染)。
-- 用法: 仓库根目录执行  lua tools/gen/gen_api_docs.lua
-- 生成物是站点内容,源码才是真身;修改 API 时改源码再重跑本脚本。
--
-- 支持的 rule 形态(覆盖 paddle-lua 手写层的全部用法):
--   A  M.<name> = rule { {name=...}, ... }(...)      内联规则表
--   B  M.<name> = rule(<var>)(...)                    引用 local <var> = { ... }
--   C  <gen>("x") / <gen>("x", "y")                   由生成器函数展开
--      (gen 函数体内含 M[opname] = rule { ... } 或 rule(<var>) 模板)

local lfs = require "lfs"

local SRC_WEB = "docs/web/src"
local API_DIR = SRC_WEB .. "/api"

-- ---------------------------------------------------------------------
-- 基础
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

local function mkdirs(path)
  path = path:gsub("\\", "/")
  local parts, cur = {}, ""
  for seg in path:gmatch("[^/]+") do parts[#parts + 1] = seg end
  local first_drive = parts[1] and parts[1]:match("^%a:$") ~= nil
  for i = 1, #parts do
    if i == 1 and first_drive then cur = parts[i]
    else cur = cur == "" and parts[i] or cur .. "/" .. parts[i] end
    lfs.mkdir(cur)
  end
end

-- 递归收集目录下相对路径(统一 / 分隔),按路径排序(用于目录级模块展开)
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

-- ---------------------------------------------------------------------
-- 源码扫描辅助
-- ---------------------------------------------------------------------

-- 从 start(指向 '{')做花括号配对,正确跳过双引号字符串;返回匹配 '}' 索引
local function match_brace(s, start)
  local depth, in_str, prev = 0, false, ""
  for i = start, #s do
    local ch = s:sub(i, i)
    if in_str then
      if ch == '"' and prev ~= "\\" then in_str = false end
    else
      if ch == '"' then in_str = true
      elseif ch == "{" then depth = depth + 1
      elseif ch == "}" then
        depth = depth - 1
        if depth == 0 then return i end
      end
    end
    prev = ch
  end
  return nil
end

-- 从 start(指向 '(')做小括号配对;返回匹配 ')' 索引
local function match_paren(s, start)
  local depth, in_str, prev = 0, false, ""
  for i = start, #s do
    local ch = s:sub(i, i)
    if in_str then
      if ch == '"' and prev ~= "\\" then in_str = false end
    else
      if ch == '"' then in_str = true
      elseif ch == "(" then depth = depth + 1
      elseif ch == ")" then
        depth = depth - 1
        if depth == 0 then return i end
      end
    end
    prev = ch
  end
  return nil
end

-- 从 start 指向的位置取"表达式"(到同层逗号或指定终止符),花括号感知
local function read_expr(s, start, stopset)
  local i, in_str, prev = start, false, ""
  local depth = 0
  while i <= #s do
    local ch = s:sub(i, i)
    if in_str then
      if ch == '"' and prev ~= "\\" then in_str = false end
    else
      if ch == '"' then in_str = true
      elseif ch == "{" or ch == "(" then depth = depth + 1
      elseif ch == "}" or ch == ")" then
        if depth == 0 then break end
        depth = depth - 1
      elseif depth == 0 and stopset:find(ch, 1, true) then
        break
      end
    end
    prev = ch
    i = i + 1
  end
  return s:sub(start, i - 1):match("^%s*(.-)%s*$"), i
end

-- 解析一条 rule 条目 { name = "...", type = ..., opt = true, default = ..., doc = "..." }
local function parse_rule_entry(body)
  local r = { name = "", type = "", opt = false, default = nil, doc = "" }
  r.name = body:match('name%s*=%s*"([^"]*)"') or ""
  r.doc = body:match('doc%s*=%s*"([^"]*)"') or ""
  r.opt = body:match("opt%s*=%s*true") ~= nil
  local ti = body:find("type%s*=")
  if ti then
    local ts = body:find("=", ti) + 1
    r.type = (read_expr(body, ts, ",}"))
  end
  local di = body:find("default%s*=")
  if di then
    local ds = body:find("=", di) + 1
    r.default = (read_expr(body, ds, ",}"))
  end
  return r
end

-- 解析规则表文本({ ... })为条目列表;也接受 (var) 引用形式(由调用方解析 var)
local function parse_rule_table(table_text)
  local entries = {}
  local inner = table_text
  if inner:sub(1, 1) == "{" then inner = inner:sub(2, #inner - 1) end
  local i = 1
  while i <= #inner do
    local ob = inner:find("{", i)
    if not ob then break end
    local cb = match_brace(inner, ob)
    if not cb then break end
    entries[#entries + 1] = parse_rule_entry(inner:sub(ob + 1, cb - 1))
    i = cb + 1
  end
  return entries
end

-- 类型 humanize(用于显示)
local function humanize_type(t)
  t = (t:gsub("^%s*(.-)%s*$", "%1"))
  if t == "" then return "any" end
  local list = t:match("^argrule%.List%s*[%({]%s*[%({]?%s*argrule%.(%w+)")
  if list then return "list<" .. list .. ">" end
  if t:match("^argrule%.List") then return "list" end
  if t:match("[Ff]unction") then return "function" end
  return (t:gsub("argrule%.", ""))
end

-- ---------------------------------------------------------------------
-- 单文件扫描:返回 { {name, entries} } (按出现顺序)
-- ---------------------------------------------------------------------

local function scan_module(lua_path)
  local src = read_file(lua_path)
  -- 统一去掉行尾 \r(不影响后续匹配,保留结构)
  src = src:gsub("\r\n", "\n")

  -- 1) 收集 local <var> = rule? { ... } 变量表
  --    注意: Lua pattern 的 "rule?" 只让 e 可选(等于 "rul"+"e?"),
  --    所以用两条无捕获 pattern 分别匹配"带 rule"/"不带 rule",取较早者。
  local vars = {}
  local i = 1
  while true do
    local a, ae = src:find("local%s+[%w_]+%s*=%s*rule%s*%{", i)
    local b, be = src:find("local%s+[%w_]+%s*=%s*%{", i)
    local vs, ve
    if a and (not b or a <= b) then vs, ve = a, ae
    elseif b then vs, ve = b, be end
    if not vs then break end
    local vname = src:sub(vs, ve):match("^local%s+([%w_]+)")
    local ob = src:find("{", vs)
    local cb = ob and match_brace(src, ob)
    if vname and ob and cb then
      vars[vname] = parse_rule_table(src:sub(ob, cb))
      i = cb + 1
    else
      i = vs + 1
    end
  end

  -- 2) 收集 generator 函数(local function gen(...) ... 内含规则模板)
  --    两种模板:M[opname] = rule X(M.xxx 形态);Cls._init = rule X(类形态)
  --    两种调用:gen("x") / local X = gen("X", ...)
  local generators = {}
  local gi = 1
  while true do
    local mf = src:find("local%s+function%s+[%w_]+%s*%(", gi)
    if not mf then break end
    local _, ename, fname = src:find("local%s+function%s+([%w_]+)%s*%(", gi)
    if ename then
      local body_start = ename + 1
      local body_end = src:find("\nlocal%s+function", body_start) or #src
      local body = src:sub(body_start, body_end)
      local rob = body:find("M%[opname%]%s*=%s*rule%s*%{")
      local rv = body:find("M%[opname%]%s*=%s*rule%s*%(")
      local cob = body:find("Cls%.[%w_]+%s*=%s*rule%s*%{")
      local crv = body:find("Cls%.[%w_]+%s*=%s*rule%s*%(")
      local rrb = body:find("return%s+rule%s*%{")
      if rob then
        local ob = body:find("{", rob)
        local cb = match_brace(body, ob)
        generators[fname] = { table_text = body:sub(ob, cb), kind = "M" }
      elseif rv then
        local _, _, var = body:find("M%[opname%]%s*=%s*rule%s*%(([%w_]+)%)", rv)
        generators[fname] = { var = var, kind = "M" }
      elseif cob then
        local method = body:match("Cls%.([%w_]+)%s*=%s*rule", cob)
        local ob = body:find("{", cob)
        local cb = match_brace(body, ob)
        generators[fname] = { table_text = body:sub(ob, cb),
          kind = "class", method = method or "_init" }
      elseif crv then
        local method = body:match("Cls%.([%w_]+)%s*=%s*rule", crv)
        local _, _, var = body:find("Cls%.[%w_]+%s*=%s*rule%s*%(([%w_]+)%)", crv)
        generators[fname] = { var = var, kind = "class", method = method or "_init" }
      elseif rrb then
        -- 模板 3: return rule { ... } —— 生成器返回 rule;
        -- 调用点是 M.<name> = gen("name", ...)
        local ob = body:find("{", rrb)
        local cb = match_brace(body, ob)
        generators[fname] = { table_text = body:sub(ob, cb), kind = "returnrule" }
      end
      gi = ename + 1
    else gi = mf + 1 end
  end

  -- 3) 遍历源码,产出 (owner, name, entries) 列表
  local result = {}
  local function push(owner, name, entries)
    if entries and #entries > 0 then
      result[#result + 1] = { owner = owner, name = name, entries = entries }
    end
  end

  -- 3a) 直接 <owner>.<name> = rule ... 定义(owner = M 或类名)
  local di = 1
  while true do
    local mi = src:find("[%w_]+%.[%w_]+%s*=%s*rule%s*[%({]", di)
    if not mi then break end
    local os, oe = src:find("[%w_]+%.[%w_]+%s*=%s*rule%s*[%({]", di)
    if not os then break end
    local decl = src:sub(os, oe)
    local owner = decl:match("^(.-)%.")
    local mname = decl:match("%.(.-)%s*=%s*rule")
    -- owner == "Cls" 是 generator 函数体内的模板占位,由 3b 展开,不在此输出
    if owner and mname and owner ~= "Cls" then
      local brace_pos = src:find("{", oe)
      local paren_pos = src:find("(", oe, true)
      -- 形态 A: rule { ... }
      if brace_pos and (not paren_pos or brace_pos < paren_pos) then
        local cb = match_brace(src, brace_pos)
        if cb then
          push(owner, mname, parse_rule_table(src:sub(brace_pos, cb)))
          di = cb + 1
        else di = oe + 1 end
      -- 形态 B: rule(<var>)
      elseif paren_pos then
        local _, _, var = src:find("rule%s*%(([%w_]+)%)", oe)
        if var and vars[var] then
          push(owner, mname, vars[var])
          di = oe + 1
        else di = oe + 1 end
      else di = oe + 1 end
    else di = oe + 1 end
  end

  -- 3b) generator 调用展开:
  --   kind M/class: <gen>("name"[, ...]) / local X = <gen>("X", ...)
  --   kind returnrule: M.<name> = <gen>("name", ...)(规则来自 return rule{...})
  for fname, tmpl in pairs(generators) do
    local tmpl_entries = nil
    if tmpl.table_text then
      tmpl_entries = parse_rule_table(tmpl.table_text)
    elseif tmpl.var and vars[tmpl.var] then
      tmpl_entries = vars[tmpl.var]
    end
    if tmpl_entries then
      if tmpl.kind == "returnrule" then
        local ci = 1
        while true do
          local s, e, aname = src:find(
            "M%.([%w_]+)%s*=%s*" .. fname .. '%s*%("%s*([%w_]+)"', ci)
          if not s then break end
          if e then
            push("M", aname, tmpl_entries)
            ci = e + 1
          else ci = s + 1 end
        end
      else
        local ci = 1
        while true do
          local call = src:find(fname .. '%s*%("%s*([%w_]+)"', ci)
          if not call then break end
          local _, ecall, gname = src:find(fname .. '%s*%("%s*([%w_]+)"', ci)
          if ecall then
            if tmpl.kind == "class" then
              push(gname, tmpl.method or "_init", tmpl_entries)
            else
              push("M", gname, tmpl_entries)
            end
            ci = ecall + 1
          else ci = call + 1 end
        end
      end
    end
  end

  return result
end

-- ---------------------------------------------------------------------
-- 渲染 markdown
-- ---------------------------------------------------------------------

local function render_module(mod)
  local out = {}
  out[#out + 1] = "# " .. mod.title .. "\n"
  out[#out + 1] = "> 由 `tools/gen/gen_api_docs.lua` 从 `" .. mod.file ..
    "` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。\n"

  if #mod.funcs == 0 then
    if mod.extra then
      out[#out + 1] = mod.extra .. "\n"
    else
      out[#out + 1] = "_(本模块暂无 argrule 化的导出)_\n"
    end
    return table.concat(out, "\n")
  end

  for _, f in ipairs(mod.funcs) do
    -- 显示名: M.foo -> paddle.foo; Class._init -> Class{...}; Class.m -> Class:m
    local display = f.name
    if f.owner ~= "M" then
      if f.name == "_init" then
        display = f.owner .. "{ ... }"
      else
        display = f.owner .. ":" .. f.name
      end
    else
      display = "paddle." .. f.name
    end
    out[#out + 1] = "## " .. display .. "\n"
    -- 签名(一行);self 规则跳过
    local parts = {}
    for _, e in ipairs(f.entries) do
      if e.name ~= "self" then
        local nm = e.name ~= "" and e.name or "?"
        if e.opt then
          parts[#parts + 1] = "[" .. nm .. "]"
        else
          parts[#parts + 1] = nm
        end
      end
    end
    local sig_prefix = f.owner ~= "M" and (f.name == "_init" and f.owner or f.owner .. ":" .. f.name)
      or ("paddle." .. f.name)
    out[#out + 1] = "`" .. sig_prefix .. "( " .. table.concat(parts, ", ") .. " )`\n"
    -- 参数表(跳过 self;其余如 "opt" receiver 按源码如实显示)
    out[#out + 1] = "| 参数 | 类型 | 必填 | 默认 | 说明 |"
    out[#out + 1] = "|---|---|---|---|---|"
    for _, e in ipairs(f.entries) do
      if e.name ~= "self" then
        local typ = humanize_type(e.type)
        local req = e.opt and "" or "✓"
        local def = e.default ~= nil and e.default:gsub("^nil$", "") or ""
        local doc = e.doc:gsub("|", "\\|")
        out[#out + 1] = "| `" .. (e.name ~= "" and e.name or "?") .. "` | `" ..
          typ .. "` | " .. req .. " | `" .. def .. "` | " .. doc .. " |"
      end
    end
    out[#out + 1] = ""
  end
  return table.concat(out, "\n")
end

-- ---------------------------------------------------------------------
-- 模块配置与构建
-- ---------------------------------------------------------------------

local MODULES = {
  { file = "lua/paddle/top_ops.lua",               out = "api/top.md",               title = "paddle 顶层算子" },
  { file = "lua/paddle/nn/functional.lua",         out = "api/nn/functional.md",     title = "paddle.nn.functional" },
  { file = "lua/paddle/optimizer.lua",             out = "api/optimizer.md",         title = "paddle.optimizer" },
  { file = "lua/paddle/io.lua",                    out = "api/io.md",                title = "paddle.io" },
  { file = "lua/paddle/jit/init.lua",              out = "api/jit.md",                title = "paddle.jit" },
  { file = "lua/paddle/utils/download.lua",        out = "api/utils/download.md",    title = "paddle.utils.download" },
  { file = "lua/paddle/utils/cpp_extension.lua",   out = "api/utils/cpp_extension.md", title = "paddle.utils.cpp_extension" },
  { file = "lua/paddle/vision/transforms/init.lua", out = "api/vision/transforms.md", title = "paddle.vision.transforms" },
  { file = "lua/paddle/vision/models/resnet.lua",  out = "api/vision/models.md",     title = "paddle.vision.models" },
  { dir = "lua/paddle/nn/layers",        out_dir = "api/nn/layers",        title_prefix = "paddle.nn." },
  { dir = "lua/paddle/vision/datasets", out_dir = "api/vision/datasets",  title_prefix = "paddle.vision.datasets.",
    -- 无独立 rule 的文件的手写说明(继承类/聚合文件)
    extras = {
      fashion_mnist = "FashionMNIST 继承 MNIST(仅覆写 URL/NAME/FILES,其余同 MNIST)——构造签名见 [MNIST](mnist.html)。",
    } },
}

-- 展开 dir 型模块为每文件一项(init.lua 聚合文件跳过)
local function expand_modules(mods)
  local out = {}
  for _, m in ipairs(mods) do
    if m.file then
      out[#out + 1] = m
    else
      local files = scan_dir(m.dir, function(p)
        return p:match("%.lua$") ~= nil and p:match("init%.lua$") == nil
      end)
      for _, f in ipairs(files) do
        local base = f:match("([^/]+)%.lua$")
        out[#out + 1] = {
          file = m.dir .. "/" .. f,
          out = m.out_dir .. "/" .. base .. ".md",
          title = m.title_prefix .. base,
          extra = m.extras and m.extras[base] or nil,
        }
      end
    end
  end
  return out
end

local function build()
  mkdirs(API_DIR)
  for _, mod in ipairs(expand_modules(MODULES)) do
    local funcs = scan_module(mod.file)
    funcs = funcs or {}
    local full = { file = mod.file, title = mod.title, out = mod.out,
      funcs = funcs, extra = mod.extra }
    local md = render_module(full)
    local dst = SRC_WEB .. "/" .. mod.out
    local d = dst:match("^(.*)/[^/]+$")
    if d then mkdirs(d) end
    write_file(dst, md .. "\n")
    print(("gen %s: %d funcs -> %s"):format(mod.file, #funcs, mod.out))
  end
end

build()
