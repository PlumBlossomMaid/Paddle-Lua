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
-- 可执行示例片段目录(对应 Paddle 的 COPY-FROM:页面示例即测试片段,
-- 由 tools/ci/check_doc_examples.lua 持续验证)
local EXAMPLES_DIR = "tools/doc_examples"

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
  -- dtype.check is a predicate slot (argrule sec.2.3); users pass a dtype
  -- object or a name string, so the public type label is simply "dtype".
  if t:match("dtype%.check") then return "dtype" end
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
        -- 从 os(匹配起点)找:oe 已越过当前 "rule(",从 oe 找会错配到
        -- 下一条 rule(...)(张冠李戴)或找不到(最后一条缺失)
        local _, _, var = src:find("rule%s*%(([%w_]+)%)", os)
        if var and vars[var] then
          push(owner, mname, vars[var])
          di = oe + 1
        else di = oe + 1 end
      else di = oe + 1 end
    else di = oe + 1 end
  end

  -- 3a2) wrapper 形态:<owner>.<name> 是普通函数,函数体 `return <var>(...)`,
  --    且 `local <var> = rule { ... }`(例:top_ops.to_tensor 要先用纯数组
  --    旁路绕开 argrule 的 table-call 解析,规则放在 local 里)。3a 只认
  --    `X.y = rule ...`,这一形态此前整页不会被生成(旧文件停留在历史版本)。
  for vname, entries in pairs(vars) do
    local si = 1
    while true do
      local fs, fe = src:find("function%s+([%w_]+)%.([%w_]+)%s*%(", si)
      if not fs then break end
      local owner, mname = src:sub(fs, fe)
        :match("^function%s+([%w_]+)%.([%w_]+)%s*%(")
      if owner == "M" and mname then
        local next_f = src:find("\nfunction%s+", fe) or #src
        local next_lf = src:find("\nlocal%s+function%s+", fe) or #src
        local body = src:sub(fe, math.min(next_f, next_lf))
        if body:find("return%s+" .. vname .. "%s*%(") then
          push("M", mname, entries)
        end
      end
      si = fe + 1
    end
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
-- 渲染 markdown(每 API 一页,结构对齐 Paddle 官方:标题->签名->参数)
-- ---------------------------------------------------------------------

local function gen_banner(mod)
  return "> 由 `tools/gen/gen_api_docs.lua` 从 `" .. mod.file ..
    "` 的 argrule schema 自动生成。**不要手改** —— 改 API 请改源码再重跑生成器。\n"
end

-- 参数表 markdown(跳过 self)
local function render_params_table(entries)
  local out = { "**参数**\n", "| 参数 | 类型 | 必填 | 默认 | 说明 |",
               "|---|---|---|---|---|" }
  for _, e in ipairs(entries) do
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
  return table.concat(out, "\n")
end

-- 签名(一行;self 跳过;可选参数带 [ ])
-- is_class=true:构造 Class{...} / 方法 Class:name(...);false:顶层函数 name(...)
local function render_signature(prefix, f, is_class)
  local parts = {}
  for _, e in ipairs(f.entries) do
    if e.name ~= "self" then
      local nm = e.name ~= "" and e.name or "?"
      parts[#parts + 1] = e.opt and ("[" .. nm .. "]") or nm
    end
  end
  if is_class and f.name == "_init" then
    return "`" .. prefix .. "{ " .. table.concat(parts, ", ") .. " }`\n"
  end
  if is_class then
    return "`" .. prefix .. ":" .. f.name .. "( " ..
      table.concat(parts, ", ") .. " )`\n"
  end
  return "`" .. prefix .. "." .. f.name .. "( " ..
    table.concat(parts, ", ") .. " )`\n"
end

-- 示例片段(按模块子目录:EXAMPLES_DIR/<ex_dir>/<slug>.lua;不存在则无示例节)。
-- 子目录是必须的:Windows 大小写不敏感,functional 的 relu 会误命中 nn 层的
-- ReLU.lua(且 Linux CI 上大小写敏感会导致 regen 两侧不一致)。
local function load_example(ex_dir, slug)
  if not ex_dir then return nil end
  local fh = io.open(EXAMPLES_DIR .. "/" .. ex_dir .. "/" .. slug .. ".lua", "rb")
  if not fh then return nil end
  local s = fh:read("*a")
  fh:close()
  s = s:gsub("\r\n", "\n"):gsub("%s+$", "")
  return s
end

local function render_example_section(ex_dir, slug)
  local ex = load_example(ex_dir, slug)
  if not ex then return "" end
  return "## 代码示例\n\n```lua\n" .. ex .. "\n```\n"
end

-- 顶层函数页:paddle.zeros / paddle.nn.functional.relu(每函数一页)
local function render_function_page(mod, f)
  local out = {}
  local display = mod.prefix .. "." .. f.name
  out[#out + 1] = "# " .. display .. "\n"
  out[#out + 1] = gen_banner(mod)
  out[#out + 1] = render_signature(mod.prefix, f, false)
  out[#out + 1] = render_params_table(f.entries)
  local ex = render_example_section(mod.ex_dir, f.name)
  if ex ~= "" then out[#out + 1] = ex end
  return table.concat(out, "\n")
end

-- 类页:每类一页(构造签名+参数为主;其余 rule 方法各一节),对齐官方类文档
local function render_class_page(mod, cls_name, funcs)
  local out = {}
  local display = mod.prefix .. "." .. cls_name
  out[#out + 1] = "# " .. display .. "\n"
  out[#out + 1] = gen_banner(mod)
  -- 构造(_init)在最前
  local inits, methods = {}, {}
  for _, f in ipairs(funcs) do
    if f.name == "_init" then inits[#inits + 1] = f
    else methods[#methods + 1] = f end
  end
  if #inits > 0 then
    out[#out + 1] = render_signature(display, inits[1], true)
    out[#out + 1] = render_params_table(inits[1].entries)
  end
  -- 其余方法(如 Optimizer.step)
  for _, f in ipairs(methods) do
    out[#out + 1] = "## " .. f.name .. "\n"
    out[#out + 1] = render_signature(display, f, true)
    out[#out + 1] = render_params_table(f.entries)
  end
  local ex = render_example_section(mod.ex_dir, cls_name)
  if ex ~= "" then out[#out + 1] = ex end
  return table.concat(out, "\n")
end

-- 模块 Overview 索引页(该目录全部 API 的列表,对齐官方 Overview)
local function render_overview(mod_title, api_list, extra_notes)
  local out = {}
  out[#out + 1] = "# " .. mod_title .. "\n"
  out[#out + 1] = "> 由 `tools/gen/gen_api_docs.lua` 自动生成。**不要手改**。\n"
  if #api_list == 0 then
    out[#out + 1] = "_(本模块暂无 argrule 化的导出)_\n"
  else
    out[#out + 1] = "| API | 签名 |"
    out[#out + 1] = "|---|---|"
    for _, a in ipairs(api_list) do
      out[#out + 1] = "| [" .. a.display .. "](" .. a.href .. ") | `" ..
        a.sig .. "` |"
    end
    out[#out + 1] = ""
  end
  if extra_notes then
    for _, n in ipairs(extra_notes) do
      out[#out + 1] = "- " .. n
    end
  end
  return table.concat(out, "\n")
end

-- ---------------------------------------------------------------------
-- 模块配置与构建
-- ---------------------------------------------------------------------

-- out_dir: 该模块 API 输出目录(每 API 一页 + index.md Overview)
-- prefix : API 显示名前缀(如 paddle.nn.functional -> paddle.nn.functional.relu)
local MODULES = {
  { file = "lua/paddle/top_ops.lua",                 out_dir = "api/top",             prefix = "paddle",                    title = "paddle 顶层算子",            ex_dir = "top" },
  { file = "lua/paddle/nn/functional.lua",           out_dir = "api/nn/functional",   prefix = "paddle.nn.functional",      title = "paddle.nn.functional",        ex_dir = "functional" },
  { file = "lua/paddle/nn/initializer.lua",          out_dir = "api/nn/initializer",  prefix = "paddle.nn.initializer",     title = "paddle.nn.initializer",       ex_dir = "initializer" },
  { file = "lua/paddle/nn/layer.lua",                out_dir = "api/nn/layers",       prefix = "paddle.nn",                title = "paddle.nn",                    ex_dir = "nn_layers" },
  { file = "lua/paddle/nn/containers.lua",           out_dir = "api/nn/layers",       prefix = "paddle.nn",                title = "paddle.nn",                    ex_dir = "nn_layers" },
  { file = "lua/paddle/optimizer.lua",               out_dir = "api/optimizer",       prefix = "paddle.optimizer",          title = "paddle.optimizer",            ex_dir = "optimizer" },
  { file = "lua/paddle/io.lua",                      out_dir = "api/io",              prefix = "paddle.io",                 title = "paddle.io",                    ex_dir = "io" },
  { file = "lua/paddle/jit/init.lua",                out_dir = "api/jit",             prefix = "paddle.jit",                title = "paddle.jit",                  ex_dir = "jit" },
  { file = "lua/paddle/utils/download.lua",          out_dir = "api/utils",           prefix = "paddle.utils",              title = "paddle.utils",                ex_dir = "utils" },
  { file = "lua/paddle/utils/cpp_extension.lua",     out_dir = "api/utils",           prefix = "paddle.utils.cpp_extension", title = "paddle.utils.cpp_extension", no_overview = true, ex_dir = "utils" },
  { file = "lua/paddle/vision/transforms/init.lua",  out_dir = "api/vision/transforms", prefix = "paddle.vision.transforms", title = "paddle.vision.transforms",  ex_dir = "vision_transforms" },
  { file = "lua/paddle/vision/models/resnet.lua",    out_dir = "api/vision/models",   prefix = "paddle.vision.models",      title = "paddle.vision.models",        ex_dir = "vision_models" },
  { dir = "lua/paddle/nn/layers",        out_dir = "api/nn/layers",        prefix = "paddle.nn",            title = "paddle.nn",                    ex_dir = "nn_layers" },
  { dir = "lua/paddle/vision/datasets",  out_dir = "api/vision/datasets",  prefix = "paddle.vision.datasets", title = "paddle.vision.datasets",      ex_dir = "vision_datasets",
    -- 无独立 rule 的文件说明(继承类/聚合文件)
    extras = {
      fashion_mnist = "FashionMNIST 继承 MNIST(仅覆写 URL/NAME/FILES)——构造签名见 [MNIST](mnist.html)。",
    } },
}

-- 展开 dir 型模块为每文件一项(init.lua 聚合文件跳过)
local function expand_modules(mods)
  local out = {}
  for _, m in ipairs(mods) do
    if m.file then
      m.extras = m.extras
      out[#out + 1] = m
    else
      local files = scan_dir(m.dir, function(p)
        return p:match("%.lua$") ~= nil and p:match("init%.lua$") == nil
      end)
      for _, f in ipairs(files) do
        out[#out + 1] = {
          file = m.dir .. "/" .. f,
          out_dir = m.out_dir,
          prefix = m.prefix,
          title = m.title,
          ex_dir = m.ex_dir,
          extras = m.extras,
        }
      end
    end
  end
  return out
end

-- 文件名 slug:保留大小写(Paddle 官方 Conv1D 与 conv1d 同目录区分靠大小写)
local function api_slug(name) return name end

-- 签名参数名列表(跳过 self)
local function sig_params(f)
  local t = {}
  for _, e in ipairs(f.entries) do
    if e.name ~= "self" then
      t[#t + 1] = e.name ~= "" and e.name or "?"
    end
  end
  return table.concat(t, ", ")
end

local function build()
  local mods = expand_modules(MODULES)
  -- out_dir -> { api_list, extra_notes }
  local overviews = {}
  local written = 0
  for _, mod in ipairs(mods) do
    local funcs = scan_module(mod.file) or {}
    local dir_out = SRC_WEB .. "/" .. mod.out_dir
    mkdirs(dir_out)
    if not overviews[mod.out_dir] then
      overviews[mod.out_dir] = { api_list = {}, extra_notes = {} }
    end
    local ov = overviews[mod.out_dir]

    -- 按 owner 分组:owner=="M" 顶层函数;类名 -> 类页
    local classes = {}
    for _, f in ipairs(funcs) do
      if f.owner == "M" then
        local slug = api_slug(f.name)
        write_file(dir_out .. "/" .. slug .. ".md", render_function_page(mod, f) .. "\n")
        ov.api_list[#ov.api_list + 1] = {
          display = mod.prefix .. "." .. f.name, href = slug .. ".html",
          sig = f.name .. "( " .. sig_params(f) .. " )",
        }
        written = written + 1
      else
        local c = classes[f.owner]
        if not c then
          c = { owner = f.owner, funcs = {} }
          classes[f.owner] = c
        end
        c.funcs[#c.funcs + 1] = f
      end
    end
    -- 类页(每类一页)
    for _, c in pairs(classes) do
      local slug = api_slug(c.owner)
      write_file(dir_out .. "/" .. slug .. ".md",
        render_class_page(mod, c.owner, c.funcs) .. "\n")
      -- Overview 行:构造签名
      local init_f = nil
      for _, f in ipairs(c.funcs) do
        if f.name == "_init" then init_f = f break end
      end
      local sig = c.owner .. "{ ... }"
      if init_f then
        sig = c.owner .. "{ " .. sig_params(init_f) .. " }"
      end
      ov.api_list[#ov.api_list + 1] = {
        display = mod.prefix .. "." .. c.owner, href = slug .. ".html", sig = sig,
      }
      written = written + 1
    end

    -- dir 型的 extras(无独立 rule 的文件说明)转成 Overview 注记
    if mod.extras then
      for base, note in pairs(mod.extras) do
        ov.extra_notes[#ov.extra_notes + 1] = note
      end
    end
    print(("gen %s: %d funcs -> %s"):format(mod.file, #funcs, mod.out_dir))
  end

  -- 写各目录 Overview 索引页
  for out_dir, ov in pairs(overviews) do
    local title = nil
    for _, mod in ipairs(mods) do
      if mod.out_dir == out_dir and not mod.no_overview then
        title = mod.title
        break
      end
    end
    title = title or (out_dir:match("[^/]+$") or out_dir)
    local d = SRC_WEB .. "/" .. out_dir
    mkdirs(d)
    write_file(d .. "/index.md", render_overview(title, ov.api_list, ov.extra_notes) .. "\n")
  end
  print(("wrote %d API pages + %d overview pages"):format(written,
    (function() local n = 0 for _ in pairs(overviews) do n = n + 1 end return n end)()))
end

build()
