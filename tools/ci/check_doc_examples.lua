-- tools/ci/check_doc_examples.lua -- 文档示例检查(纯 Lua 5.1 + lfs)
-- 对应 Paddle 的 xdoctest(sampcd_processor):让文档里的示例不是"写完就忘",
-- 而是持续被验证。
--
-- 用法:
--   lua tools/ci/check_doc_examples.lua            # 语法检查(默认,无需 paddle 运行时)
--   lua tools/ci/check_doc_examples.lua --run       # 真实执行(需 paddle 运行时 + libpaddle;本地开发用)
--
-- 说明:示例片段是"每个 API 一个文件"的可执行 Lua,与 API 参考页共享同一份
-- 内容(gen_api_docs 渲染时嵌入页面)。语法检查只编译不执行顶层,保证片段是
-- 合法 Lua;执行检查真的 require paddle 跑通,需要本机装好 paddle.lua 环境。
-- CI 的 docs-site job 默认跑语法检查(ubuntu runner 无 libpaddle,编译要数小时);
-- 执行检查由本地/有 Paddle 环境的 job 跑。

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

-- 语法检查:loadstring 编译片段(不执行顶层),保证是合法 Lua 5.1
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

-- 执行检查:逐个 spawn 子进程真实跑(require paddle)。
-- 需要环境:调用方先设好 PATH(paddle DLL / sol 库 / insight,见
-- build-test/dl-deps/run_docex_check.bat)、LUA_PATH(仓库 lua/ 目录)、
-- LUA_CPATH(paddle_core.dll 所在 build-test/),并指定解释器
-- (默认 luajit;可用 PADDLE_DOCEX_LUA 覆盖)。CI 的 ubuntu runner 无
-- libpaddle,只能跑语法检查模式;执行检查由本地 / 有 Paddle 环境的 job 跑。
local LUA_EXE = os.getenv("PADDLE_DOCEX_LUA") or "luajit"

-- 注意 Lua 5.1/LuaJIT 的 os.execute 返回 **数字退出码**(0=成功),不是布尔;
-- 5.2+ 返回 true/nil/false。两种都要正确判断,否则任何退出码都判 PASS(假绿)。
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
