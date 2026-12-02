-- lua/paddle/utils/cpp_extension.lua -- paddle.utils.cpp_extension (P16)
-- JIT-compile a user C++ custom-op into a DLL and hand back a table of
-- callables, one per registered operator. Contract: api/utils.md sec 2.x
-- design: plan/modules/16-cpp-extension.md sec 3.
--
--   local ops = paddle.utils.cpp_extension.load{
--     name = "my_relu",
--     sources = { "my_relu.cc" },        -- absolute or CWD-relative
--     verbose = false,                   -- stream the compiler log
--   }
--   local y = ops.my_relu(x)             -- positional inputs -> {out...}
--
-- Pipeline (mirrors upstream cpp_extension.load, python/paddle/utils/
-- cpp_extension/cpp_extension.py:1637-1785; toolchain/hash parts:
-- extension_utils.py):
--   1. probe the host toolchain (MSVC vs clang++) and the Paddle build
--      tree (include/lib baseline, the SAME one paddle_core.dll links)
--   2. compute a cache key = md5(source contents + paddle version +
--      compiler path + flags); skip the compile on a cache hit
--   3. clang++/cl.exe JIT-compile sources into a shared object
--   4. core.load_custom_op(dso)  -- registers custom_op.<name> + legacy
--   5. return { <op_name> = callable } for every newly registered op;
--      each callable forwards to core.custom_op_run (the C ABI executor,
--      custom_op.cc, 16-cpp-extension.md sec 3.2 step 6)
--
-- Host-only linking rule (measured 2026-11-02): the produced DLL links
-- against the ALREADY-LOADED host Paddle (phi.lib + paddle_core.lib),
-- NEVER a second full Paddle -- a second copy re-registers common.dll's
-- shared flag registry and dies with "flag multiple definition io.cc"
-- (flags_native.cc:309).
--
-- Lua 5.1 subset (C3). Compile-side uses os.execute (cmd), the same path
-- manual build_test_custom_relu.cmd takes.

local rule = require "argrule.rule"
local md5 = require "paddle.utils.md5"

local M = {}

-- ---------------------------------------------------------------------
-- 1. Environment probes
-- ---------------------------------------------------------------------

local function exists(p)
  local f = io.open(p, "rb")
  if f then f:close() return true end
  return false
end

-- io.open cannot open a DIRECTORY (LuaJIT returns nil); probe existence
-- via the shell instead (cmd /c if exist works for both files and dirs).
-- cmd's echo output trails a space AND CRLF; trim all whitespace before
-- comparing.
local function exists_dir(p)
  local probe = io.popen('cmd /c if exist "' .. p .. '" echo 1 2>nul')
  if not probe then return false end
  local line = probe:read("*l")
  probe:close()
  return line ~= nil and line:gsub("%s", "") == "1"
end

-- Paddle source root (PADDLE_ROOT env, fallback common dev location).
local function paddle_root()
  local r = os.getenv("PADDLE_ROOT")
  if r and r ~= "" and exists_dir(r) then return r end
  if exists_dir("E:\\code\\Paddle") then return "E:\\code\\Paddle" end
  error("paddle.utils.cpp_extension: set PADDLE_ROOT to the Paddle "
        .. "source root (it has a build-*/build.ninja)", 3)
end

-- Paddle build dir: PADDLE_BUILD_DIR env, else the first build-* under
-- the root that has build.ninja (FindLibPaddle.cmake sec.2 discovery).
local function paddle_build_dir(root)
  local b = os.getenv("PADDLE_BUILD_DIR")
  if b and b ~= "" and exists(b .. "\\build.ninja") then return b end
  local probe = io.popen(
    "cmd /c dir /b /ad " .. root .. "\\build-* 2>nul")
  if probe then
    for line in probe:lines() do
      local d = root .. "\\" .. line:gsub("\r$", "")
      if exists(d .. "\\build.ninja") then
        probe:close()
        return d
      end
    end
    probe:close()
  end
  error("paddle.utils.cpp_extension: no build-*/build.ninja under "
        .. root .. " (set PADDLE_BUILD_DIR to override)", 3)
end

-- Locate nvcc for .cu sources (CUDA_PATH\bin -> where nvcc). Returns nil
-- when no CUDA toolkit is on the machine; compile() only errors when a
-- .cu source actually needs it (16-cpp-extension: CUDA path).
local _nvcc
local function find_nvcc()
  if _nvcc ~= nil then return _nvcc end
  local cands = {}
  local cp = os.getenv("CUDA_PATH")
  if cp and cp ~= "" then cands[#cands + 1] = cp .. "\\bin\\nvcc.exe" end
  local p = io.popen("where nvcc 2>nul")
  if p then
    for line in p:lines() do
      cands[#cands + 1] = (line:gsub("\r$", ""))
    end
    p:close()
  end
  for _, c in ipairs(cands) do
    if exists(c) then
      _nvcc = c
      return _nvcc
    end
  end
  return nil
end

-- The MSVC vcvars64.bat. Order: VCVARS64 env override -> vswhere
-- -> common VS install paths (16/17/18 Community/Professional/Enterprise).
local function find_vcvars()
  local v = os.getenv("VCVARS64")
  if v and v ~= "" and exists(v) then return v end
  local candidates = {
    "C:\\Program Files (x86)\\Microsoft Visual Studio\\Installer"
      .. "\\vswhere.exe",
    "C:\\Program Files\\Microsoft Visual Studio\\Installer\\vswhere.exe",
  }
  for _, vswhere in ipairs(candidates) do
    if exists(vswhere) then
      local p = io.popen('"' .. vswhere
        .. '" -latest -products * -property installationPath 2>nul')
      if p then
        local line = p:read("*l")
        p:close()
        if line and line ~= "" then
          local bat = line .. "\\VC\\Auxiliary\\Build\\vcvars64.bat"
          if exists(bat) then return bat end
        end
      end
    end
  end
  for _, year in ipairs({ "18", "17", "16" }) do
    for _, flavor in ipairs({ "Community", "Professional", "Enterprise" }) do
      local base = "C:\\Program Files\\Microsoft Visual Studio\\"
        .. year .. "\\" .. flavor
      local bat = base .. "\\VC\\Auxiliary\\Build\\vcvars64.bat"
      if exists(bat) then return bat end
    end
  end
  error("paddle.utils.cpp_extension: MSVC not found (needs Visual Studio "
        .. "2017+; set VCVARS64 to its vcvars64.bat)", 3)
end

-- The include baseline that paddle_capi itself compiles with (extracted
-- from build.ninja INCLUDES, FindLibPaddle.cmake sec.3). Mirrors
-- build_test_custom_relu.cmd; paths verified 2026-11-02.
local function paddle_include_dirs(root, build)
  return {
    root,                                                   -- paddle/
    build,                                                  -- build root
    build .. "\\third_party\\install\\gflags\\include",
    build .. "\\third_party\\install\\glog\\include",
    root .. "\\third_party\\eigen3",
    root .. "\\third_party\\threadpool",
    root .. "\\third_party\\dlpack\\include",
    build .. "\\third_party\\install\\xxhash\\include",
    build .. "\\third_party\\install\\warpctc\\include",
    build .. "\\third_party\\install\\warprnnt\\include",
    build .. "\\third_party\\install\\utf8proc\\include",
    build .. "\\third_party\\install\\mklml\\include",
    build .. "\\third_party\\install\\onednn\\include",
    build .. "\\third_party\\install\\protobuf\\include",
    root .. "\\third_party\\nlohmann_json\\include",
    build .. "\\third_party\\install\\yaml-cpp\\include",
    build .. "\\third_party\\pybind\\src\\extern_pybind\\include",
    build .. "\\third_party\\install\\libuv\\include",
    build .. "\\third_party\\install\\cryptopp\\include",
    build .. "\\third_party\\pocketfft\\src",
    build .. "\\third_party\\dirent\\src\\extern_dirent\\include",
  }
end

-- Compile-time defines (build.ninja DEFINES for paddle_capi, the same
-- macro set the kernel/host requires). `interface`-macro hazard dodged by
-- WIN32_LEAN_AND_MEAN (msvcrt's #define interface struct vs the pir
-- interface() method, measured 2026-11-02).
local function paddle_defines()
  return {
    "-DEIGEN_STRONG_INLINE=inline",
    "-DGLOG_NO_ABBREVIATED_SEVERITIES",
    "-DGOOGLE_GLOG_DLL_DECL=",
    "-DNOMINMAX",
    "-DPADDLE_DISABLE_PROFILER",
    "-DPADDLE_DLL_INFERENCE",
    "-DPADDLE_NO_PYTHON",
    "-DPADDLE_VERSION=3.5.0.dev20260803",
    "-DPADDLE_WITH_AVX",
    "-DPADDLE_WITH_CRYPTO",
    "-DPADDLE_WITH_DNNL",
    "-DPADDLE_WITH_MKLML",
    "-DPADDLE_WITH_POCKETFFT",
    "-DPADDLE_WITH_SSE3",
    "-DPHI_SHARED",
    "-DSTATIC_IR",
    "-DUTF8PROC_STATIC",
    "-DWIN32_LEAN_AND_MEAN",
  }
end

-- Link baseline: the ALREADY-LOADED host Paddle (phi.dll import lib +
-- paddle_core.dll import lib). Never paddle_inference.lib / a second
-- full Paddle (flags_native.cc:309 double registration, measured).
local function paddle_link_libs(root, build)
  local phi = build .. "\\paddle\\phi\\phi.lib"
  if not exists(phi) then
    error("paddle.utils.cpp_extension: phi.lib not found at " .. phi, 3)
  end
  -- paddle_core.lib lives in OUR build dir (the paddle-lua repo's build):
  -- PADDLE_LUA_BUILD env, else the CWD (smokes run from the repo root),
  -- else common dev names. ipairs dies on a leading nil (t[1]=nil ends
  -- the walk), so build the candidate list with add() -- a nil first
  -- element would silently iterate zero candidates.
  local cwd = (io.popen("cd"):read("*l") or ""):gsub("%s", "")
  local pd_core_lib
  local cands = {}
  local function add(c)
    if c and c ~= "" then cands[#cands + 1] = c end
  end
  add(os.getenv("PADDLE_LUA_BUILD"))
  add(cwd .. "\\build-test\\paddle_core.lib")
  add(cwd .. "\\build\\paddle_core.lib")
  add("build-test\\paddle_core.lib")
  add("build\\paddle_core.lib")
  for _, cand in ipairs(cands) do
    -- PADDLE_LUA_BUILD may be the build DIR (docstring says so) or a full
    -- .lib path (older smokes); normalize dirs by appending the lib name
    -- so a GPU host (build-test-cuda) resolves its own paddle_core.lib
    -- instead of silently linking the CPU build-test one (2026-11-28).
    local lib = cand
    if not lib:match("%.lib$") then lib = lib .. "\\paddle_core.lib" end
    if exists(lib) then pd_core_lib = lib break end
  end
  if not pd_core_lib then
    error("paddle.utils.cpp_extension: paddle_core.lib not found "
          .. "(set PADDLE_LUA_BUILD to your paddle-lua build dir)", 3)
  end
  return { phi, pd_core_lib }
end

-- Build directory for JIT products: PADDLE_EXTENSION_DIR env, else the
-- paddle-lua build dir (cache lives alongside the host .dll).
local function extension_dir()
  local d = os.getenv("PADDLE_EXTENSION_DIR")
  if d and d ~= "" then return d end
  local cwd = (io.popen("cd"):read("*l") or ""):gsub("%s", "")
  local cands = {}
  local function add(c)
    if c and c ~= "" then cands[#cands + 1] = c end
  end
  add(os.getenv("PADDLE_LUA_BUILD"))
  add(cwd .. "\\build-test")
  add("build-test")
  for _, cand in ipairs(cands) do
    if exists(cand .. "\\paddle_core.dll") then return cand end
  end
  -- fall back to CWD (creates the cache next to wherever we run)
  return cwd
end

-- ---------------------------------------------------------------------
-- 2. Cache key
-- ---------------------------------------------------------------------

local function read_file(path)
  local f = io.open(path, "rb")
  if not f then return nil end
  local content = f:read("*a")
  f:close()
  return content
end

-- Hash the sources + everything that changes the product (compiler path,
-- paddle version, defines). Source paths resolve to absolute so the key
-- is location-independent.
local _core_version
local function paddle_version()
  if not _core_version then
    local c = require "paddle_core"
    _core_version = tostring(c.version())
  end
  return _core_version
end

-- The host compiler identity, folded into the cache key (16-cpp-extension
-- sec 4 pit 1): a DLL built by one compiler can ABI-mismatch the host, so
-- a DIFFERENT compiler must never hit the same cache slot as an older one.
-- find_vcvars() is vswhere-probed (slow), so memoize it.
local _vcvars
local function compiler_id()
  if _vcvars == nil then
    _vcvars = find_vcvars()
  end
  return _vcvars
end

local function cache_key(name, sources, toolchain)
  -- PADDLE_VCVARS_TOOLSET belongs in the key: 14.52 vs 14.44 products are
  -- ABI-family-compatible but the CUDA path only builds under 14.44
  -- (cudafe++ dies on 14.52), so a toolset switch must not reuse a slot.
  local parts = { name, paddle_version(), toolchain, compiler_id(),
                  os.getenv("PADDLE_VCVARS_TOOLSET") or "" }
  for _, p in ipairs(sources) do
    local content = read_file(p)
    if not content then
      error("paddle.utils.cpp_extension: source not found: " .. p, 3)
    end
    parts[#parts + 1] = md5.sumhexa(content)
  end
  for _, d in ipairs(paddle_defines()) do parts[#parts + 1] = d end
  return md5.sumhexa(table.concat(parts))
end

-- PE header MajorLinkerVersion of a DLL (offset: MZ@0, e_lfanew u32 @
-- 0x3C, PE sig 4, COFF 20, OptionalHeader Magic u16 -> byte +26). MSVC
-- link.exe -> 14; MinGW ld -> 2. Returns nil for a non-PE file.
local function pe_linker_major(path)
  local f = io.open(path, "rb")
  if not f then return nil end
  local head = f:read(0x40)
  if not head or head:sub(1, 2) ~= "MZ" then
    f:close()
    return nil
  end
  local b1, b2, b3, b4 = head:byte(0x3D, 0x40)
  local ne = b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
  f:seek("set", ne + 4 + 20 + 2)
  local mj = f:read(1)
  f:close()
  if not mj then return nil end
  return mj:byte()
end

-- The host's own linker major (paddle_core.dll IS the in-process Paddle).
-- This is the ABI baseline every loaded extension DLL must match.
local _host_linker
local function host_linker_major()
  if _host_linker == nil then
    local host = extension_dir() .. "\\paddle_core.dll"
    _host_linker = pe_linker_major(host)
  end
  return _host_linker
end

-- Reject a product DLL whose linker family differs from the host BEFORE
-- LoadLibrary -- a mismatched toolchain crashes with no clue otherwise
-- (16-cpp-extension sec 4 pit 1). Only the family (major) is compared:
-- MSVC minor bumps stay ABI-compatible, so 14.29 vs 14.50 must pass.
local function abi_check(dll)
  local host = host_linker_major()
  local prod = pe_linker_major(dll)
  if prod == nil then
    error("paddle.utils.cpp_extension: " .. dll
          .. " is not a PE DLL (cannot verify ABI)", 3)
  end
  if host ~= nil and prod ~= host then
    error("paddle.utils.cpp_extension: " .. dll
          .. " was built with linker major " .. prod
          .. " but the host Paddle (paddle_core.dll) uses linker major "
          .. host .. " -- different compiler toolchain. Rebuild it with "
          .. "the same MSVC as the host, or clear the extension cache.",
          3)
  end
end

-- ---------------------------------------------------------------------
-- 3. Compile driver
-- ---------------------------------------------------------------------

-- Resolve CWD-relative source paths to absolute.
local function absolute_cwd(p)
  if p:match("^[A-Za-z]:[/\\]") or p:sub(1, 1) == "/" then return p end
  local cwd = io.popen("cd"):read("*l") or "."
  return cwd .. "\\" .. p
end

-- Compile `name` sources -> extension DLL. Returns (dll_path, error).
local function compile(name, sources, extra_cxx_cflags, verbose)
  local root = paddle_root()
  local build = paddle_build_dir(root)
  local incs, libs = paddle_include_dirs(root, build), paddle_link_libs(root, build)

  local out_dir = extension_dir()
  -- .cu sources need nvcc + the CUDA-flavoured Paddle build tree
  -- (16-cpp-extension CUDA acceptance, 2026-11-28). Arch mirrors the
  -- installed GPU (P620 = sm_61); PADDLE_CUDA_ARCH overrides.
  local has_cu = false
  for _, p in ipairs(sources) do
    if p:match("%.cu$") then has_cu = true break end
  end
  local nvcc, cuda_root
  local cuda_defs, cuda_incs, cuda_libs = "", {}, {}
  local cuda_arch = os.getenv("PADDLE_CUDA_ARCH") or "sm_61"
  if has_cu then
    nvcc = find_nvcc()
    if not nvcc then
      return nil, "a .cu source needs nvcc (set CUDA_PATH or put "
        .. "nvcc.exe on PATH)"
    end
    cuda_root = nvcc:match("^(.*)[/\\]bin[/\\]nvcc%.exe$")
      or nvcc:match("^(.*)[/\\]nvcc%.exe$") or ""
    cuda_defs = " -DPADDLE_WITH_CUDA"
    cuda_incs = { cuda_root .. "\\include" }
    cuda_libs = { cuda_root .. "\\lib\\x64\\cudart.lib" }
  end
  local toolchain = root .. "\\" .. build
  if has_cu then
    -- a different nvcc/arch produces a different (incompatible) product
    toolchain = toolchain .. "|" .. nvcc .. "|" .. cuda_arch
  end
  local key = cache_key(name, sources, toolchain)
  local dll = out_dir .. "\\" .. name .. "_" .. key:sub(1, 12) .. ".dll"
  if exists(dll) then
    -- cache hit: nothing to compile
    return dll, nil
  end

  -- Drop stale products with the same name prefix (sources changed).
  local stale = io.popen("cmd /c dir /b " .. out_dir .. "\\" .. name
                         .. "_*.dll 2>nul")
  if stale then
    for line in stale:lines() do
      -- dir /b lines carry a trailing \r (CRLF); os.remove would then
      -- look for a filename with a stray CR and silently fail
      os.remove(out_dir .. "\\" .. line:gsub("\r$", ""))
    end
    stale:close()
  end

  local vcvars = find_vcvars()
  local defs = table.concat(paddle_defines(), " ")
  local inc_args = {}
  -- quote every path: CUDA lives under "C:\Program Files\..." and an
  -- unquoted -I splits into extra input files (measured 2026-11-28)
  for _, d in ipairs(incs) do inc_args[#inc_args + 1] = '-I"' .. d .. '"' end
  for i, p in ipairs(sources) do
    sources[i] = absolute_cwd(p)
  end
  local cflags_extra = extra_cxx_cflags and table.concat(extra_cxx_cflags, " ")
                         or ""

  local log = out_dir .. "\\" .. name .. "_" .. key:sub(1, 12) .. ".log"
  local obj_prefix = out_dir .. "\\" .. name .. "_" .. key:sub(1, 12)

  -- The SAME recipe build_test_custom_relu.cmd uses (measured): vcvars
  -- for the MSVC env (std headers/CRT), each source .cc -> .obj, then
  -- link the .objs into one DLL. /Fo cannot be shared across multiple
  -- sources (D8036), so per-source .obj paths. The whole thing is a
  -- temp .cmd file run with cmd /c: chaining multi-line commands with
  -- "&&" inside one quoted cmd /c string breaks on the nested quotes of
  -- vcvars64.bat's path (measured 2026-11-02 -- later commands escape
  -- the outer quote and run without the MSVC env, exit 255, empty log).
  -- vcvars toolset override: nvcc rejects MSVC >= 14.52 (CUDA 12.x dies
  -- in cudafe++, project memory), while the GPU paddle_core.dll was
  -- built with the v143 14.44 side-by-side toolset. Set
  -- PADDLE_VCVARS_TOOLSET=14.44 for .cu builds (2026-11-28).
  local vc = 'call "' .. vcvars .. '"'
  local vs_ver = os.getenv("PADDLE_VCVARS_TOOLSET")
  if vs_ver and vs_ver ~= "" then
    vc = vc .. " -vcvars_ver=" .. vs_ver
  end
  vc = vc .. " >nul 2>nul"
  local script_lines = { "@echo off", vc }
  for _, p in ipairs(sources) do
    local base = p:match("([^/\\]+)$"):gsub("%.", "_")
    if p:match("%.cu$") then
      -- nvcc: host flags ride -Xcompiler (one quoted cl-style token);
      -- the CUDA include dir joins the Paddle baseline includes
      local cinc = {}
      for _, d in ipairs(incs) do cinc[#cinc + 1] = '-I"' .. d .. '"' end
      for _, d in ipairs(cuda_incs) do cinc[#cinc + 1] = '-I"' .. d .. '"' end
      script_lines[#script_lines + 1] =
        '"' .. nvcc .. '" -c -std=c++17 -arch=' .. cuda_arch
        .. ' -Xcompiler "/nologo /O2 /EHsc /bigobj /MT"'
        .. cuda_defs .. " " .. defs
        .. " " .. table.concat(cinc, " ")
        .. cflags_extra .. " " .. p
        .. ' -o "' .. obj_prefix .. "_" .. base .. '.obj"'
    else
      script_lines[#script_lines + 1] =
        "cl /nologo /c /O2 /EHsc /std:c++17 /MT /bigobj "
        .. defs .. " " .. table.concat(inc_args, " ")
        .. cflags_extra .. " " .. p
        .. ' /Fo:' .. obj_prefix .. "_" .. base .. ".obj"
    end
  end
  local objs = {}
  for _, p in ipairs(sources) do
    local base = p:match("([^/\\]+)$"):gsub("%.", "_")
    objs[#objs + 1] = obj_prefix .. "_" .. base .. ".obj"
  end
  -- cudart joins the link line for .cu products (the host Paddle already
  -- carries its own; the extension DLL needs its own import for the
  -- __cudaRegisterLinkedBinary et al stubs nvcc emits)
  local link_libs = {}
  -- quote lib paths: cudart lives under "C:\Program Files\..." (measured
  -- 2026-11-28: unquoted, cl eats the path fragments as source files)
  for _, l in ipairs(libs) do link_libs[#link_libs + 1] = '"' .. l .. '"' end
  for _, l in ipairs(cuda_libs) do link_libs[#link_libs + 1] = '"' .. l .. '"' end
  local obj_args = {}
  for _, o in ipairs(objs) do obj_args[#obj_args + 1] = '"' .. o .. '"' end
  script_lines[#script_lines + 1] =
    "cl /nologo /LD "
    .. table.concat(obj_args, " ")
    .. ' /Fe:"' .. dll .. '" ' .. table.concat(link_libs, " ")
  local script = out_dir .. "\\" .. name .. "_" .. key:sub(1, 12) .. ".cmd"
  local sf = io.open(script, "w")
  sf:write(table.concat(script_lines, "\r\n"))
  sf:close()
  local wrapped = 'cmd /c "' .. script .. ' 1>"' .. log .. '" 2>&1"'
  if verbose then
    print("paddle.utils.cpp_extension: compiling " .. #sources
          .. " source(s) -> " .. dll)
  end
  local rc = os.execute(wrapped)
  os.remove(script)
  if rc ~= 0 and rc ~= true then
    local tail = read_file(log) or ""
    -- last ~1.5KB of the log is the actionable part
    if #tail > 1500 then tail = tail:sub(-1500) end
    return nil, "compile failed (exit " .. tostring(rc)
      .. "); log tail:\n" .. tail
  end
  if not exists(dll) then
    return nil, "compile produced no " .. dll .. "\n" .. (read_file(log) or "")
  end
  return dll, nil
end

-- ---------------------------------------------------------------------
-- 4. load{} face
-- ---------------------------------------------------------------------

-- Build the sol-layer attr table ({ type = code, value = .., len = .. })
-- from the parallel arrays. Value must be a Lua NUMBER/string (the sol
-- binding converts by type code); vector attrs pass a 1-based Lua array.
-- Declared BEFORE op_run -- Lua locals bind from their declaration
-- onward (measured 2026-11-02).
local function build_attr_table(attr_types, attr_values, attr_lens)
  local t = {}
  for i = 1, #attr_types do
    t[i] = { type = attr_types[i], value = attr_values[i],
             len = attr_lens[i] }
  end
  return t
end

-- core.custom_op_run is resolvable only after paddle is initialized; do
-- it lazily so require "paddle.utils.cpp_extension" never forces the
-- runtime up. NOTE: must be declared BEFORE op_callable below -- a local
-- is only visible from its declaration onward (Lua scoping), and a
-- function defined earlier would see the GLOBAL op_run instead.
local core
local function op_run(op_type, inputs, attr_types, attr_values, attr_lens)
  if not core then core = require "paddle_core" end
  if #attr_types == 0 then
    return core.custom_op_eager_run(op_type, inputs)
  end
  return core.custom_op_eager_run(op_type, inputs,
                                  build_attr_table(attr_types, attr_values,
                                                   attr_lens))
end

-- Map a paddle attr type string ("bool", "int", "int64_t", "float",
-- "double", "std::string", "std::vector<int>", ...) to the pd_attr_type
-- code it needs (paddle_c.h Group 14 enum order).
local ATTR_CODE = {
  ["bool"] = 0,               -- PD_ATTR_BOOL
  ["int"] = 1,                -- PD_ATTR_INT
  ["float"] = 2,              -- PD_ATTR_FLOAT
  ["double"] = 3,             -- PD_ATTR_DOUBLE
  ["int64_t"] = 4,            -- PD_ATTR_INT64
  ["std::string"] = 5,        -- PD_ATTR_STRING
  ["std::vector<int>"] = 6,   -- PD_ATTR_VEC_INT
  ["std::vector<float>"] = 7, -- PD_ATTR_VEC_FLOAT
  ["std::vector<int64_t>"] = 8, -- PD_ATTR_VEC_INT64
  ["std::vector<std::string>"] = 9, -- PD_ATTR_VEC_STRING
}

-- Attr -> one (code, value, len) triple. Vector attrs pass a 1-based
-- Lua array; everything else a plain number/string (sol converts).
local function attr_triple(a, v, op_type)
  -- ParseAttrStr hands back " int64_t" (leading space survives the
  -- split on ':') -- trim before the type map lookup.
  local atype = a.type:gsub("^%s+", ""):gsub("%s+$", "")
  local code = ATTR_CODE[atype]
  if code == nil then
    error("paddle.utils.cpp_extension: attr '" .. a.name
          .. "' of op '" .. op_type .. "' has unsupported type '"
          .. a.type .. "'", 4)
  end
  local len = 1
  if code >= 6 then  -- vector attrs
    if type(v) ~= "table" then
      error("paddle.utils.cpp_extension: attr '" .. a.name .. "' of op '"
            .. op_type .. "' needs a Lua array (1-based) for type '"
            .. a.type .. "'", 4)
    end
    len = #v
  end
  return code, v, len
end

local function attr_names(meta)
  local names = {}
  for _, a in ipairs(meta.attrs) do names[#names + 1] = a.name end
  return table.concat(names, ", ")
end

-- Named-attrs path: t has attr_name keys. Missing attrs error here with
-- the full op signature (actionable, mirrors the C ABI error text).
local function collect_named_attrs(meta, t, op_type)
  local types, values, lens = {}, {}, {}
  for _, a in ipairs(meta.attrs) do
    local v = t[a.name]
    if v == nil then
      error("paddle.utils.cpp_extension: op '" .. op_type
            .. "' missing required attr '" .. a.name .. "' ("
            .. a.type .. ")", 4)
    end
    local code, val, len = attr_triple(a, v, op_type)
    types[#types + 1] = code
    values[#values + 1] = val
    lens[#lens + 1] = len
  end
  return types, values, lens
end

-- Positional-attrs path: attrs arrive after the inputs, in declaration
-- order (mirrors the upstream C++ call signature).
local function collect_positional_attrs(meta, args, start, op_type)
  local types, values, lens = {}, {}, {}
  for i, a in ipairs(meta.attrs) do
    local v = args[start + i - 1]
    if v == nil then
      error("paddle.utils.cpp_extension: op '" .. op_type
            .. "' expects " .. #meta.inputs .. " input(s) and "
            .. #meta.attrs .. " attr(s) in order (" .. attr_names(meta)
            .. ")", 4)
    end
    local code, val, len = attr_triple(a, v, op_type)
    types[#types + 1] = code
    values[#values + 1] = val
    lens[#lens + 1] = len
  end
  return types, values, lens
end

-- Build a callable for one registered op. The signature comes from
-- core.custom_op_meta(op_type) (paddle_c.h Group 14): the first N args
-- are positional tensors (schema inputs, declaration order), the rest
-- bind the op's attrs. Two call forms (D15 _wrap three-mode):
--   ops.op(x1, .., xn, attr1, .., attrm)   positional attrs
--   ops.op{ x1, .., xn, attr_name = v.. }  named attrs (single table)
-- Attr values are marshalled into C ABI arrays; vector attrs take a Lua
-- array (1-based). One output -> Tensor; many -> array (layer:forward).
-- NOTE: declared AFTER all helpers -- a local is only visible from its
-- declaration onward, and helpers referenced in this closure would read
-- as globals otherwise (measured 2026-11-02).
local op_meta_cache = {}
local function op_callable(op_type)
  return function(...)
    if not core then core = require "paddle_core" end
    local meta = op_meta_cache[op_type]
    if not meta then
      meta = core.custom_op_meta(op_type)
      op_meta_cache[op_type] = meta
    end
    local n_inputs = #meta.inputs
    local args = { ... }
    if type(args[1]) == "table" then
      -- named-attrs form: ops.op{ x1, .., xn, attr = v, .. }
      local t = args[1]
      local inputs = {}
      for i = 1, n_inputs do inputs[i] = t[i] end
      local at, av, al = collect_named_attrs(meta, t, op_type)
      local out = op_run(op_type, inputs, at, av, al)
      if #out == 1 then return out[1] end
      return out
    end
    -- positional-attrs form: ops.op(x1, .., xn, a1, .., am)
    local inputs = {}
    for i = 1, n_inputs do inputs[i] = args[i] end
    local at, av, al = collect_positional_attrs(meta, args, n_inputs + 1,
                                                op_type)
    local out = op_run(op_type, inputs, at, av, al)
    if #out == 1 then return out[1] end
    return out
  end
end

-- paddle.utils.cpp_extension.load{ name, sources, extra_cxx_cflags,
-- verbose } -> { <op_name> = callable }.
local argrule_mod = require "argrule"

M.load = rule {
  { name = "name", type = argrule_mod.string,
    doc = "shared library base name (no extension)" },
  { name = "sources", type = argrule_mod.List { argrule_mod.string },
    doc = "C++/CUDA source files of the custom op (.cc/.cpp/.cu)" },
  { name = "extra_cxx_cflags",
    type = argrule_mod.List { argrule_mod.string },
    opt = true, default = nil,
    doc = "extra compiler flags appended after the baselines" },
  { name = "verbose", type = argrule_mod.boolean, opt = true, default = false,
    doc = "stream the compiler command and log" },
  call = function(name, sources, extra_cxx_cflags, verbose)
    local dll, err = compile(name, sources, extra_cxx_cflags, verbose)
    if not dll then error("paddle.utils.cpp_extension: " .. err, 3) end
    -- reject a product built by a different toolchain BEFORE LoadLibrary
    -- (it would otherwise crash with no clue, 16-cpp-extension sec 4 pit 1)
    abi_check(dll)
    if not core then core = require "paddle_core" end
    local ops = core.load_custom_op(dll)
    local out = {}
    for op_name in pairs(ops) do
      out[op_name] = op_callable(op_name)
    end
    out._dll = dll
    return out
  end,
}

-- get_include_paths() -> table of include dirs (for a user's own build
-- system, mirrors find_paddle_includes semantic).
function M.get_include_paths()
  local root = paddle_root()
  local build = paddle_build_dir(root)
  local dirs = {}
  for _, d in ipairs(paddle_include_dirs(root, build)) do
    dirs[#dirs + 1] = d
  end
  return dirs
end

-- get_link_flags() -> table of lib paths (host-ready: phi.lib +
-- paddle_core.lib only, see header comment).
function M.get_link_flags()
  local root = paddle_root()
  local build = paddle_build_dir(root)
  local flags = {}
  for _, l in ipairs(paddle_link_libs(root, build)) do
    flags[#flags + 1] = l
  end
  return flags
end

-- Testing surface for the smoke suite (not part of the public contract):
-- drives abi_check directly on an arbitrary DLL path. The smoke cannot
-- patch a product in place -- a loaded DLL is open without
-- FILE_SHARE_DELETE/WRITE on Windows, so it builds a patched COPY and
-- checks that. load{} runs the SAME function on every product before
-- LoadLibrary, so the guard is verified both here and end-to-end.
function M._check_abi(dll)
  return abi_check(dll)
end

return M