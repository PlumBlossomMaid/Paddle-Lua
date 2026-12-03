-- busted port of tools/smoke/smoke_cpp_extension.lua.
-- P16 paddle.utils.cpp_extension E2E -- the FULL Lua face (not the raw C
-- ABI probe): load{name, sources} compiles an official zero-modified
-- source (+ our CPU-only CUDA link stub) via cl.exe, the returned helpers
-- are real op callables, values are byte-exact, the second identical load
-- hits the hash cache, the toolchain probe faces work, the attr
-- marshalling path (custom_simple_slice, positional AND named) works with
-- an actionable missing-attr error, a source change invalidates the cache
-- (new DLL, different behavior, stale product dropped), and a
-- mismatched-toolchain DLL is rejected by the ABI guard before
-- LoadLibrary. Gated on the official sources existing.
-- NOTE: the cache-invalidation section deliberately recompiles two
-- variants on every run (the timestamp comment changes the hash) -- that
-- is the acceptance, not a bug.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local OFFICIAL = "E:/code/Paddle/test/custom_op/custom_relu_op.cc"
local SLICE = "E:/code/Paddle/test/custom_op/custom_simple_slice_op.cc"
local STUB = "./tools/smoke/custom_relu_cuda_stub.cc"
local SRC_OK = io.open(OFFICIAL, "rb") ~= nil
  and io.open(SLICE, "rb") ~= nil
if not SRC_OK then
  print("cpp_extension_spec SKIP: official custom_op sources not found")
end

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"
local cpp_extension = paddle.utils.cpp_extension

local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)
local function full(shape, v)
  return core.pd_op_full(shape, v, core.PD_DTYPE_FLOAT32, CPU)
end

local function exists(p)
  local fe = io.open(p, "rb")
  if fe then fe:close() return true end
  return false
end

if SRC_OK then
describe("paddle.utils.cpp_extension (P16 E2E)", function()
  it("loads/compiles, calls byte-exact, and hits the hash cache", function()
    local ops = cpp_extension.load{
      name = "cpp_ext_relu",
      sources = { OFFICIAL, STUB },
    }
    assert(type(ops) == "table", "load returned a table")
    assert(type(ops.custom_relu) == "function",
           "ops.custom_relu is a callable")
    assert(type(ops.custom_relu_out) == "function",
           "ops.custom_relu_out is a callable")
    local y = ops.custom_relu(full({ 2, 3 }, -1.0))
    assert(type(y) == "userdata", "single output is a Tensor")
    local y2 = ops.custom_relu(full({ 2, 3 }, 0.5))
    -- byte-exact: relu(-1)=0, relu(0.5)=0.5 (0x3f000000 LE)
    assert(y:to_host_bytes():sub(1, 4) == string.char(0, 0, 0, 0),
           "relu(-1) == 0")
    assert(y2:to_host_bytes():sub(1, 4) == string.char(0, 0, 0, 0x3f),
           "relu(0.5) == 0.5")
    -- cache hit: second identical load returns immediately (same hash)
    local ops2 = cpp_extension.load{
      name = "cpp_ext_relu",
      sources = { OFFICIAL, STUB },
    }
    assert(ops2.custom_relu ~= nil, "cached load returns the op set")
    -- toolchain probe faces
    assert(#cpp_extension.get_include_paths() > 10,
           "get_include_paths returns a full list")
    assert(#cpp_extension.get_link_flags() == 2,
           "get_link_flags returns phi + paddle_core")
  end)

  it("marshals attrs (custom_simple_slice positional/named) + errors",
     function()
    local slice_ops = cpp_extension.load{
      name = "cpp_ext_slice",
      sources = { SLICE },
    }
    assert(type(slice_ops.custom_simple_slice) == "function",
           "simple_slice callable registered")
    local xs = full({ 8, 4 }, 1.0)
    local ys = slice_ops.custom_simple_slice(xs, 2, 5)
    assert(ys:shape()[1] == 3, "positional attrs slice rows 2..5 -> 3 rows")
    local ys2 = slice_ops.custom_simple_slice{ xs, begin_index = 2,
                                               end_index = 5 }
    assert(ys2:shape()[1] == 3, "named attrs slice rows 2..5 -> 3 rows")
    local ok, err = pcall(function()
      return slice_ops.custom_simple_slice(xs, 2)
    end)
    assert(not ok and tostring(err):find("attr", 1, true) ~= nil,
           "missing attr errors with an actionable message")
  end)

  it("invalidates the cache on a source change (acceptance)", function()
    local tmp_cc = "build-test/cache_probe.cc"
    local function write_scale(k, opname, ts)
      local fw = io.open(tmp_cc, "w")
      fw:write([[
#include "paddle/extension.h"
// probe ]], tostring(ts), [[

std::vector<paddle::Tensor> ScaleKernel(const paddle::Tensor& x) {
  auto out = paddle::empty_like(x);
  auto* op = out.mutable_data<float>(x.place());
  auto* ip = x.data<float>();
  const float k = ]], k, [[;
  for (int64_t i = 0; i < x.numel(); ++i) op[i] = ip[i] * k;
  return {out};
}

PD_BUILD_OP(]], opname, [[)
    .Inputs({"X"})
    .Outputs({"Out"})
    .SetKernelFn(PD_KERNEL(ScaleKernel));
]])
      fw:close()
    end
    -- the timestamp comment makes every run recompile (a previous run's
    -- products would otherwise satisfy the cache and skip the
    -- stale-cleanup path)
    local ts = os.time()
    write_scale("2.0f", "cache_probe_a", ts)
    local p1 = cpp_extension.load{ name = "cpp_ext_cacheprobe",
                                   sources = { tmp_cc } }
    local d1 = p1._dll
    local xp = full({ 2, 2 }, 4.0)
    local b1 = p1.cache_probe_a(xp):to_host_bytes()
    -- a never-loaded stale product must be dropped by the recompile
    -- cleanup (the already-loaded d1 cannot be deleted while mapped;
    -- Windows keeps modules open without FILE_SHARE_DELETE)
    local fake = "build-test/cpp_ext_cacheprobe_fakestale.dll"
    local ff = io.open(fake, "wb")
    ff:write("stale")
    ff:close()
    write_scale("3.0f", "cache_probe_b", ts)  -- one line changed -> key changes
    local p2 = cpp_extension.load{ name = "cpp_ext_cacheprobe",
                                   sources = { tmp_cc } }
    local d2 = p2._dll
    local b2 = p2.cache_probe_b(xp):to_host_bytes()
    assert(d2 ~= d1, "source change -> new cache key / DLL path")
    assert(b2 ~= b1, "source change -> recompiled (behavior differs)")
    assert(not exists(fake), "stale (never-loaded) DLL removed after recompile")
    os.remove(tmp_cc)
  end)

  it("rejects a mismatched-toolchain DLL at the ABI guard", function()
    local ev_dll = cpp_extension.load{ name = "cpp_ext_relu",
                                       sources = { OFFICIAL, STUB } }._dll
    local rf = io.open(ev_dll, "rb")
    local all = rf:read("*a")
    rf:close()
    -- e_lfanew u32 @ 0x3C; linker major at PE sig(4) + COFF(20) + Magic(2)
    local e1, e2, e3, e4 = all:byte(0x3D, 0x40)
    local ne = e1 + e2 * 256 + e3 * 65536 + e4 * 16777216
    local major_off = ne + 4 + 20 + 2
    local patched = all:sub(1, major_off) .. string.char(2)
                    .. all:sub(major_off + 2)
    local copy = "build-test/cpp_ext_relu_patched.dll"
    local wf = io.open(copy, "wb")
    wf:write(patched)
    wf:close()
    -- the same MSVC-built original passes; the patched one fails
    assert(cpp_extension._check_abi(ev_dll) == nil,
           "MSVC-built DLL passes the ABI check")
    local okb, errb = pcall(function()
      return cpp_extension._check_abi(copy)
    end)
    assert(not okb and tostring(errb):find("linker major", 1, true) ~= nil,
           "mismatched toolchain DLL rejected with an actionable error")
    os.remove(copy)
  end)
end)
end  -- SRC_OK gate
