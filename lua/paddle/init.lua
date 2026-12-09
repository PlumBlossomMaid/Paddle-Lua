-- lua/paddle/init.lua -- require "paddle" entry point
-- Stage: P4 / M1 (WORKPLAN 2.4, 04-packaging.md). First hand-written Lua
-- file of the public API layer; everything below paddle_core (version /
-- init / tensor / slice_spec) is the C extension surface, consumed here.
--
-- Lazy loading (api/README.md sec.2.5): require "paddle" MUST NOT
-- recursively load every submodule. _ops/ is ~20k lines of generated Lua;
-- paddle.vision / paddle.dataset depend on Insight7 which is a SOFT
-- requirement (foundations.md sec.3.7). The top-level table carries a
-- __index that requires a submodule only on first access, and missing
-- optional deps surface an actionable error there -- not "module not
-- found" at require time.
--
-- Lua 5.1 subset (C3): setmetatable/__index/pcall are all 5.1; no
-- goto, no table.unpack.

local paddle_core = require "paddle_core"

-- P5 dtype constants / place constructors are tiny pure-Lua tables (a
-- string table + a pd_place_new redirect), so they load eagerly -- the
-- same way `import paddle` gives you paddle.float32 / paddle.CPUPlace
-- immediately (dtype-device.md sec.2.1). paddle.device's runtime-global
-- functions (get_device/set_device) stay on the lazy submodule below.
local dtype = require "paddle.dtype"
local device = require "paddle.device"

local M = {}

-- ---- C extension surface (module.cc + tensor_binding.cc + slice.cc) --
-- Named with the underscore prefix: these are the raw C ABI bindings,
-- not the final public API (top.md is the contract for paddle.* names).
-- The final names (paddle.tensor{data,...}, paddle.to_tensor{...}) are
-- Lua rewrites arriving with 2.5/2.6.
M._core = paddle_core
M._version = paddle_core.version()

-- Eager runtime init: phi kernel factory etc. Idempotent (pd_init_once).
-- MUST run before any tensor{} / op touches the framework. Python has no
-- paddle.init() (the runtime sets itself up on `import paddle`), so we do
-- the same here: require "paddle" leaves a ready runtime behind, and there
-- is no public init() to call (C12: no invented API names). The io.lua
-- DataLoader worker path re-inits its own Lanes thread separately.
paddle_core.init()

-- ---- P5 dtype surface (dtype-device.md sec.1.1/1.3) ------------------
-- dtype constants: paddle.float32 etc (each is a dtype OBJECT, the
-- singleton; dtype.lua also carries the alias names on itself, but the
-- TOP-level table is what users touch -- dtype-device.md sec.2.1).
for name in pairs(dtype) do
  M[name] = dtype[name]
end
M.finfo = dtype.finfo
M.iinfo = dtype.iinfo
M.get_default_dtype = dtype.get_default_dtype
M.set_default_dtype = dtype.set_default_dtype
-- Python exposes the dtype class itself as paddle.dtype (measured:
-- type(t.dtype) is paddle.dtype); our module table stands in for it and
-- carries the helpers (paddle.dtype.to_pd_dtype / to_name / from_pd).
M.dtype = dtype

-- ---- top-level operator layer (top.md sec.2, 4.4 metrics-lua prerequisite) ---------------
-- paddle.zeros/cast/sum/... are public APIs -- metrics-lua can only call public APIs
-- (overview.md sec.1), but the generated code lives in the _ops/ subpackage and was never
-- wired to the top level (top-level was nil in testing). top_ops.lua wraps the generated
-- code into contracts (dtype string -> enum, IntArray scalar -> table, argrule table
local top_ops = require "paddle.top_ops"
for name, fn in pairs(top_ops) do
  M[name] = fn
end

-- ---- paddle.Size (tensor:shape() returns one; size.lua is the truth) --
-- paddle.Size{2, 3} / paddle.Size() build one directly. It is a tiny
-- pure-Lua table, so an eager require adds no load cost, the same way
-- paddle.CPUPlace is eagerly available.
local size_mod = require "paddle.size"
M.Size = size_mod.new

-- ---- P5 place constructors (dtype-device.md sec.1.2) -----------------
M.CPUPlace = device.CPUPlace
M.CUDAPlace = device.CUDAPlace
M.CUDAPinnedPlace = device.CUDAPinnedPlace
M.XPUPlace = device.XPUPlace
M.XPUPinnedPlace = device.XPUPinnedPlace
M.IPUPlace = device.IPUPlace
M.CustomPlace = device.CustomPlace

-- call); first batch 15 (creation/logic/reduction/basic); the rest follow consumers.
-- top-level capability query: upstream `paddle.is_compiled_with_cuda` is in the
-- from-import list at python/paddle/__init__.py:323 (top-level export), while
-- get/set_device are only in the paddle.device namespace (dtype-device.md:63-64).
M.is_compiled_with_cuda = device.is_compiled_with_cuda

-- ---- P5 tensor face (layout.md P5 step 3) ---------------------------
-- tensor.lua ENHANCES the SHARED LuaTensor usertype metatable (__index
-- dispatch / __tostring / arithmetic). The enhancement must happen before
-- ANY tensor is used, so this is an eager require with no named export --
-- the LuaTensor type itself is what users touch, created via
-- paddle_core.tensor{...} (paddle.to_tensor / paddle.tensor are on the
-- top-level op layer, top_ops.lua). from_insight is the one module-level
-- export (Tensor -> Array is a method, Tensor:to_insight()).
local tensor_mod = require "paddle.tensor"
M.from_insight = tensor_mod.from_insight

-- ---- P7 serialization (top-level save/load, inventory.md:439-440) ----
-- Top-level FUNCTIONS, not a submodule: paddle.save{t, path} /
-- paddle.load{path} (07-serialization.md sec.3). Single tensors go
-- through Paddle's SaveTensor/LoadTensor wire format (D19); state_dict
-- dispatch to lua-pickle lands with P9/M2.
local serialization = require "paddle.serialization"
M.save = serialization.save
M.load = serialization.load

-- the device module is eagerly required at the top of this file, so this adds no load cost.
-- Default ON (D6); paddle.set_heap_tracking{on=false} turns it off. The
-- nine-layer scheme drives pressure from the C-side ledger (pd_gc_account,
-- gc.cc); this is the only user-facing switch, plus diagnostics for smoke
-- and tuning. Eager like serialization: gc.lua is a tiny hard-dep module
-- (paddle_core + argrule, both already required).
local gclib = require "paddle.gc"
M.set_heap_tracking = gclib.set_heap_tracking
M.heap_tracking = gclib.heap_tracking
M.tracked_bytes = gclib.tracked_bytes

-- ---- lazy submodule skeleton ----------------------------------------
-- Keys resolve to module names; first access requires + caches. Populate
-- as each stage lands: device (P5), autograd (P6), nn (P9), optimizer
-- (P10), io (P11), vision (P12).
local lazy = { device = "paddle.device", autograd = "paddle.autograd",
               scope = "paddle.scope", jit = "paddle.jit",
               nn = "paddle.nn", optimizer = "paddle.optimizer",
               io = "paddle.io", utils = "paddle.utils",
               vision = "paddle.vision" }

setmetatable(M, {
  __index = function(t, k)
    local modname = lazy[k]
    if modname == nil then
      return nil
    end
    local ok, mod = pcall(require, modname)
    if not ok then
      error(("paddle.%s: failed to load %s -- %s"):format(
        k, modname, tostring(mod)), 2)
    end
    t[k] = mod
    return mod
  end,
})

return M
