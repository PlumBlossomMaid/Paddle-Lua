-- lua/paddle/device.lua -- paddle.device: place value type + constructors
-- Stage: P5 / M1 (WORKPLAN 2.5, layout.md P5 step 1: dtype.lua +
-- device.lua -- no deps, easiest to align with Paddle naming).
--
-- Design: docs/migration/plan/api/dtype-device.md sec.2.2/6.2.
--  - place is a VALUE, not a handle: fieldwise equality
--    (`paddle.CUDAPlace(0) == paddle.CUDAPlace(0)` must be true --
--    dtype-device.md sec.6.2). The C ABI LuaPlace shell (enums_place.cc)
--    is deliberately opaque/pointer-identity, so this module owns the
--    public value type and converts to LuaPlace at the op boundary
--    (`_to_core_place`), exactly where the handle is needed.
--  - constructors mirror upstream place.h types (CPUPlace/GPUPlace/
--    GPUPinnedPlace/XPUPlace/XPUPinnedPlace/IPUPlace/CustomPlace,
--    place.h:134-201), using Paddle's own names (no PyTorch "device").
--
-- Value layout: { kind = <paddle_core.PD_PLACE_*>, index = <int>,
--                 dev_type = <string|nil> } + __eq/__tostring.

local paddle_core = require "paddle_core"

local M = {}

-- ----------------------------------------------------------------------
-- kind int <-> canonical name (device.cc:155-170 pd_place_kind_name).
-- Declared BEFORE PlaceMT: __tostring closes over these (Lua 5.1: a
-- name referenced inside a function defined before the local declaration
-- would resolve to a global, which is nil at runtime).
local NAME_TO_KIND = {
  cpu = paddle_core.PD_PLACE_CPU,
  gpu = paddle_core.PD_PLACE_CUDA,
  gpu_pinned = paddle_core.PD_PLACE_CUDAPINNED,
  xpu = paddle_core.PD_PLACE_XPU,
  xpu_pinned = paddle_core.PD_PLACE_XPUPINNED,
  ipu = paddle_core.PD_PLACE_IPU,
  custom = paddle_core.PD_PLACE_CUSTOM,
}
local KIND_TO_NAME = {}
for n, k in pairs(NAME_TO_KIND) do
  KIND_TO_NAME[k] = n
end

-- ----------------------------------------------------------------------
-- Place value type
-- ----------------------------------------------------------------------
local PlaceMT = {}
PlaceMT.__index = PlaceMT

function PlaceMT.__eq(a, b)
  if type(a) ~= "table" or type(b) ~= "table" then
    return false
  end
  if a.kind ~= b.kind then return false end
  if a.index ~= b.index then return false end
  return a.dev_type == b.dev_type
end

function PlaceMT.__tostring(p)
  -- Same shape as upstream Place repr ("Place(cpu)" / "Place(gpu:0)",
  -- set_device doctest device/__init__.py:630-636).
  local name = KIND_TO_NAME[p.kind] or "?"
  if p.kind == paddle_core.PD_PLACE_CPU then
    return "Place(cpu)"
  end
  return ("Place(%s:%d)"):format(name, p.index)
end

local function new_place(kind, index, dev_type)
  return setmetatable({ kind = kind, index = index,
                        dev_type = dev_type }, PlaceMT)
end

-- Rebuild a Place value from raw (kind, index) -- used by tensor.place so
-- `x.place` returns a real Place object (Python returns a Place instance).
function M.from_kind(kind, index)
  local name = KIND_TO_NAME[kind]
  if name == nil then return nil end
  if index == nil then index = 0 end
  return new_place(kind, index, nil)
end

-- Structural predicate for the Place VALUE this module hands out
-- (new_place). Used as an argrule type contract (e.g. Tensor:to's
-- device slot); a duck-typed {kind=...} copy is NOT a Place value.
function M.is_place(v)
  return type(v) == "table" and getmetatable(v) == PlaceMT
end

-- argrule contracts (2026-12-04, ③): the device module functions and place
-- constructors are rules too. A device slot accepts the canonical name
-- string ('cpu', 'gpu:0') or a Place value.
local argrule = require "argrule"
local rule = require "argrule.rule"

local PlaceOrString = argrule.Union { argrule.string, M.is_place }

-- ----------------------------------------------------------------------
-- place constructors (api/dtype-device.md sec.1.2 / sec.2.2)
-- ----------------------------------------------------------------------
M.CPUPlace = rule {
  doc = "the CPU place",
}(function()
  return new_place(paddle_core.PD_PLACE_CPU, 0, nil)
end)

M.CUDAPlace = rule {
  { name = "dev_id", type = argrule.number, opt = true, default = -1,
    doc = "-1 = auto-select the current card (upstream GPUPlace(-1))" },
}(function(dev_id)
  -- dtype-device.md sec.6.3: CUDAPlace() default is -1 = auto-select
  -- (upstream GPUPlace(-1) picks the current card). Keep -1 IN THE
  -- VALUE; pd_place_new (tensor.cc:153) rejects index<0, so _to_core_place
  -- resolves -1 to the actual device (0 on this build) at the boundary.
  return new_place(paddle_core.PD_PLACE_CUDA, dev_id, nil)
end)

M.CUDAPinnedPlace = rule {
  doc = "a pinned (page-locked) host place",
}(function()
  return new_place(paddle_core.PD_PLACE_CUDAPINNED, 0, nil)
end)

M.XPUPlace = rule {
  { name = "dev_id", type = argrule.number, opt = true, default = 0 },
}(function(dev_id)
  return new_place(paddle_core.PD_PLACE_XPU, dev_id, nil)
end)

M.XPUPinnedPlace = rule {
  doc = "an XPU pinned host place",
}(function()
  return new_place(paddle_core.PD_PLACE_XPUPINNED, 0, nil)
end)

M.IPUPlace = rule {
  { name = "dev_id", type = argrule.number, opt = true, default = 0 },
}(function(dev_id)
  return new_place(paddle_core.PD_PLACE_IPU, dev_id, nil)
end)

M.CustomPlace = rule {
  { name = "dev_type", type = argrule.string,
    doc = "custom device family identifier" },
  { name = "dev_id", type = argrule.number, opt = true, default = 0 },
}(function(dev_type, dev_id)
  -- upstream CustomPlace(dev_type, device_id) (place.h:197-198); the
  -- dev_type is a string identifier ("custom" device family).
  return new_place(paddle_core.PD_PLACE_CUSTOM, dev_id, dev_type)
end)

-- Accept a canonical name too: paddle.device("cpu") == paddle.CPUPlace()
-- (upstream device constructor, device/__init__.py:2106-2146).
local DEVICE_RE = "^([%a_]+):?(%d*)$"
M.device = rule {
  { name = "spec", type = PlaceOrString,
    doc = "device name ('cpu', 'gpu:0') or a Place value" },
}(function(spec)
  if type(spec) == "table" then
    return spec
  end
  local name, idx = string.match(spec, DEVICE_RE)
  local kind = NAME_TO_KIND[name]
  if not kind then
    error(("paddle.device: unknown device '%s'"):format(spec), 2)
  end
  if idx == "" then idx = "0" end
  return new_place(kind, tonumber(idx), nil)
end)

-- ----------------------------------------------------------------------
-- internal: value place -> C ABI LuaPlace handle (op boundary)
-- ----------------------------------------------------------------------
-- Op lambdas take `const LuaPlace&` (enums_place.cc), so the public value
-- must become a handle right before an op call. -1 (auto) resolves to the
-- default device id: CUDA picks 0 here -- a full auto-select query is
-- device-layer work, and this build is CPU-only (pd_device_count
-- CUDA=0, device.cc:59 comment).
function M._to_core_place(p)
  local index = p.index
  if index < 0 then
    index = 0
  end
  return paddle_core.pd_place_new(p.kind, index)
end

-- Default-device place as a core LuaPlace handle, for the creation APIs:
-- zeros/ones/full take a trailing place and must land on the CURRENT
-- default device (device/__init__.py:605-664 -- set_device writes the
-- global expected place, creation reads it). No caching: the string parse
-- plus pd_place_new per call is negligible and always reflects set_device.
function M._default_core_place()
  return M._to_core_place(M.device(M.get_device()))
end

-- ----------------------------------------------------------------------
-- device global state (api/dtype-device.md sec.2.3)
-- ----------------------------------------------------------------------
-- Process-per-Lua-state global default device string ("cpu" / "gpu:0"),
-- mirroring upstream set_device/get_device (device/__init__.py:605-664).
-- get_device's documented default: "it will return a string which is
-- 'gpu:x' when cuda is available or ... 'cpu' when cuda is not available"
-- (device/__init__.py:664-667), i.e. the compiled-in backend decides.
local IS_CUDA = false
do
  -- paddle_core.device_count (module.cc:121 "device_count" -> l_device_count,
  -- which wraps the C ABI pd_device_count). The old name `pd_device_count`
  -- was nil on the Lua side, silently pinning every build to CPU -- pcall
  -- must not be allowed to swallow a missing symbol again, so probe the
  -- type first. CPU build: the C side errors on PD_PLACE_CUDA (no CUDA
  -- branch) and pd::check() turns that into a Lua error -> pcall -> false.
  local count = paddle_core.device_count
  if type(count) == "function" then
    local okc, cnt = pcall(count, paddle_core.PD_PLACE_CUDA)
    if okc and type(cnt) == "number" and cnt > 0 then
      IS_CUDA = true
    end
  end
end
local default_device = IS_CUDA and "gpu:0" or "cpu"

M.get_device = rule {
  doc = "the current default device string ('cpu' / 'gpu:x')",
}(function()
  return default_device
end)

M.set_device = rule {
  { name = "spec", type = PlaceOrString,
    doc = "device name ('cpu', 'gpu:0') or a Place value" },
}(function(spec)
  local place
  if type(spec) == "table" then
    place = spec
  else
    local name, idx = string.match(spec, DEVICE_RE)
    -- pinned places are not settable devices (upstream ValueError lists
    -- cpu/gpu/dcu/xpu/npu only, device/__init__.py:414-424 area).
    local kind = name and NAME_TO_KIND[name]
    if kind == nil
        or kind == paddle_core.PD_PLACE_CUDAPINNED
        or kind == paddle_core.PD_PLACE_XPUPINNED
        or kind == paddle_core.PD_PLACE_CUSTOM then
      error("The device must be a string which is like 'cpu', 'gpu', "
            .. "'gpu:x', 'dcu', 'dcu:x', 'xpu', 'xpu:x', 'npu', 'npu:x'", 2)
    end
    if idx == "" then idx = "0" end
    place = new_place(kind, tonumber(idx), nil)
  end
  local nm = KIND_TO_NAME[place.kind] or "?"
  if place.kind ~= paddle_core.PD_PLACE_CPU and not IS_CUDA then
    error(("The device should not be '%s', "
           .. "since PaddlePaddle is not compiled with CUDA"):format(nm), 2)
  end
  if place.kind == paddle_core.PD_PLACE_CUDA then
    default_device = "gpu:" .. tostring(place.index)
  else
    default_device = nm
  end
  return place
end)

function M.is_compiled_with_cuda()
  return IS_CUDA
end

return M