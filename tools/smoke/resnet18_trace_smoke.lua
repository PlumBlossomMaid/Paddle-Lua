-- tools/smoke/resnet18_trace_smoke.lua -- P15 acceptance (15-to-static.md sec.5)
-- trace a real ResNet18 (CIFAR structure), verifying:
--   1. traced(x) == eager(x) bit for bit (eval mode, inference semantics)
--   2. trace time < 10x forward
--   3. save() output + Python paddle.jit.load reads back identically
--      (py_resnet_readback.py reuses the py_jit_readback approach)
--
-- Invariant (P15-A inference first): the net must be traced in eval mode -- the bn
-- is_test attr is frozen at record time; recording in eval = inference semantics, consistent with
-- run's is_test=true; recording in train mode would make run's bn use training semantics.
--
-- Run (repo root, x64 env):
--   set PATH=E:\code\Paddle\build-nopy\paddle\common;E:\code\Paddle\build-nopy\paddle\phi;%PATH%
--   luajit tools/smoke/resnet18_trace_smoke.lua

package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
local paddle = require "paddle"

local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)
local function full(shape, v)
  return core.pd_op_full(shape, v, core.PD_DTYPE_FLOAT32, CPU)
end

local ntests = 0
local function check(cond, msg)
  ntests = ntests + 1
  if not cond then
    error(("assertion #%d failed: %s"):format(ntests, msg), 2)
  end
end

-- ---- model: CIFAR ResNet18 + explicit fc init (same as cifar10.lua) ----
local nn = paddle.nn
local net = paddle.vision.models.resnet18{ num_classes = 10 }
local old_g = core.has_grad()
core.set_has_grad(false)
for _, p in ipairs(net:parameters()) do
  local s = p:shape()
  if #s == 2 then
    local fan_in = s[1]
    core.pd_op_gaussian_inplace(p, 0.0, (2 / fan_in) ^ 0.5, 0)
  end
end
core.set_has_grad(old_g)
net:eval()  -- bn inference semantics (bn's is_test frozen at record time)

-- stub input: B=2, constant 0.5 (deterministic, independent of CIFAR data)
local x = full({ 2, 3, 32, 32 }, 0.5)

-- eager references are all computed BEFORE the TRACE (net internal state must be unpolluted)
local t0 = os.clock()
local e_ref
for i = 1, 10 do
  e_ref = net(x)
end
local fwd_avg = (os.clock() - t0) / 10
local x2 = full({ 2, 3, 32, 32 }, 0.25)
local e2 = net(x2)  -- the pre-trace reference for the same batch as x2
local x2b = x2:to_host_bytes()
local b0, b1, b2, b3 = string.byte(x2b, 1, 4)
print(("DIAG: x2 first float bytes = %02x %02x %02x %02x (0.25=0x3e800000)"
   ):format(b0, b1, b2, b3))

-- trace (recorded under eval)
local t1 = os.clock()
local traced = paddle.jit.trace(net, x)
local trace_time = os.clock() - t1
check(trace_time < 10 * fwd_avg,
      ("trace %.3fs >= 10x forward %.3fs"):format(trace_time, fwd_avg))

-- bit-for-bit identical
local r = traced(x)
local function head4(t)
  local s = t:to_host_bytes()
  local out = {}
  for i = 1, 4 do
    local b0, b1, b2, b3 = string.byte(s, (i - 1) * 4 + 1, (i - 1) * 4 + 4)
    local v = (b0 or 0) + (b1 or 0) * 256 + (b2 or 0) * 65536
               + (b3 or 0) * 16777216
    if v >= 2147483648 then v = v - 4294967296 end
    out[i] = string.format("%.6f", v / 4294967296)
  end
  return table.concat(out, " ")
end
print(("DIAG: eager(x)  = %s"):format(head4(e_ref)))
print(("DIAG: traced(x) = %s"):format(head4(r)))
local bytes_e = e_ref:to_host_bytes()
local bytes_t = r:to_host_bytes()
check(bytes_t == bytes_e, "ResNet18 traced(x) != eager(x) bitwise")
local v1 = r:item(1)
check(type(v1) == "number", "traced output not a number")

-- run once more with new input: input replacement still matches (x2/e2 were ready before trace)
print(("DIAG: eager(x)  = %s"):format(head4(e_ref)))
print(("DIAG: eager(x2) = %s"):format(head4(e2)))
local r2 = traced(x2)
print(("DIAG: traced(x2) = %s"):format(head4(r2)))
-- diagnosis: did the replacement not take effect at all (r2 == routed == traced(x) using the old input)
local rout = traced(x)
print(("DIAG: traced(x2)==traced(x)? %s"):format(
  r2:to_host_bytes() == rout:to_host_bytes() and "YES (substitution broke)"
  or "no (substitution applied)"))
if r2:to_host_bytes() ~= e2:to_host_bytes() then
  local be, bt = e2:to_host_bytes(), r2:to_host_bytes()
  local n = math.min(#be, #bt)
  local diff, first = 0, nil
  for i = 1, n, 4 do
    if be:sub(i, i + 3) ~= bt:sub(i, i + 3) then
      diff = diff + 1
      if first == nil then first = i end
    end
  end
  print(("DIAG: x2 bytes len e=%d t=%d, float diffs=%d first at byte %d"
     ):format(#be, #bt, diff, first or -1))
  if first then
    local function de(bytes, off)
      local s = bytes:sub(off, off + 3)
      local _, _, b0, b1, b2, b3 =
        string.byte(s, 1, 4)
      local v = (b0 or 0) + (b1 or 0) * 256 + (b2 or 0) * 65536
                 + (b3 or 0) * 16777216
      if v >= 2147483648 then v = v - 4294967296 end
      return v / 4294967296
    end
    print(("DIAG: eager@%d=%.6f traced@%d=%.6f"):format(
      first, de(be, first), first, de(bt, first)))
  end
end
check(r2:to_host_bytes() == e2:to_host_bytes(),
      "ResNet18 traced(x2) != eager(x2) input substitution broken")

-- save + write to disk for Python read-back
traced.save("build-test/resnet18_trace")

local fjson = io.open("build-test/resnet18_trace.json", "rb")
local fparams = io.open("build-test/resnet18_trace.pdiparams", "rb")
check(fjson ~= nil and fparams ~= nil, "save() did not write both files")
if fjson then fjson:close() end
if fparams then fparams:close() end
local ref = io.open("build-test/resnet18_trace.out.bin", "wb")
ref:write(r2:to_host_bytes())
ref:close()

print(("RESNET18_TRACE_SMOKE PASS (%d assertions): trace %.3fs (10x fwd)"
   ):format(ntests, trace_time))