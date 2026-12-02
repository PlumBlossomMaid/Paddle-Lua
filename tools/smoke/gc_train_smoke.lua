-- tools/smoke/gc_train_smoke.lua -- M2 3.3 acceptance: "training memory does not grow"
-- (research/gc.md sec.6 / 14-gc.md sec.5: over a long run the memory curve stays flat, no stepwise growth)
--
-- Mirrors the 2.12 heap-crash reproduction (root cause 3): during M1 acceptance LuaJIT's default GC threshold
-- did not reclaim LuaTensor shells accumulating batch by batch -> C-side heap crash 0xC0000005 after ~300 batches,
-- held off at the time by a manual collectgarbage("collect") every 100 batches. 3.3's goal
-- is to turn that manual GC into a mechanism: heap tracking on by default (D6) + the softmax bridge that automatically
-- runs a full collect on the thread's lua_State when the positive-allocation flush crosses the soft limit;
-- dead shells' LuaTensor dtors return their bytes at once, so the ledger stays bounded.
--
-- The assertion here = do NOT call collectgarbage anywhere; run 240 training steps,
-- sample core.tracked_bytes() every 24 steps, and confirm:
--   1. training really runs (loss decreases monotonically, mirroring optimizer_smoke section 5);
--   2. the memory ledger is bounded (last-segment samples <= baseline + a few soft limits, not linear in steps).
-- Without the bridge's automatic reclaim, 240 steps x ~300KB of temporaries per step ~= 72MB of leaked accounting,
-- and assertion 2 would necessarily fail -- that is the executable criterion for "no stepwise growth".
--
-- Criterion parameters: the soft limit is lowered to 8MB (the default 300MB would never fire for this small net,
-- so it must be lowered for the bridge to really fire inside the loop = mirroring a big net at the 300MB limit).
--
-- Run (from the repo root, with the paddle runtime on PATH):
--   set PATH=<paddle dll dirs>;%PATH% && luajit tools/smoke/gc_train_smoke.lua
--
-- Lua 5.1 / LuaJIT compatible (C3).

package.cpath = "./build-test/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local nn = paddle.nn
local optimizer = paddle.optimizer

local F32 = core.PD_DTYPE_FLOAT32
local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)

local n_asserts = 0
local function check(cond, msg)
  n_asserts = n_asserts + 1
  assert(cond, "GC_TRAIN assertion #" .. n_asserts .. ": " .. tostring(msg))
end

local function item(t)
  if t:numel() == 1 then return t:item() end
  return t:item(1)
end

-- --- 0: D6 prerequisite -- heap tracking on by default -------------------------------
check(paddle.heap_tracking() == true,
      "D6: heap tracking defaults ON (train context)")

-- --- 1: training loop (no manual collectgarbage) --------------------------
-- net: Linear{128,128} -> ReLU -> Linear{128,10} (~33KB of params, counted in the ledger
-- baseline). Each batch creates x (128x128 = 64KB) + intermediates h + out + loss +
-- the backward graph, all dropped at the end of the step -- without the bridge these would add up linearly.
local net = nn.Sequential{
  nn.Linear{ 128, 128 },
  nn.ReLU(),
  nn.Linear{ 128, 10 } }
local mse = nn.MSELoss()
local opt = optimizer.Adam{ parameters = net:parameters(),
                            learning_rate = 0.01 }
local y = core.pd_op_full({ 32, 10 }, 0.1, F32, cpu)   -- resident target

core.set_heap_softmax(8 * 1024 * 1024)   -- 8MB soft limit so the bridge fires
local busylevel = coroutine.running() and "coro" or "main"

local losses = {}
local samples = {}
local steps, sample_every = 240, 24
for i = 1, steps do
  local x = core.pd_op_full({ 32, 128 }, 0.7, F32, cpu)
  local out = net(x)
  local loss = mse(out, y)
  losses[i] = item(loss)
  loss:backward()
  opt:step()
  opt:clear_grad()
  if i % sample_every == 0 then
    samples[#samples + 1] = core.tracked_bytes()
  end
end

-- --- 2: training really runs -------------------------------------------
-- Non-empty assertion: the mean of the last third of losses is strictly below the first third.
local n3 = math.floor(steps / 3)
local head, tail = 0.0, 0.0
for i = 1, n3 do head = head + losses[i] end
for i = steps - n3 + 1, steps do tail = tail + losses[i] end
head, tail = head / n3, tail / n3
check(tail < head,
      ("training runs: loss head=%.6g tail=%.6g (must decrease)")
        :format(head, tail))

-- --- 3: memory ledger bounded (no stepwise growth) --------------------------
-- baseline = first sample point (the bridge already fired by step 24; includes net params + some noise).
-- criterion: max sample over the run <= baseline + 2x soft limit. 240 steps without reclaim = ~72MB leaked,
-- far above the 16MB bound; with the bridge working, each crossing of 8MB is collected back, so it stays bounded.
local baseline = samples[1]
local peak = 0
for _, s in ipairs(samples) do
  if s > peak then peak = s end
end
check(peak <= baseline + 2 * 8 * 1024 * 1024,
      ("tracked bounded: baseline=%d peak=%d (leak would climb ~72MB)")
        :format(baseline, peak))
check(peak <= 64 * 1024 * 1024,
      ("tracked sane absolute: peak=%d"):format(peak))

-- --- 4: the explicit free path also works inside the training loop ---------------------------
-- y is only 32x10x4 = 1280B; free() only adjusts the thread delta without reaching layer 2's +-1MB batch
-- threshold, so it does not write the global ledger immediately (gc.cc pd_gc_account; gc_smoke section 8 measured
-- the "immediate drop-back" with 1MB tensors). What is verified here is path safety: free is idempotent,
-- and after a collect flushes the delta the ledger does not grow (1280 + other dead shells only decrease it).
local before_free = core.tracked_bytes()
y:free()
y:free()                      -- idempotent, does not crash
collectgarbage("collect")     -- flush the thread delta + reclaim dead shells
check(core.tracked_bytes() <= before_free,
      ("free path safe post-train (before=%d now=%d, must not grow)")
        :format(before_free, core.tracked_bytes()))

core.set_heap_softmax(300 * 1024 * 1024)   -- restore the default

print(("GC_TRAIN_SMOKE PASS (%d assertions, %s thread)"):format(
  n_asserts, busylevel))