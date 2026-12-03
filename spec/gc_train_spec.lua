-- busted port of tools/smoke/gc_train_smoke.lua.
-- M2 3.3 acceptance: "training memory does not grow" (research/gc.md sec.6 /
-- 14-gc.md sec.5: over a long run the memory curve stays flat). Mirrors the
-- 2.12 heap-crash reproduction root cause 3: without the softmax bridge,
-- LuaTensor shells accumulate batch by batch and the C-side heap crashes
-- after ~300 batches. Criterion: do NOT call collectgarbage in the loop;
-- run 240 steps, sample tracked_bytes every 24, then confirm (1) training
-- really runs (loss decreases) and (2) the ledger is bounded, not linear in
-- steps. The soft limit is lowered to 8MB so the bridge really fires.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local nn = paddle.nn
local optimizer = paddle.optimizer

local F32 = core.PD_DTYPE_FLOAT32
local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)

local function item(t)
  if t:numel() == 1 then return t:item() end
  return t:item(1)
end

describe("GC training acceptance (no stepwise growth)", function()
  it("D6: heap tracking on by default in a training context", function()
    assert(paddle.heap_tracking() == true, "D6: heap tracking defaults ON")
  end)

  it("240 training steps keep the ledger bounded without manual GC",
     function()
    -- net: Linear{128,128} -> ReLU -> Linear{128,10}; each batch creates
    -- x (128x128 = 64KB) + intermediates + loss + the backward graph, all
    -- dropped at the end of the step.
    local net = nn.Sequential{
      nn.Linear{ 128, 128 },
      nn.ReLU(),
      nn.Linear{ 128, 10 } }
    local mse = nn.MSELoss()
    local opt = optimizer.Adam{ parameters = net:parameters(),
                                learning_rate = 0.01 }
    local y = core.pd_op_full({ 32, 10 }, 0.1, F32, cpu)  -- resident target

    core.set_heap_softmax(8 * 1024 * 1024)  -- 8MB soft limit so the bridge fires
    local losses, samples = {}, {}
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
    core.set_heap_softmax(300 * 1024 * 1024)  -- restore the default

    -- training really runs: the last third's mean loss is below the first
    local n3 = math.floor(steps / 3)
    local head, tail = 0.0, 0.0
    for i = 1, n3 do head = head + losses[i] end
    for i = steps - n3 + 1, steps do tail = tail + losses[i] end
    head, tail = head / n3, tail / n3
    assert(tail < head,
           ("training runs: loss head=%.6g tail=%.6g (must decrease)")
             :format(head, tail))

    -- bounded: max sample <= baseline + 2x soft limit; 240 steps without
    -- reclaim would leak ~72MB, far above the 16MB bound.
    local baseline = samples[1]
    local peak = 0
    for _, s in ipairs(samples) do
      if s > peak then peak = s end
    end
    assert(peak <= baseline + 2 * 8 * 1024 * 1024,
           ("tracked bounded: baseline=%d peak=%d (leak would climb ~72MB)")
             :format(baseline, peak))
    assert(peak <= 64 * 1024 * 1024,
           ("tracked sane absolute: peak=%d"):format(peak))
  end)

  it("explicit free path is safe after training", function()
    -- Small tensors only adjust the thread delta without reaching layer 2's
    -- +-1MB batch threshold, so free() does not write the global ledger
    -- immediately (gc_smoke measured the 1MB case); here we verify the path
    -- is safe: free is idempotent and a collect flushes the delta without
    -- growth.
    local y2 = core.pd_op_full({ 32, 10 }, 0.1, F32, cpu)
    local before_free = core.tracked_bytes()
    y2:free()
    y2:free()                     -- idempotent, does not crash
    collectgarbage("collect")     -- flush the thread delta + reclaim dead shells
    assert(core.tracked_bytes() <= before_free,
           ("free path safe post-train (before=%d now=%d, must not grow)")
             :format(before_free, core.tracked_bytes()))
  end)
end)
