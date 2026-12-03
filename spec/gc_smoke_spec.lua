-- busted port of tools/smoke/gc_smoke.lua.
-- M2 3.3 GC layers 1-3 + 5-8 heap tracking (14-gc.md sec.3.1 / sec.3.2,
-- THGeneral.c port). Covers D6 (default ON), accounting (+bytes at
-- LuaTensor birth, -bytes at death), the 1MB batch + softmax path
-- (gc.cc), the toggle (paddle.set_heap_tracking, argrule-wrapped), the
-- diagnostic surface (heap_tracking / tracked_bytes), the OOM rescue
-- callback, and t:free() explicit release.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"

local CPU = core.PD_PLACE_CPU
local F32 = core.PD_DTYPE_FLOAT32
local cpu = core.pd_place_new(CPU, 0)

describe("paddle heap-tracking GC layers", function()
  it("D6: heap tracking defaults ON", function()
    assert(paddle.heap_tracking() == true, "heap tracking defaults ON (D6)")
    assert(core.heap_tracking() == true,
           "core.heap_tracking mirrors paddle.heap_tracking")
  end)

  it("accounting: live tensor bytes are tracked", function()
    local base = core.tracked_bytes()
    local big = core.pd_op_full({100, 100, 100}, 1.0, F32, cpu)  -- 1e6 * 4B
    assert(big:numel() == 100 * 100 * 100, "big tensor numel")
    -- The ledger must have grown by >= the tensor's own bytes (other live
    -- shells may add a little noise, but never less than this tensor).
    local after_alloc = core.tracked_bytes()
    assert(after_alloc >= base + 100 * 100 * 100 * 4,
           ("tracked grew by >= 4MB: base=%d after=%d")
             :format(base, after_alloc))
  end)

  it("death: dropping the shell releases the claim", function()
    collectgarbage("collect")
    local base = core.tracked_bytes()
    local big = core.pd_op_full({100, 100, 100}, 1.0, F32, cpu)
    big = nil
    collectgarbage("collect")  -- LuaTensor dtor -> pd_gc_account(-bytes)
    local after_free = core.tracked_bytes()
    assert(after_free <= base + 100 * 100 * 100 * 4,
           ("tracked released after collect: base=%d after=%d")
             :format(base, after_free))
  end)

  it("toggle: disabled tracking freezes the ledger", function()
    local prev = paddle.set_heap_tracking{ on = false }
    assert(paddle.heap_tracking() == false,
           "paddle.set_heap_tracking(false) works")
    local before_off = core.tracked_bytes()
    local temp = core.pd_op_full({50, 50, 50}, 2.0, F32, cpu)
    assert(core.tracked_bytes() == before_off,
           ("disabled: tracked frozen (was %d)"):format(before_off))
    temp = nil
    collectgarbage("collect")
    paddle.set_heap_tracking{ on = true }
    assert(paddle.heap_tracking() == true, "re-enabled")
  end)

  it("softmax -> bridge -> full collect reclaims dead shells", function()
    -- Deterministic end-to-end: with a 1MB softmax, every positive flush
    -- past it runs the thread-local bridge (module.cc gc_softmax_bridge
    -- -> lua_gc(L, LUA_GCCOLLECT)). A dead shell NEVER collectgarbage()'d
    -- manually must be reclaimed by the bridge's collect during the NEXT
    -- allocation's flush.
    core.set_heap_softmax(1024 * 1024)             -- 1MB cap
    paddle.set_heap_tracking{ on = true }
    local base = core.tracked_bytes()
    local dead_a = core.pd_op_full({512, 512}, 1.0, F32, cpu)  -- 1MB
    local dead_b = core.pd_op_full({512, 512}, 1.0, F32, cpu)  -- 1MB
    local after_two = core.tracked_bytes()
    assert(after_two >= base + 2 * 512 * 512 * 4,
           "softmax path: 2MB ledged (was " .. base .. ")")
    dead_a, dead_b = nil, nil
    -- Next 1MB allocation: delta crosses the batch again -> flush -> the
    -- bridge's lua_gc reclaims the two dead shells, so the ledger returns
    -- to ~base+1MB.
    local alive = core.pd_op_full({512, 512}, 1.0, F32, cpu)
    local after_bridge = core.tracked_bytes()
    assert(after_bridge <= base + 512 * 512 * 4 + 4096,
           ("bridge collect reclaimed dead shells: was %d now %d")
             :format(after_two, after_bridge))
    alive = nil
    core.set_heap_softmax(300 * 1024 * 1024)       -- restore default
    collectgarbage("collect")
  end)

  it("layers 6-8: OOM rescue callback reclaims dead shells", function()
    -- Real CPU allocation failures never route through RetryAllocator (it
    -- wraps only GPU/XPU -- allocator_facade.cc:403/979/987/1408), so
    -- pd_gc_fire_oom drives the SAME registered callback deterministically;
    -- this proves callback -> per-thread bridge -> lua_gc(GCCOLLECT) ->
    -- LuaTensor dtor -> -bytes -> freed-byte-retry plumbing end to end.
    core.set_heap_softmax(300 * 1024 * 1024)
    paddle.set_heap_tracking{ on = true }
    collectgarbage("collect")
    local base7 = core.tracked_bytes()
    local oom_a = core.pd_op_full({1024, 1024}, 1.0, F32, cpu)  -- 4MB
    local oom_b = core.pd_op_full({1024, 1024}, 1.0, F32, cpu)  -- 4MB
    local held = core.tracked_bytes()
    assert(held >= base7 + 2 * 1024 * 1024 * 4,
           "oom: 8MB dead-able tensors allocated")
    oom_a, oom_b = nil, nil
    local freed = core.gc_fire_oom(0)   -- drive callback; fake_bytes unused
    assert(freed > 0,
           ("oom: callback lua_gc freed %d bytes"):format(freed))
    local after_oom = core.tracked_bytes()
    assert(after_oom <= base7 + 1024 * 1024 * 4,
           ("oom: ledger back to ~base after callback (was %d now %d)")
             :format(held, after_oom))
    -- Reentry safety + no-crash: a second fire with nothing to reclaim
    -- must return a small/zero freed count without crashing or recursing
    -- (thread_local g_in_oom_callback guard, 14-gc.md pitfall 1).
    local freed2 = core.gc_fire_oom(0)
    assert(freed2 < 1024 * 1024,
           ("oom: second fire mostly idempotent (freed2=%d)"):format(freed2))
    collectgarbage("collect")
  end)

  it("layer 5: t:free() charges the ledger immediately (no GC wait)", function()
    paddle.set_heap_tracking{ on = true }
    collectgarbage("collect")
    local base8 = core.tracked_bytes()
    local free_t = core.pd_op_full({512, 512}, 1.0, F32, cpu)  -- 1MB
    local held8 = core.tracked_bytes()
    assert(held8 >= base8 + 512 * 512 * 4,
           ("free: 1MB tensor accounted (base=%d held=%d)")
             :format(base8, held8))
    free_t:free()
    assert(core.tracked_bytes() == base8,
           ("free: ledger dropped immediately (was %d now %d)")
             :format(held8, core.tracked_bytes()))
    free_t:free()  -- idempotent: no double free, no double charge
    assert(core.tracked_bytes() == base8, "free: second free() idempotent")
    free_t = nil
    collectgarbage("collect")  -- dtor sees h==nullptr, no-op (tensor.cc:229)
  end)
end)
