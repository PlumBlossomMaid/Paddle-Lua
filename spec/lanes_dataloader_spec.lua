-- busted port of tools/smoke/lanes_dataloader_smoke.lua.
-- DataLoader multi-worker via Lanes (M2 3.2, 13-lanes.md sec.6 acceptance
-- + api/io.md sec.4/sec.6): num_workers=2/4 match single-worker batches
-- bit for bit, fixed-seed shuffle order parity (sampling lives in the main
-- lane's batch_sampler), drop_last tails, worker error propagation with
-- batch context, break + re-iter cleanup, and the factory-form contract
-- gates. The lanes rock is optional for the single-worker specs but
-- required here; if missing, the describe is not registered (the smoke's
-- SKIP semantics).

-- runtime spec: paddle_core + the lanes rock both live under
-- build-test/dl-deps/luajit-lib (lanes.lua + lanes core DLL)
package.cpath = "./build-test/?.dll;./build-test/dl-deps/luajit-lib/?.dll;"
  .. "./build-test/dl-deps/luajit-lib/?/core.dll;" .. package.cpath
package.path = "./build-test/dl-deps/luajit-lib/?.lua;" .. package.path

local LANES_OK = pcall(require, "lanes")
if not LANES_OK then
  print("lanes_dataloader_spec SKIP: lanes rock not found")
end

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local io = paddle.io

-- factory-function data source: require inside workers (no upvalues,
-- dumpable). spec_helper puts ./spec on package.path and the worker
-- inherits the main lane's paths (io.lua passes them in).
local function factory(cfg)
  local mod = require "lanes_smoke_ds"
  return mod.NumDS(cfg.n)
end

local function tensor_to_list(t)
  local out = {}
  for i = 1, t:numel() do out[i] = t:item(i) end
  return out
end

local function eq_list(a, b, msg)
  assert(#a == #b, ("%s (len %d vs %d)"):format(msg, #a, #b))
  for i = 1, #a do
    assert(a[i] == b[i],
           ("%s ([%d]=%s vs %s)"):format(msg, i, tostring(a[i]),
                                        tostring(b[i])))
  end
end

local function collect_all(nw)
  local dl
  if nw == 0 then
    -- single worker: Dataset instance form (the factory has no upvalues
    -- and only depends on requireable modules, so the main lane constructs
    -- the instance directly; only with multiple workers is the factory
    -- itself sent into a lane)
    dl = io.DataLoader{ dataset = factory{ n = 10 },
                        num_workers = 0, batch_size = 4 }
  else
    dl = io.DataLoader{ dataset = factory, config = { n = 10 },
                        dataset_len = 10, num_workers = nw, batch_size = 4 }
  end
  local rows = {}
  for _, b in dl:iter() do
    rows[#rows + 1] = tensor_to_list(b)
  end
  return rows
end

local function collect_shuffle(nw)
  local dl
  if nw == 0 then
    dl = io.DataLoader{ dataset = factory{ n = 10 },
                        num_workers = 0, batch_size = 4,
                        shuffle = true, seed = 42 }
  else
    dl = io.DataLoader{ dataset = factory, config = { n = 10 },
                        dataset_len = 10, num_workers = nw, batch_size = 4,
                        shuffle = true, seed = 42 }
  end
  local rows = {}
  for _, b in dl:iter() do
    rows[#rows + 1] = tensor_to_list(b)
  end
  return rows
end

if LANES_OK then
describe("paddle.io DataLoader multi-worker (Lanes)", function()
  it("num_workers=2/4 match the single worker bit for bit", function()
    local single = collect_all(0)
    assert(#single == 3, "single worker: 10 samples / bs4 -> 3 batches")
    local two = collect_all(2)
    assert(#two == 3, "num_workers=2: 3 batches")
    eq_list(two[1], single[1], "nw=2 batch[1] == single")
    eq_list(two[2], single[2], "nw=2 batch[2] == single")
    eq_list(two[3], single[3], "nw=2 batch[3] == single (tail kept)")
    local four = collect_all(4)
    eq_list(four[1], single[1], "nw=4 batch[1] == single")
    eq_list(four[2], single[2], "nw=4 batch[2] == single")
    eq_list(four[3], single[3], "nw=4 batch[3] == single")
  end)

  it("fixed-seed multi-worker shuffle order matches the single worker", function()
    -- shuffle sampling lives in the main lane's batch_sampler; workers
    -- only fetch by index, so the order matches naturally
    -- (api/io.md sec.6 pitfall 2)
    local s_single = collect_shuffle(0)
    local s_multi = collect_shuffle(3)
    assert(#s_multi == #s_single, "shuffle nw=3 batch count == single")
    for i = 1, #s_single do
      eq_list(s_multi[i], s_single[i],
              ("shuffle nw=3 batch[%d] == single (seed42)"):format(i))
    end
  end)

  it("a worker error reaches the main lane with batch context", function()
    local ok_err, err_msg = pcall(function()
      local dl = io.DataLoader{
        dataset = function(cfg)
          local mod = require "lanes_smoke_ds"
          return mod.BadDS(cfg.n, cfg.bad_at)
        end,
        config = { n = 10, bad_at = 5 },
        dataset_len = 10, num_workers = 2, batch_size = 4,
      }
      for _ in dl:iter() do end   -- some batch triggers the bad index
    end)
    assert(not ok_err, "bad index in worker must raise")
    assert(tostring(err_msg):find("injected dataset error") ~= nil,
           "worker error message reaches main lane: " .. tostring(err_msg))
    assert(tostring(err_msg):find("batch") ~= nil,
           "worker error carries batch context")
  end)

  it("break + re-iter(): the worker pool is cleaned up", function()
    local dlb = io.DataLoader{
      dataset = factory, config = { n = 10 },
      dataset_len = 10, num_workers = 2, batch_size = 4,
    }
    local it = dlb:iter()
    local n1 = it()
    assert(n1 == 1, "break: first batch number == 1")
    local it2 = dlb:iter()
    local n2, b2 = it2()
    assert(n2 == 1, "reopen: batch no restarts at 1")
    assert(b2 ~= nil and b2:numel() == 4, "reopen: valid size-4 batch")
  end)

  it("factory-form contract gates", function()
    -- instance + num_workers>0 -> error
    assert(not pcall(function()
      local RealDS = require("pl.class")(io.Dataset)
      function RealDS:len() return 10 end
      function RealDS:get(i) return i end
      io.DataLoader{ dataset = RealDS(), num_workers = 2, batch_size = 4 }
    end), "Dataset instance + num_workers>0 must raise (factory required)")
    -- factory + missing dataset_len -> error
    assert(not pcall(function()
      io.DataLoader{ dataset = factory, config = { n = 10 },
                     num_workers = 2, batch_size = 4 }
    end), "factory without dataset_len must raise")
    -- IterableDataset + num_workers>0 -> error
    assert(not pcall(function()
      local IDS = require("pl.class")(io.IterableDataset)
      function IDS:iter() return function() return nil end end
      io.DataLoader{ dataset = IDS(), num_workers = 2, batch_size = 4 }
    end), "IterableDataset + num_workers>0 must raise")
  end)
end)
end  -- LANES_OK guard
