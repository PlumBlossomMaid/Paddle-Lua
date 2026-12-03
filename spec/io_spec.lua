-- busted port of tools/smoke/io_smoke.lua.
-- paddle.io Dataset/DataLoader (single worker, M1 2.11), mirroring 11-io.md
-- sec.5 acceptance + api/io.md contract: 1-based batch numbers, shuffle
-- parity with numpy 2.4.6 (seed=42, via Insight choice), drop_last tails,
-- break+restart, the num_workers>0 factory-only gate, IterableDataset,
-- random_split disjointness/coverage, and default_collate shapes.
-- Insight7 (shuffle RNG, soft dep) comes from the runner env (busted64).

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local io = paddle.io

-- mirrors the +1 conversion of the numpy expected values
-- (0-based -> 1-based, build-test/diag_io_expected.py)
local SEQ_RAW = { 9, 2, 6, 1, 8, 3, 10, 5, 4, 7 }       -- choice(10,rep=false)
local RAND_RAW = { 7, 4, 8, 5, 7, 10 }                   -- choice(10,size=6,rep=true)
local W_RAW = { 3, 5, 4, 2, 1 }                          -- choice(5,rep=false,p=w)
local B_ALL = { { 9, 2, 6, 1 }, { 8, 3, 10, 5 }, { 4, 7 } }
local B_DROP = { { 9, 2, 6, 1 }, { 8, 3, 10, 5 } }

local function eq_list(a, b, msg)
  assert(#a == #b, ("%s (len %d vs %d)"):format(msg, #a, #b))
  for i = 1, #a do
    assert(a[i] == b[i],
           ("%s ([%d]=%s vs %s)"):format(msg, i, tostring(a[i]),
                                        tostring(b[i])))
  end
end

local function tensor_to_list(t)
  local out = {}
  for i = 1, t:numel() do out[i] = t:item(i) end
  return out
end

-- simple map-style dataset: get(i) returns the number i (len samples)
local NumDS = require("pl.class")(io.Dataset)
function NumDS:_init(n)
  self.n = n
end
function NumDS:len()
  return self.n
end
function NumDS:get(i)
  return i
end

local IterDS = require("pl.class")(io.IterableDataset)
function IterDS:_init(n)
  self.n = n
end
function IterDS:iter()
  local i = 0
  return function()
    i = i + 1
    if i > self.n then return nil end
    return i
  end
end

local ds10 = NumDS(10)

describe("paddle.io DataLoader (single worker)", function()
  it("iterates batches numbered from 1 in order", function()
    assert(ds10:is_a(io.Dataset), "NumDS is_a io.Dataset")
    local dl = io.DataLoader{ dataset = ds10, batch_size = 4 }
    local no, batch = dl:iter()()
    assert(no == 1, "first batch number == 1")
    assert(batch:numel() == 4, "first batch has 4 samples")
    eq_list(tensor_to_list(batch), { 1, 2, 3, 4 }, "no-shuffle batch[1]")
    local rows, ii = {}, 0
    for _, b in dl:iter() do
      ii = ii + 1
      rows[ii] = tensor_to_list(b)
    end
    assert(ii == 3, "10 samples / bs 4 -> 3 batches (drop_last=false)")
    eq_list(rows[3], { 9, 10 }, "last partial batch kept")
  end)

  it("shuffle with seed 42 matches numpy bit for bit", function()
    local dlr = io.DataLoader{ dataset = ds10, batch_size = 10,
                               shuffle = true, seed = 42 }
    local _, b1 = dlr:iter()()
    eq_list(tensor_to_list(b1), SEQ_RAW,
            "shuffle seed42 == np.random.choice(10,rep=false)+1")
    local rs = io.RandomSampler{ dataset = ds10, seed = 42 }
    local got = {}
    for v in rs:iter() do got[#got + 1] = v end
    eq_list(got, SEQ_RAW, "RandomSampler seed42 order")
    local rsr = io.RandomSampler{ dataset = ds10, num_samples = 6,
                                  replacement = true, seed = 42 }
    local gotr = {}
    for v in rsr:iter() do gotr[#gotr + 1] = v end
    eq_list(gotr, RAND_RAW, "RandomSampler replace=true num_samples=6")
    -- WeightedRandomSampler(p = {0.1,0.1,0.2,0.2,0.4})
    local rsw = io.WeightedRandomSampler{
      weights = { 0.1, 0.1, 0.2, 0.2, 0.4 },
      num_samples = 5, replacement = false, seed = 42 }
    local gotw = {}
    for v in rsw:iter() do gotw[#gotw + 1] = v end
    eq_list(gotw, W_RAW, "WeightedRandomSampler seed42")
    -- unreproducible parameters raise
    assert(not pcall(function() io.RandomSampler{ dataset = ds10,
      num_samples = 20 } end),
      "RandomSampler num_samples > len without replacement raises")
  end)

  it("drop_last both values keep the correct tail behaviour", function()
    local dld = io.DataLoader{ dataset = ds10, batch_size = 4,
                               drop_last = true }
    local n_batch = 0
    for _ in dld:iter() do n_batch = n_batch + 1 end
    assert(n_batch == 2, "drop_last=true -> 2 full batches")
    local dlb = io.DataLoader{ dataset = ds10, batch_size = 4,
                               shuffle = true, seed = 42 }
    local bi = 0
    for _, b in dlb:iter() do
      bi = bi + 1
      eq_list(tensor_to_list(b), B_ALL[bi],
              ("batch[%d] == b_all"):format(bi))
    end
    assert(bi == 3, "shuffle b_all -> 3 batches")
    local dlbd = io.DataLoader{ dataset = ds10, batch_size = 4,
                                shuffle = true, seed = 42, drop_last = true }
    local bd = 0
    for _, b in dlbd:iter() do
      bd = bd + 1
      eq_list(tensor_to_list(b), B_DROP[bd],
              ("drop_last batch[%d]"):format(bd))
    end
    assert(bd == 2, "shuffle drop_last -> 2 batches")
  end)

  it("break mid-iteration then restart iterates correctly", function()
    local dllo = io.DataLoader{ dataset = ds10, batch_size = 4,
                                shuffle = true, seed = 42 }
    local it1 = dllo:iter()
    local n1 = it1()
    assert(n1 == 1, "break: first iter batch no == 1")
    -- restart = :iter() resets batch numbers to 1; the order is not
    -- compared (one seed at construction, epochs keep consuming the
    -- Insight stream -- numpy global-stream semantics, 11-io.md sec.6 (2)).
    local it2 = dllo:iter()
    local n2, b2 = it2()
    assert(n2 == 1, "reopen: batch no restarts at 1")
    assert(b2 ~= nil and b2:numel() == 4, "reopen: valid size-4 batch")
  end)

  it("num_workers>0 with a Dataset instance raises (factory required)",
     function()
    assert(not pcall(function()
      io.DataLoader{ dataset = ds10, batch_size = 4, num_workers = 4 }
    end), "num_workers=4 with a Dataset instance must raise")
  end)

  it("IterableDataset path + mutual exclusion with samplers", function()
    assert(IterDS(10):is_a(io.IterableDataset), "IterDS is_a IterableDataset")
    local ids = IterDS(10)
    local dli = io.DataLoader{ dataset = ids, batch_size = 4 }
    local irows, ci = {}, 0
    for nnum, b in dli:iter() do
      ci = ci + 1
      irows[ci] = tensor_to_list(b)
      assert(nnum == ci, "IterableDataset batch numbers consecutive")
    end
    assert(ci == 3, "IterableDataset 10 items / bs4 -> 3 batches")
    eq_list(irows[1], { 1, 2, 3, 4 }, "IterableDataset batch[1]")
    eq_list(irows[3], { 9, 10 }, "IterableDataset last partial batch")
    local ok1 = pcall(function() io.DataLoader{ dataset = ids, shuffle = true } end)
    local ok2 = pcall(function() io.DataLoader{ dataset = ids,
      sampler = io.SequenceSampler(ds10) } end)
    local ok3 = pcall(function() io.DataLoader{ dataset = ids,
      batch_sampler = io.BatchSampler{ sampler = io.SequenceSampler(ds10),
                                       batch_size = 2 } } end)
    assert(not ok1 and not ok2 and not ok3,
      "IterableDataset excludes shuffle/sampler/batch_sampler")
  end)

  it("random_split is disjoint and covers everything (absolute + ratio)",
     function()
    local splits = io.random_split(ds10, { 4, 6 })
    assert(splits[1]:len() == 4 and splits[2]:len() == 6,
      "random_split absolute sizes {4,6}")
    local seen, nseen = {}, 0
    for s = 1, 2 do
      for k = 1, splits[s]:len() do
        local v = splits[s]:get(k)   -- Subset:get -> dataset:get returns i
        assert(seen[v] == nil, "random_split: no duplicate index")
        if seen[v] == nil then nseen = nseen + 1 end
        seen[v] = true
      end
    end
    assert(nseen == 10, "random_split: union covers all 10 samples")
    local fsplits = io.random_split(ds10, { 0.8, 0.2 })
    assert(fsplits[1]:len() == 8 and fsplits[2]:len() == 2,
      "random_split fraction {0.8,0.2} -> {8,2}")
  end)

  it("SequenceSampler / BatchSampler / Subset", function()
    local seq = io.SequenceSampler(ds10)
    local sv = {}
    for v in seq:iter() do sv[#sv + 1] = v end
    eq_list(sv, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, "SequenceSampler 1..10")
    local bs = io.BatchSampler{ sampler = seq, batch_size = 3,
                                drop_last = true }
    assert(bs:len() == 3, "BatchSampler len(10/3 drop) == 3")
    local bsv = {}
    for b in bs:iter() do bsv[#bsv + 1] = b end
    assert(#bsv == 3, "BatchSampler iter -> 3 batches")
    eq_list(bsv[2], { 4, 5, 6 }, "BatchSampler batch[2] == {4,5,6}")
    local sub = io.Subset{ dataset = ds10, indices = { 3, 7, 1 } }
    assert(sub:len() == 3, "Subset len == 3")
    assert(sub:get(2) == 7, "Subset:get(2) == 7 (dataset:get(7))")
  end)

  it("default_collate: numbers -> Tensor, multiple fields -> pl.List", function()
    local coll1 = io.default_collate({ 1, 2, 3 })
    eq_list(tensor_to_list(coll1), { 1, 2, 3 },
            "default_collate numbers -> Tensor")
    local tdset = io.TensorDataset{
      tensors = { core.pd_op_full({ 3, 1 }, 1.0, core.PD_DTYPE_FLOAT32,
                                  core.pd_place_new(core.PD_PLACE_CPU, 0)),
                  core.pd_op_full({ 3, 1 }, 2.0, core.PD_DTYPE_FLOAT32,
                                  core.pd_place_new(core.PD_PLACE_CPU, 0)) } }
    assert(tdset:len() == 3, "TensorDataset len == 3")
    local x, y = tdset:get(2)
    assert(x:numel() == 1 and y:numel() == 1,
           "TensorDataset:get multi-return slices")
    local _, btd = io.DataLoader{ dataset = tdset, batch_size = 2 }:iter()()
    assert(type(btd) == "table" and btd.is_a ~= nil
           and btd:is_a(require("pl.List")),
           "multi-field collate -> pl.List")
    assert(btd[1]:numel() == 2 and btd[2]:numel() == 2,
           "pl.List has stacked per-field tensors [2]")
  end)

  -- ③ (2026-12-04): the framework-side dataset/DataLoader methods are
  -- argrule contracts; index misuse is rejected at the Lua layer.
  it("contracts: dataset get(i) bounds, DataLoader iter arity", function()
    local tdset = io.TensorDataset{
      tensors = { core.pd_op_full({ 3, 1 }, 1.0, core.PD_DTYPE_FLOAT32,
                                  core.pd_place_new(core.PD_PLACE_CPU, 0)) } }
    local okt, et = pcall(function() return tdset:get("x") end)
    assert(not okt and tostring(et):find("bad argument #2 'i'", 1, true),
      "get('x'): " .. tostring(et))
    local okz, ez = pcall(function() return tdset:get(0) end)
    assert(not okz and tostring(ez):find("bad argument #2 'i'", 1, true),
      "get(0) rejected: " .. tostring(ez))
    local oko, eo = pcall(function() return tdset:get(4) end)
    assert(not oko and tostring(eo):find("bad argument #2 'i'", 1, true),
      "get(4) out of range: " .. tostring(eo))
    local sub = io.Subset{ dataset = ds10, indices = { 3, 7, 1 } }
    local oks, es = pcall(function() return sub:get(4) end)
    assert(not oks and tostring(es):find("bad argument #2 'i'", 1, true),
      "Subset:get(4) out of range: " .. tostring(es))
    local dl = io.DataLoader{ dataset = ds10, batch_size = 3 }
    local oki, ei = pcall(function() return dl:iter(5) end)
    assert(not oki and tostring(ei):find("too many arguments", 1, true),
      "iter(5) rejected: " .. tostring(ei))
    local okd, ed = pcall(function() return dl.iter(5) end)
    assert(not okd and tostring(ed):find("method calls use ':'", 1, true),
      "dot iter nudge: " .. tostring(ed))
  end)
end)
