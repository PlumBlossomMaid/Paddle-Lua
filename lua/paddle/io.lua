-- lua/paddle/io.lua -- paddle.io: Dataset/Sampler/DataLoader (single worker)
-- Stage: P11 / M1 (WORKPLAN 2.11).
--
-- Contract: plan/api/io.md; design: plan/modules/11-io.md.
-- Upstream: python/paddle/io/dataloader/{dataset,sampler,batch_sampler,
-- collate}.py + python/paddle/io/reader.py.
--
-- * shuffle's random source = Insight7's choice (user decision 2026-10-22): at a
--   fixed seed Insight and numpy 2.4.6 match bit-for-bit (aligned this session), so at a
--   fixed seed the Lua shuffle order matches Python np.random.choice exactly,
--   which is the precondition for the "training-curve comparison". Insight is a soft dep (foundations.md sec.3.7):
--   when unavailable, shuffle=true raises a clear error, no silent downgrade.
--
-- index semantics (api/io.md sec.3, the whole chain is 1-based): Dataset:get(i), the indices
-- produced by the sampler, Subset.indices, weights subscripts are all 1-based. Insight choice returns
-- a 0..n-1 value array -> the sampler layer +1 (the boundary lives in the library, zero conversion in user code).
--
-- collate outputs pl.List (D-R21); collate's internal intermediate buffer uses a raw table (hot path).
--
-- Lua 5.1 subset (C3).

local class = require "pl.class"
local List = require "pl.List"
local argrule = require "argrule"
local rule = require "argrule.rule"
local paddle_core = require "paddle_core"
local unpack = table.unpack or unpack

-- Lanes (P13 multi-worker; D8 hard dependency). Loaded lazily so that
-- single-worker users never pay the price of starting lanes.core, but the
-- error is actionable (rockspec declares lanes >= 3.16, C6).
local LANES
local function lanes()
  if LANES == nil then
    local ok, m = pcall(require, "lanes")
    if not ok then
      error("paddle.io: num_workers>0 needs Lua Lanes (C6; "
            .. "luarocks install lanes)", 3)
    end
    LANES = m
  end
  return LANES
end

-- Shared LuaTensor metatable probe (same pattern as nn/functional.lua).
local probe = paddle_core.tensor{1}
local TENSOR_MT = getmetatable(probe)
probe = nil
local function is_tensor(v)
  return type(v) == "userdata" and getmetatable(v) == TENSOR_MT
end
local Tensor = argrule.alias { function(v) return is_tensor(v) end }

-- CPU place cache (default_collate's number->tensor needs a place).
local CPU_PLACE
local function cpu_place()
  if CPU_PLACE == nil then
    CPU_PLACE = paddle_core.pd_place_new(paddle_core.PD_PLACE_CPU, 0)
  end
  return CPU_PLACE
end

local F64 = paddle_core.PD_DTYPE_FLOAT64
local I64 = paddle_core.PD_DTYPE_INT64

-- ---------------------------------------------------------------------
-- Insight7 soft dependency (shuffle RNG; user 2026-10-22 decision)
-- ---------------------------------------------------------------------

local INSIGHT = false   -- false = not probed yet

local function insight()
  if INSIGHT == false then
    local ok, mod = pcall(require, "insight")
    INSIGHT = ok and mod or nil
  end
  if INSIGHT == nil then
    error("paddle.io: shuffle needs Insight7 (numpy-aligned RNG; soft "
          .. "dependency, foundations.md §3.7). Install it or pass "
          .. "shuffle=false.", 3)
  end
  return INSIGHT
end

-- Insight int64 Array, 1-based Lua positions, values in [0, n). Read the
-- k-th slot (k 1-based) and return the 0-based value.
local function ins_at(arr, k)
  return arr:get(k - 1)     -- Insight get() is 0-based (insight_lua.cpp:685)
end

-- Draw num_samples indices in [1, n] from the numpy-aligned stream.
-- seeding is not done here: seeded once at construction (see RandomSampler/WeightedRandomSampler
-- ._init), the stream keeps being consumed across epochs, same as numpy's global stream -- re-seeding
-- each iter would give every epoch the same order. When seed==nil we also do not seed (uses Insight's current global seed).
local function choice_indices(n, num_samples, replace)
  local ins = insight()
  local chosen = ins.choice(ins.arange(n), num_samples, replace)
  local out = {}
  for k = 1, num_samples do
    out[k] = ins_at(chosen, k) + 1   -- 0-based value -> 1-based sample index
  end
  return out
end

-- ---------------------------------------------------------------------
-- Dataset (dataset.py: the Dataset protocol; 11-io.md sec.3.1)
-- ---------------------------------------------------------------------

local Dataset = class()
Dataset._name = "Dataset"
Dataset._is_iterable = false   -- map-style base

function Dataset:len()
  error(("'%s' not implement in class %s (must override :len)"
    ):format("len", self._name or "Dataset"), 2)
end

function Dataset:get(i)
  error(("'%s' not implement in class %s (must override :get)"
    ):format("get", self._name or "Dataset"), 2)
end

-- a len-only placeholder dataset for the multi-worker (P13) factory form: the factory function cannot get
-- a real Dataset instance in the main lane to compute len (the instance is only built inside the worker), but
-- the samplers (SequenceSampler/RandomSampler) only need len() to generate the index sequence
-- -- they never call get(). The user provides the length via DataLoader's dataset_len,
-- bit-identical to the single-worker sampler behaviour (api/io.md sec.6 pitfall (2)).
local LenOnlyDS = class(Dataset)
LenOnlyDS._name = "LenOnlyDS"

function LenOnlyDS:_init(n)
  self._len = n
end

function LenOnlyDS:len()
  return self._len
end

function LenOnlyDS:get(i)
  error("LenOnlyDS:get should never be called (P13 placeholder)", 2)
end

local IterableDataset = class(Dataset)
IterableDataset._name = "IterableDataset"
IterableDataset._is_iterable = true

function IterableDataset:iter()
  error(("'%s' not implement in class %s (must override :iter)"
    ):format("iter", self._name or "IterableDataset"), 2)
end

function IterableDataset:get(i)
  error(("'%s' should not be called for %s"):format("get",
    self._name or "IterableDataset"), 2)
end

function IterableDataset:len()
  error(("'%s' should not be called for %s"):format("len",
    self._name or "IterableDataset"), 2)
end

-- ---------------------------------------------------------------------
-- TensorDataset (dataset.py: TensorDataset)
-- ---------------------------------------------------------------------

local TensorDataset = class(Dataset)
TensorDataset._name = "TensorDataset"

-- Accept a list of tensors: TensorDataset({t1,t2}) or
-- TensorDataset{ tensors = {t1,t2} }.
TensorDataset._init = rule {
  { name = "self", type = argrule.table, doc = "pl.class instance (auto)" },
  { name = "tensors", type = argrule.table,
    doc = "list/pl.List of Tensors, same 1st-dim size" },
}(function(self, tensors)
  if tensors ~= nil and type(tensors) == "table"
     and tensors.tensors ~= nil then
    tensors = tensors.tensors
  end
  local n = #tensors
  assert(n > 0, "TensorDataset: tensors should not be empty")
  local first = tensors[1]:shape()[1]
  for i = 1, n do
    assert(is_tensor(tensors[i]),
      ("TensorDataset: element %d is not a Tensor"):format(i))
    assert(tensors[i]:shape()[1] == first,
      "TensorDataset: tensors not have same shape of the 1st dimension")
  end
  self._tensors = tensors
end)

TensorDataset.get = rule {
  { name = "self", type = TensorDataset },
  { name = "i", type = argrule.number,
    check = function(v, args)
      return v % 1 == 0 and v >= 1
        and v <= args[1]._tensors[1]:shape()[1]
    end,
    doc = "1-based sample index" },
}(function(self, i)
  -- i 1-based; each tensor[i] slices along dim 0 (tensor.lua index_number).
  local fields = {}
  for k = 1, #self._tensors do
    fields[k] = self._tensors[k][i]
  end
  return unpack(fields)
end)

TensorDataset.len = rule {
  { name = "self", type = TensorDataset },
}(function(self)
  return self._tensors[1]:shape()[1]
end)

-- ---------------------------------------------------------------------
-- ConcatDataset (dataset.py: ConcatDataset, cumulative_sizes + bisect)
-- ---------------------------------------------------------------------

local ConcatDataset = class(Dataset)
ConcatDataset._name = "ConcatDataset"

ConcatDataset._init = rule {
  { name = "self", type = argrule.table, doc = "pl.class instance (auto)" },
  { name = "datasets", type = argrule.table,
    doc = "list/pl.List of Dataset (no IterableDataset)" },
}(function(self, datasets)
  assert(#datasets > 0, "ConcatDataset: datasets should not be empty")
  for i = 1, #datasets do
    assert(datasets[i]:is_a(Dataset),
      "ConcatDataset: each element should be paddle.io.Dataset")
    assert(not datasets[i]:is_a(IterableDataset),
      "ConcatDataset does not support IterableDataset")
  end
  self._datasets = datasets
  local cum = {}
  local s = 0
  for i = 1, #datasets do
    s = s + datasets[i]:len()
    cum[i] = s
  end
  self._cum = cum
end)

ConcatDataset.len = rule {
  { name = "self", type = ConcatDataset },
}(function(self)
  return self._cum[#self._cum]
end)

ConcatDataset.get = rule {
  { name = "self", type = ConcatDataset },
  { name = "i", type = argrule.number,
    check = function(v, args)
      return v % 1 == 0 and v >= 1 and v <= args[1]._cum[#args[1]._cum]
    end,
    doc = "1-based sample index" },
}(function(self, i)
  -- i 1-based; linear bisect-right over cumulative sizes (small n).
  local ds_i = 1
  while ds_i <= #self._cum and self._cum[ds_i] < i do
    ds_i = ds_i + 1
  end
  local sample_i
  if ds_i == 1 then
    sample_i = i
  else
    sample_i = i - self._cum[ds_i - 1]
  end
  return self._datasets[ds_i]:get(sample_i)
end)

-- ---------------------------------------------------------------------
-- Subset + random_split (dataset.py: Subset / random_split)
-- ---------------------------------------------------------------------

local Subset = class(Dataset)
Subset._name = "Subset"

Subset._init = rule {
  { name = "self", type = argrule.table, doc = "pl.class instance (auto)" },
  { name = "dataset", type = Dataset, doc = "the whole Dataset" },
  { name = "indices", type = argrule.table,
    doc = "list/pl.List of 1-based indices into the whole set" },
}(function(self, dataset, indices)
  if indices ~= nil and type(indices) == "table"
     and indices.indices ~= nil then
    indices = indices.indices
  end
  self._dataset = dataset
  self._indices = indices
end)

Subset.get = rule {
  { name = "self", type = Subset },
  { name = "i", type = argrule.number,
    check = function(v, args)
      return v % 1 == 0 and v >= 1 and v <= #args[1]._indices
    end,
    doc = "1-based sample index within the subset" },
}(function(self, i)
  return self._dataset:get(self._indices[i])
end)

Subset.len = rule {
  { name = "self", type = Subset },
}(function(self)
  return #self._indices
end)

-- Read the i-th element (1-based) of a 1-D LuaTensor as a scalar.
-- t[i] -> index_number -> pd_op_slice with decrease (0-d, numel==1);
-- :item() reads the scalar (tensor.lua / tensor_binding.cc "item").
local function tensor_at(t, i)
  return t[i]:item()
end

-- random_split(dataset, lengths, seed) -> pl.List of Subset
-- lengths are absolute sizes, or fractions summing to ~1 (remainder
-- distributed round-robin like upstream dataset.py:334-344, NOT all to
-- the last split).
-- RNG: seed==nil -> paddle.randperm (pd_op_randperm, 1-based, upstream
--   aligned with dataset.py's randperm); seed given -> Insight randperm
--   (numpy 2.4.6 aligned, reproducible at a fixed seed -- api/io.md sec.2.5 contract).
-- perm is unified to a Lua table: pd_op_randperm via emit_capi returns_index +1 is
--   already 1-based; Insight randperm is 0-based, manually +1 -- both paths agree.
local function random_split(dataset, lengths, seed)
  assert(dataset:is_a(Dataset), "random_split: dataset should be a Dataset")
  local n_total = dataset:len()
  local sum = 0
  for i = 1, #lengths do sum = sum + lengths[i] end
  local is_frac = math.abs(sum - 1) < 1e-6 and sum <= 1
  local sizes = {}
  if is_frac then
    local acc = 0
    for i = 1, #lengths do
      sizes[i] = math.floor(n_total * lengths[i])
      acc = acc + sizes[i]
    end
    local remainder = n_total - acc
    for r = 0, remainder - 1 do
      sizes[(r % #lengths) + 1] = sizes[(r % #lengths) + 1] + 1
    end
  else
    for i = 1, #lengths do sizes[i] = lengths[i] end
  end
  local total = 0
  for i = 1, #sizes do total = total + sizes[i] end
  assert(total == n_total,
    "random_split: sum of lengths does not equal the length of the dataset")
  local perm = {}
  if seed ~= nil then
    local ins = insight()
    ins.seed(seed)
    local chosen = ins.randperm(n_total)   -- 0-based, numpy-aligned
    for k = 1, n_total do
      perm[k] = ins_at(chosen, k) + 1      -- -> 1-based
    end
  else
    local pt = paddle_core.pd_op_randperm(n_total, I64, cpu_place())
    for k = 1, n_total do
      perm[k] = pt[k]:item()               -- already 1-based (+1 in C ABI)
    end
  end
  local splits = List()
  local offset = 0
  for i = 1, #sizes do
    local idx = {}
    for k = 1, sizes[i] do
      idx[k] = perm[offset + k]
    end
    splits:append(Subset{ dataset = dataset, indices = idx })
    offset = offset + sizes[i]
  end
  return splits
end

-- ---------------------------------------------------------------------
-- Sampler base (sampler.py: Sampler)
-- ---------------------------------------------------------------------

local Sampler = class()
Sampler._name = "Sampler"

function Sampler:iter()
  error(("'%s' not implement in class %s (must override :iter)"
    ):format("iter", self._name or "Sampler"), 2)
end

-- SequenceSampler (sampler.py: 1..n, 1-based)
local SequenceSampler = class(Sampler)
SequenceSampler._name = "SequenceSampler"

SequenceSampler._init = rule {
  { name = "self", type = argrule.table, doc = "pl.class instance (auto)" },
  { name = "data_source", type = Dataset, doc = "dataset to sample" },
}(function(self, data_source)
  self._data_source = data_source
end)

function SequenceSampler:iter()
  local n = self._data_source:len()
  local i = 0
  return function()
    i = i + 1
    if i > n then return nil end
    return i
  end
end

function SequenceSampler:len()
  return self._data_source:len()
end

-- RandomSampler (sampler.py: replacement/num_samples; RNG = Insight choice)
local RandomSampler = class(Sampler)
RandomSampler._name = "RandomSampler"

-- seed: at a fixed seed it matches Python np.random.choice bit-for-bit (user decision).
-- seed==nil -> use Insight's global seed (keeps consuming the already-seeded stream, like numpy).
RandomSampler._init = rule {
  { name = "self", type = argrule.table, doc = "pl.class instance (auto)" },
  { name = "dataset", type = Dataset, doc = "dataset to sample" },
  { name = "replacement", type = argrule.boolean, opt = true,
    default = false, doc = "sample with replacement" },
  { name = "num_samples", type = argrule.number, opt = true,
    default = nil, doc = "samples to draw (default: len(dataset))" },
  { name = "seed", type = argrule.number, opt = true, default = nil,
    doc = "reproducible seed (Insight/numpy-aligned)" },
}(function(self, dataset, replacement, num_samples, seed)
  self._dataset = dataset
  self._replacement = replacement
  local n = dataset:len()
  self._num_samples = num_samples or n
  assert(self._num_samples > 0, "num_samples should be a positive integer")
  if not replacement then
    assert(self._num_samples <= n,
      "num_samples should be <= len(dataset) when replacement=false")
  end
  -- seed non-nil: seeded once at construction, the stream keeps being consumed across epochs (numpy semantics).
  if seed ~= nil then insight().seed(seed) end
end)

function RandomSampler:iter()
  local idx = choice_indices(self._dataset:len(), self._num_samples,
                             self._replacement)
  local i = 0
  return function()
    i = i + 1
    if i > #idx then return nil end
    return idx[i]
  end
end

function RandomSampler:len()
  return self._num_samples
end

-- WeightedRandomSampler (sampler.py: _weighted_sample + np.random.choice)
local WeightedRandomSampler = class(Sampler)
WeightedRandomSampler._name = "WeightedRandomSampler"

WeightedRandomSampler._init = rule {
  { name = "self", type = argrule.table, doc = "pl.class instance (auto)" },
  { name = "weights", type = argrule.table,
    doc = "list of non-negative weights (1-based per sample)" },
  { name = "num_samples", type = argrule.number,
    doc = "number of samples to draw" },
  { name = "replacement", type = argrule.boolean, opt = true,
    default = true, doc = "sample with replacement" },
  { name = "seed", type = argrule.number, opt = true, default = nil,
    doc = "reproducible seed" },
}(function(self, weights, num_samples, replacement, seed)
  if weights ~= nil and type(weights) == "table"
     and weights.weights ~= nil then
    weights = weights.weights
  end
  assert(num_samples > 0, "num_samples should be a positive integer")
  local d = #weights
  local nz = 0
  for i = 1, d do
    assert(weights[i] >= 0.0, "weights should be non-negative")
    if weights[i] > 0.0 then nz = nz + 1 end
  end
  assert(nz > 0, "weights should have positive values")
  if not replacement then
    assert(nz >= num_samples,
      "weights positive value count < num_samples when replacement=false")
  end
  self._weights = weights
  self._num_samples = num_samples
  self._replacement = replacement
  -- seed non-nil: seeded once at construction, the stream keeps being consumed across epochs (numpy semantics).
  if seed ~= nil then insight().seed(seed) end
end)

function WeightedRandomSampler:iter()
  local ins = insight()
  local w = self._weights
  local s = 0
  for i = 1, #w do s = s + w[i] end
  local p = {}
  for i = 1, #w do p[i] = w[i] / s end
  -- insight.choice(d, num, replace, p) == np.random.choice(p=...) bitwise
  local chosen = ins.choice(ins.arange(#w), self._num_samples,
                            self._replacement, ins.from_table(p))
  local idx = {}
  for k = 1, self._num_samples do
    idx[k] = ins_at(chosen, k) + 1
  end
  local i = 0
  return function()
    i = i + 1
    if i > #idx then return nil end
    return idx[i]
  end
end

function WeightedRandomSampler:len()
  return self._num_samples
end

-- ---------------------------------------------------------------------
-- BatchSampler (batch_sampler.py: __iter__ + __len__ formulas)
-- ---------------------------------------------------------------------

local BatchSampler = class(Sampler)
BatchSampler._name = "BatchSampler"

BatchSampler._init = rule {
  { name = "self", type = argrule.table, doc = "pl.class instance (auto)" },
  { name = "sampler", type = Sampler, doc = "indices sampler" },
  { name = "batch_size", type = argrule.number, opt = true, default = 1,
    doc = "samples per batch" },
  { name = "drop_last", type = argrule.boolean, opt = true, default = false,
    doc = "drop the last incomplete batch" },
}(function(self, sampler, batch_size, drop_last)
  assert(batch_size > 0, "batch_size should be a positive integer")
  self._sampler = sampler
  self._batch_size = batch_size
  self._drop_last = drop_last
end)

function BatchSampler:iter()
  local it = self._sampler:iter()
  local bs = self._batch_size
  return function()
    local batch = {}
    local k = 0
    while k < bs do
      local idx = it()
      if idx == nil then break end
      k = k + 1
      batch[k] = idx
    end
    if k == 0 then return nil end
    if k < bs and self._drop_last then return nil end
    return batch
  end
end

-- upstream __len__: num += int(not drop_last)*(bs-1); num // bs
function BatchSampler:len()
  local num = self._sampler:len()
  if not self._drop_last then num = num + self._batch_size - 1 end
  return math.floor(num / self._batch_size)
end

-- ---------------------------------------------------------------------
-- default_collate (collate.py: default_collate_fn; api/io.md §2.6)
-- batch = bare Lua array of samples; returns stacked structure
-- (pl.List for multi-field samples)
-- ---------------------------------------------------------------------

local function number_to_tensor(numbers, dtype, place)
  local cols = {}
  for i = 1, #numbers do
    cols[i] = paddle_core.pd_op_full({1}, numbers[i], dtype, place)
  end
  -- concat n x [1] -> [n] (stack would give [n,1])
  return paddle_core.pd_op_concat(cols, 0)
end

local function default_collate(batch)
  local n = #batch
  if n == 0 then return batch end
  local sample = batch[1]
  local t = type(sample)
  if is_tensor(sample) then
    local cols = {}
    for i = 1, n do cols[i] = batch[i] end
    -- call the C ABI directly, not through _ops/stack.lua's 1-based->0-based wrapper
    -- (stack.lua: if axis > 0 then axis = axis - 1 end); axis is already
    -- C++ 0-based: concat the batch along new axis 0 -> [n, ...] (np.stack axis=0).
    return paddle_core.pd_op_stack(cols, 0)
  elseif t == "number" then
    local all_int = true
    for i = 1, n do
      if batch[i] % 1 ~= 0 then all_int = false break end
    end
    return number_to_tensor(batch, all_int and I64 or F64, cpu_place())
  elseif t == "string" then
    return batch   -- bare table, no Tensor conversion (api/io.md §2.6)
  elseif t == "table" then
    local is_map = false
    for k in pairs(batch[1]) do
      if type(k) == "string" then is_map = true break end
    end
    if is_map then
      local out = {}
      for k in pairs(batch[1]) do
        local col = {}
        for i = 1, n do col[i] = batch[i][k] end
        out[k] = default_collate(col)
      end
      return out
    else
      local nf = #batch[1]
      for i = 1, n do
        assert(#batch[i] == nf,
          "default_collate: fields number not same among samples in a batch")
      end
      local out = List()
      for k = 1, nf do
        local col = {}
        for i = 1, n do col[i] = batch[i][k] end
        out:append(default_collate(col))
      end
      return out
    end
  end
  error(("default_collate: unsupported sample type %s"):format(t), 2)
end

-- ---------------------------------------------------------------------
-- DataLoader (reader.py: __init__ mutual exclusions all front-loaded to construction; single worker)
-- ---------------------------------------------------------------------

local DataLoader = class()
DataLoader._name = "DataLoader"

-- constructor param mutual exclusions (api/io.md sec.2.3, all raised in _init):
--   batch_sampler ↔ batch_size/shuffle/drop_last/sampler
--   sampler        ↔ shuffle
--   IterableDataset + sampler/shuffle/batch_sampler -> error
--   num_workers > 0 -> "not implemented yet" (api/io.md sec.7, P13)
DataLoader._init = rule {
  { name = "self", type = argrule.table, doc = "pl.class instance (auto)" },
  { name = "dataset", type = argrule.Union{ Dataset, argrule.func },
    doc = "Dataset instance (num_workers=0) or pure factory fn (P13)" },
  { name = "batch_size", type = argrule.number, opt = true, default = 1,
    doc = "samples per batch" },
  { name = "shuffle", type = argrule.boolean, opt = true, default = false,
    doc = "shuffle each epoch (RNG = Insight choice)" },
  { name = "drop_last", type = argrule.boolean, opt = true, default = false,
    doc = "drop the last incomplete batch" },
  { name = "num_workers", type = argrule.number, opt = true, default = 0,
    doc = "0 = single worker; >0 = Lanes worker pool (P13)" },
  { name = "config", type = argrule.table, opt = true, default = nil,
    doc = "pure-data config passed to the dataset factory (multi-worker)" },
  { name = "dataset_len", type = argrule.number, opt = true, default = nil,
    doc = "sample count for factory datasets (multi-worker; sampler needs it)" },
  { name = "collate_fn", type = argrule.func, opt = true,
    default = nil, doc = "default collate if nil" },
  { name = "sampler", type = Sampler, opt = true, default = nil,
    doc = "custom indices sampler (mutually exclusive with shuffle)" },
  { name = "batch_sampler", type = BatchSampler, opt = true, default = nil,
    doc = "custom batch sampler (overrides batch_size/shuffle/drop_last)" },
  { name = "prefetch", type = argrule.number, opt = true, default = 2,
    doc = "reserved for P13 (Lanes)" },
  { name = "seed", type = argrule.number, opt = true, default = nil,
    doc = "reproducible shuffle seed (Insight/numpy aligned)" },
}(function(self, dataset, batch_size, shuffle, drop_last, num_workers,
          config, dataset_len, collate_fn, sampler, batch_sampler,
          prefetch, seed)
  self._dataset = dataset
  self._prefetch = prefetch
  self._config = config

  assert(num_workers >= 0, "num_workers should be a non-negative value")
  self._num_workers = num_workers

  -- P13 factory form: dataset is a function (num_workers>0, built inside the worker).
  -- the main lane does not run the factory -- the sampler only needs len, use a LenOnlyDS placeholder.
  local is_factory = type(dataset) == "function"
  if is_factory then
    assert(num_workers > 0,
      "paddle.io: a dataset factory function requires num_workers > 0 "
      .. "(P13 multi-worker; single worker takes a Dataset instance)")
    assert(dataset_len ~= nil and dataset_len > 0,
      "paddle.io: num_workers>0 with a dataset factory needs "
      .. "dataset_len (sample count for the sampler)")
    dataset = LenOnlyDS(dataset_len)
  else
    assert(num_workers == 0,
      "paddle.io: num_workers>0 requires a dataset factory function "
      .. "(P13; got a Dataset instance instead)")
  end

  local is_iter = dataset:is_a(IterableDataset)
  if is_iter then
    assert(num_workers == 0,
      "paddle.io: IterableDataset does not support num_workers > 0")
    assert(not shuffle, "IterableDataset not support shuffle")
    assert(sampler == nil, "IterableDataset expect unspecified sampler")
    assert(batch_sampler == nil,
      "IterableDataset expect unspecified batch_sampler")
    self._batch_size = batch_size
    self._collate_fn = collate_fn or default_collate
    self._batch_sampler = nil
    return
  end

  if batch_sampler ~= nil then
    assert(batch_size == 1 and not shuffle and not drop_last,
      "batch_size/shuffle/drop_last should not be set when "
        .. "batch_sampler is given")
    assert(sampler == nil,
      "sampler should not be set when batch_sampler is given")
    self._batch_sampler = batch_sampler
  else
    if sampler ~= nil then
      assert(not shuffle,
        "shuffle should be False when sampler is set")
    else
      sampler = shuffle
          and RandomSampler{ dataset = dataset, seed = seed }
          or SequenceSampler(dataset)
    end
    self._batch_sampler = BatchSampler{
      sampler = sampler, batch_size = batch_size, drop_last = drop_last,
    }
  end
  self._collate_fn = collate_fn or default_collate
end)

DataLoader.len = rule {
  { name = "self", type = DataLoader },
}(function(self)
  return self._batch_sampler:len()
end)

-- :iter() returns an iterator function; the first return value is the batch
-- number (1-based, never nil), the second return value is the batch
-- (11-io.md sec.4 pitfall (1)).
DataLoader.iter = rule {
  { name = "self", type = DataLoader },
}(function(self)
  if self._num_workers > 0 then
    if type(self._dataset) == "function" then
      -- factory dataset: built inside the worker, the main lane does not check the type
    elseif self._dataset:is_a(IterableDataset) then
      error("paddle.io: IterableDataset does not support num_workers > 0",
            2)
    end
    return self:_make_multiworker_iter()
  end
  if self._dataset:is_a(IterableDataset) then
    return self:_make_iterable_iter()
  end
  local bs_iter = self._batch_sampler:iter()
  local batch_no = 0
  local collate_fn = self._collate_fn
  local ds = self._dataset
  return function()
    local indices = bs_iter()
    if indices == nil then return nil end
    batch_no = batch_no + 1
    local samples = {}
    for k = 1, #indices do
      local fields = { ds:get(indices[k]) }
      if #fields == 1 then
        samples[k] = fields[1]
      else
        samples[k] = fields
      end
    end
    return batch_no, collate_fn(samples)
  end
end)

-- IterableDataset single-worker path: take samples in order, emit a batch when batch_size is full
-- (the short last batch is kept, same as map's drop_last=false semantics).
function DataLoader:_make_iterable_iter()
  local ds = self._dataset
  local gen = ds:iter()
  local bs = self._batch_size
  local collate_fn = self._collate_fn
  local batch_no = 0
  return function()
    local samples = {}
    local k = 0
    while k < bs do
      local fields = { gen() }
      if fields[1] == nil then break end
      k = k + 1
      if #fields == 1 then
        samples[k] = fields[1]
      else
        samples[k] = fields
      end
    end
    if k == 0 then return nil end
    batch_no = batch_no + 1
    return batch_no, collate_fn(samples)
  end
end

-- ---------------------------------------------------------------------
-- DataLoader multi-worker protocol (P13 / M2 3.2, 13-lanes.md sec.4.2)
--
-- data flow (the main-lane sampler stays unchanged -> order identical):
--   the main lane sends each batch-index table produced by batch_sampler through Linda "index"
--   to the workers; a worker re-requires paddle in a fresh lua_State, builds the
--   dataset (factory function + pure-data config, see below), for each index calls ds:get(i),
--   collates into a batch, and registry_put swaps every Tensor in the batch
--   for an integer id, sends it back through Linda "batch" for ordered collection in the main lane; the main lane
--   registry_take restores the Tensor.
--
-- what crosses lanes (13-lanes.md sec.4.2/4.3):
--   numbers/strings/pure-data tables    ok
--   Tensor                             ok handle-table fallback (passes only integer ids, registry.cc Group10)
--   Lua functions                       ok only if string.dump-serialisable (factory functions must have no upvalues)
--   pl.class instances                  no metatable-heavy objects (the doc forbids them)
--   Insight Array                       no userdata (the doc forbids it -> transform stays inside get)
--
-- the worker node itself is a pure function string.dump-serialised into the lane, forbidden to
-- reference any local of this module; all dependencies (package path, factory, config, linda) come in via
-- parameters. const/param names carry an _ prefix to avoid 5.1's upvalue-capture ambiguity.
-- ---------------------------------------------------------------------

-- worker count cap and timeout (seconds), avoiding millisecond busy-loops
-- Worker cold-start may need to construct a heavy dataset (e.g. Cifar10:
-- ~7s pure-Lua pickle parse of the 150MB archive + DLPack) before the
-- first batch can be produced. Must exceed that, else the main lane times
-- out waiting for the first reply. Genuine worker errors still surface via
-- the {batch_no,err} path, so a large value only relaxes the first-reply wait.
local _WORKER_STOP_TIMEOUT = 120.0

-- worker node: runs in the lane's fresh lua_State. The function body reaches the lane via Lanes
-- string.dump, so it cannot reference any upvalue of this module -- all
-- external deps come in via parameters, helper functions are defined inside the body (created at runtime,
-- not part of the dump). When collate_fn is nil use the
-- paddle.io.default_collate required inside the worker (io.lua is the same source, behaviour matches the main lane).
--
-- protocol:
--   linda:receive waits for "index" (the main lane sends {batch_no, indices})
--   batch_no = the main lane's batch counter (the anchor of order consistency)
--   on success linda:send("batch", { batch_no=.., packed=.. })
--   on failure linda:send("batch", { batch_no=.., err=.. })
--   on "stop" it exits
local function _worker_node(ppath, pcpath, factory, config, collate_fn,
                            linda)
  package.path = ppath
  package.cpath = pcpath
  local core = require "paddle_core"
  core.init()
  -- build the dataset; the factory must be a pure function with no upvalues (user contract,
  -- dataloader.md sec.4), so its bytecode can be Lanes-serialised across states.
  local ds = factory(config)
  -- collate: when nil use the default (the worker re-requires paddle.io for the default
  -- collate; do not bring it from the main lane, to avoid a broken upvalue at dump time)
  local collate = collate_fn
  if collate == nil then
    collate = require("paddle.io").default_collate
  end
  -- recursive pack: LuaTensor -> registry id; tables -> recurse per key; the rest as-is.
  -- defined inside the function body: the recursive self-reference is a runtime closure, not part of the dump.
  local function pack(v)
    local t = type(v)
    if t == "userdata" then
      local id = core.tensor_registry_put(v)  -- non-Tensor raises here
      return { __t = id }
    elseif t == "table" then
      local out = {}
      for k, sub in pairs(v) do
        out[k] = pack(sub)
      end
      return out
    end
    return v
  end
  while true do
    local key, msg = linda:receive(nil, "index", "stop")
    if key == nil or key == "stop" then return end
    local batch_no, indices = msg[1], msg[2]
    local ok, batch = pcall(function()
      local samples = {}
      for k = 1, #indices do
        local fields = { ds:get(indices[k]) }
        if #fields == 1 then
          samples[k] = fields[1]
        else
          samples[k] = fields
        end
      end
      return collate(samples)
    end)
    if not ok then
      linda:send("batch", { batch_no = batch_no, err = tostring(batch) })
    else
      local ok2, packed = pcall(pack, batch)
      if not ok2 then
        linda:send("batch",
                   { batch_no = batch_no, err = tostring(packed) })
      else
        linda:send("batch", { batch_no = batch_no, packed = packed })
      end
    end
  end
end

-- main-lane unpack: the inverse of pack (id -> registry_take).
-- used only in the main lane, no dump needed, may reference this module's upvalues.
local function _unpack_batch(packed)
  if type(packed) == "table" then
    if packed.__t ~= nil then
      local t = paddle_core.tensor_registry_take(packed.__t)
      if t == nil then
        error("paddle.io: multi-worker batch id " .. tostring(packed.__t)
              .. " already taken", 3)
      end
      return t
    end
    local out = {}
    for k, v in pairs(packed) do
      out[k] = _unpack_batch(v)
    end
    return out
  end
  return packed
end

-- multi-worker iterator: main-lane side. Each iter() tears down the old pool and builds a new one.
-- order guarantee: batch_no is assigned by the main lane incrementing from 1, collected and
-- cached, produced in batch_no order -- bit-identical to the single-worker path's output order
-- (api/io.md sec.6 pitfall (2)).
function DataLoader:_make_multiworker_iter()
  local lns = lanes()
  if self._lanes then
    self._lanes.shutdown()
    self._lanes = nil
  end
  local nw = self._num_workers
  local linda = lns.linda()
  local factory = self._dataset
  assert(type(factory) == "function",
    "paddle.io: num_workers>0 requires dataset to be a factory function "
    .. "taking a pure-data config (dataloader.md §4); got "
    .. type(factory))
  local config = self._config or {}
  local ppath, pcpath = package.path, package.cpath

  -- the default collate is not passed across lanes (_worker_node contract: pass nil -> the worker
  -- re-requires paddle.io for the default collate; a function carrying paddle_core C-function upvalues
  -- cannot be passed by name across states -- the target lane has not required paddle_core yet).
  local collate_arg = self._collate_fn
  if collate_arg == default_collate then collate_arg = nil end
  local handles = {}
  for w = 1, nw do
    handles[w] = lns.gen("*", _worker_node)(ppath, pcpath, factory,
                                            config, collate_arg, linda)
  end

  local bs_iter = self._batch_sampler:iter()
  local expected, pending = 1, {}
  local sent = 0          -- batches sent so far (also the next batch_no)
  local in_flight = 0     -- batches sent but not yet collected
  local exhausted = false

  local function shutdown()
    for _ = 1, nw do linda:send("stop", true) end
    for w = 1, nw do
      pcall(function() handles[w]:join(_WORKER_STOP_TIMEOUT) end)
    end
    self._lanes = nil
  end

  -- pop one packet from pending in expected order, return (batch_no, batch) or nil
  local function drain()
    local p = pending[expected]
    if p == nil then return nil end
    pending[expected] = nil
    expected = expected + 1
    if p.err then
      error(("paddle.io: worker error at batch %s: %s"):format(
        tostring(p.batch_no), p.err), 2)
    end
    return p.batch_no, _unpack_batch(p.packed)
  end

  local next_batch
  next_batch = function()
    while true do
      -- top up until the window is full or the source is exhausted (window = nw*2, prevents the main lane idle-waiting)
      if not exhausted then
        while in_flight < nw * 2 do
          local indices = bs_iter()
          if indices == nil then
            exhausted = true
            break
          end
          sent = sent + 1
          linda:send("index", { sent, indices })
          in_flight = in_flight + 1
        end
      end
      local bno, batch = drain()
      if bno then return bno, batch end
      if exhausted and in_flight == 0 then
        shutdown()
        self._lanes = nil
        return nil
      end
      -- collect one worker result
      local key, res = linda:receive(_WORKER_STOP_TIMEOUT, "batch")
      if key == nil or res == nil then
        error("paddle.io: worker lane timed out (no batch reply)", 2)
      end
      in_flight = in_flight - 1
      pending[res.batch_no] = res   -- {batch_no=, packed=|err=}
    end
  end

  self._lanes = { shutdown = shutdown }
  return next_batch
end

-- ---------------------------------------------------------------------
-- module exports (api/io.md sec.1, P11 scope)
-- ---------------------------------------------------------------------

return {
  Dataset = Dataset,
  IterableDataset = IterableDataset,
  TensorDataset = TensorDataset,
  ConcatDataset = ConcatDataset,
  Subset = Subset,
  random_split = random_split,
  Sampler = Sampler,
  SequenceSampler = SequenceSampler,
  RandomSampler = RandomSampler,
  WeightedRandomSampler = WeightedRandomSampler,
  BatchSampler = BatchSampler,
  DataLoader = DataLoader,
  default_collate = default_collate,
}