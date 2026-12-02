-- tools/smoke/nn_containers_smoke.lua -- M1 2.9.5: paddle.nn containers
-- (Sequential / LayerList / LayerDict). Mirrors the behaviour the Python container tests
-- assert:
--   test/legacy_test/test_layerlist.py        (empty-list insert boundaries)
--   test/legacy_test/test_imperative_container_layerlist.py
--       (append/insert/extend/negative index/len/forward in order by shape)
--   nn.md sec.2.2                            (construction, len, iter forms)
--   container.py LayerDict (construction/update/keys/values/len/iter)
--
-- covers:
--   LayerList: variadic construction, len, iter (1-based), numeric index (positive/negative),
--     append/insert (boundaries and shift order)/extend, state_dict key names 0-based
--     (D-R15, character-for-character identical to Python), is_a(nn.Layer)
--   Sequential: plain construction + named-pair construction, forward runs in order (probe layer),
--     append/insert/extend, numeric/string index, state_dict key prefix
--   LayerDict: construction, update (new key/overwrite key), keys/values/iter order, len
--   5.1 behaviour: #ml == 0 (the mirror of ipairs running empty, see nn.md sec.4 diff 4)
--   argrule gates: bad construction (non-Layer element / named pair missing name) raises
--
-- Run (from the repo root, same env as nn_layers_smoke):
--   PATH=<paddle runtime dll dirs>;$PATH luajit tools/smoke/nn_containers_smoke.lua

package.cpath = "./build-test/?.dll;" .. package.cpath
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local nn = paddle.nn

local F32 = core.PD_DTYPE_FLOAT32
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)

local ntests = 0
local function check(cond, msg)
  ntests = ntests + 1
  if not cond then
    error(("assertion #%d failed: %s"):format(ntests, msg), 2)
  end
end

local function close(a, b, msg)
  ntests = ntests + 1
  local err = math.abs(a - b) / math.max(1.0, math.abs(b))
  if not (err < 1e-5) then
    error(("assertion #%d failed: %s (got %.7g, want %.7g, rel %.2e)"
      ):format(ntests, msg, a, b, err), 2)
  end
end

local function item(t, i)
  return t:item(i or 1)
end

local function ctensor(shape, v, dtype)
  return core.pd_op_full(shape, v, dtype or F32, CPU)
end

local function shape_of(t)
  return t:shape()
end

-- layer probe: forward appends tag to the input table and returns the same table -- verifies containers
-- "run in order + pass arguments", independent of any tensor values (pure Lua layer).
-- construction must use the positional call SeqProbe("a"): pl.class's table call SeqProbe{ "a" }
-- would pass the whole { "a" } table as the single argument to _init(tag), making tag a table, not a string.
local class = require "pl.class"
local SeqProbe = class(nn.Layer)
SeqProbe._name = "SeqProbe"
function SeqProbe:_init(tag)
  self:super()
  self.tag = tag
end
function SeqProbe:forward(x)
  x[#x + 1] = self.tag
  return x
end

-- ---------------------------------------------------------------------
-- 1. LayerList: construction / len / iter / index
-- ---------------------------------------------------------------------
local l1, l2, l3 = nn.Linear{2, 4}, nn.Linear{4, 8}, nn.Linear{8, 2}
local ml = nn.LayerList{ l1, l2, l3 }
check(ml:len() == 3, "LayerList len == 3")
check(ml[1] == l1 and ml[2] == l2 and ml[3] == l3, "LayerList index 1-based")
check(ml[-1] == l3, "LayerList negative index -1 -> last")
check(ml[-3] == l1, "LayerList negative index -3 -> first")
check(ml[4] == nil, "LayerList out-of-range index -> nil")
check(ml:is_a(nn.Layer), "LayerList is_a(nn.Layer) (D27)")
check(#ml == 0, "5.1: #ml == 0 (ipairs runs empty, nn.md §4 diff 4)")
local seen = {}
for i, l in ml:iter() do
  seen[#seen + 1] = { i, l }
end
check(#seen == 3 and seen[1][1] == 1 and seen[3][2] == l3,
  "LayerList iter is 1-based in order")

-- ---------------------------------------------------------------------
-- 2. LayerList: append / insert / extend (mirroring container.py semantics)
-- ---------------------------------------------------------------------
local ml2 = nn.LayerList{}
ml2:append(l1)
ml2:append(l2)
check(ml2:len() == 2 and ml2[2] == l2, "LayerList append")
local lx = nn.Linear{2, 2}
ml2:insert(1, lx)
check(ml2:len() == 3 and ml2[1] == l1 and ml2[2] == lx and ml2[3] == l2,
  "LayerList insert(1) shifts right")
local ly = nn.Linear{2, 2}
ml2:insert(-1, ly)
-- Python [l1,lx,l2].insert(-1, ly) → index=-1+3=2 → [l1,lx,ly,l2]
-- (0-based);Lua 1-based:ml2[3]==ly, ml2[4]==l2(container.py:689-695)
check(ml2:len() == 4 and ml2[3] == ly and ml2[4] == l2,
  "LayerList insert(-1) == before last (container.py:689-695)")
-- empty-list insert(0) succeeds, insert(1) raises (test_layerlist.py mirror)
local mt0 = nn.LayerList{}
mt0:insert(0, l1)
check(mt0:len() == 1 and mt0[1] == l1, "LayerList empty insert(0) ok")
local okk = pcall(function() nn.LayerList{}:insert(1, l1) end)
check(not okk, "LayerList empty insert(1) must raise (test_layerlist.py)")
-- extend
local ml3 = nn.LayerList{}
ml3:extend({ l1, l2 })
check(ml3:len() == 2 and ml3[1] == l1 and ml3[2] == l2, "LayerList extend")
-- state_dict key names 0-based (D-R15, character-for-character identical to Python)
local mlsd = nn.LayerList{ nn.Linear{2, 3} }
local sd = mlsd:state_dict()
check(sd["0.weight"] ~= nil and sd["0.bias"] ~= nil,
  "LayerList state_dict keys are 0-based (\"0.weight\")")
check(sd["1.weight"] == nil, "LayerList state_dict has no phantom key")

-- ---------------------------------------------------------------------
-- 3. Sequential: construction + forward in order (probe layer) + named pairs
-- ---------------------------------------------------------------------
-- SeqProbe is a plain pl.class class (no argrule): must use the positional call SeqProbe("a")
-- -- the table call SeqProbe{ "a" } = SeqProbe({ "a" }), and pl.class passes the whole table
-- as the single argument to _init(tag), making tag a table, not a string.
local seq = nn.Sequential{ SeqProbe("a"), SeqProbe("b"), SeqProbe("c") }
local acc = seq({})
check(acc[1] == "a" and acc[2] == "b" and acc[3] == "c",
  "Sequential forward runs layers in order")
check(seq:len() == 3, "Sequential len")
check(seq[1] ~= nil and seq[3] ~= nil, "Sequential int index works")
-- named-pair construction (the (name, layer) pair list form of container.py:808-816)
local seq2 = nn.Sequential{ { "fc1", SeqProbe("a") },
                             { "fc2", SeqProbe("b") } }
check(seq2:len() == 2, "Sequential named pairs len")
check(seq2["fc1"] ~= nil and seq2["fc2"] ~= nil,
  "Sequential named access by string")
check(seq2[1] ~= nil and seq2[2] ~= nil,
  "Sequential named pairs still indexable by order")
local acc2 = seq2({})
check(acc2[1] == "a" and acc2[2] == "b",
  "Sequential named forward runs in order")
check(seq2:iter() ~= nil, "Sequential iter exists")
-- append works on named-pair containers too (key name str(len), same as Python container.py:848)
seq2:append(l3)
check(seq2:len() == 3 and seq2[3] == l3, "Sequential append on named pairs")
-- insert / extend are only tested on plain construction: named-pair container keys are not consecutive numbers
-- (container.py:679-695 shifts with str(i); Python is likewise
-- invalid/raises for insert on named-pair containers) -- mirroring upstream, no insert on named pairs.
local seq3 = nn.Sequential{ SeqProbe("x"), SeqProbe("y") }
seq3:insert(1, SeqProbe("z"))
check(seq3:len() == 3 and seq3[2] ~= nil, "Sequential insert shifts")
seq3:extend({ SeqProbe("w") })
check(seq3:len() == 4, "Sequential extend")
-- bad construction raises (non-Layer / named pair missing name)
local okk = pcall(function() nn.Sequential{ l1, "not-a-layer" } end)
check(not okk, "Sequential non-Layer element must raise")
local okk = pcall(function() nn.Sequential{ { l1, l1 } } end)
check(not okk, "Sequential pair without string name must raise")
-- state_dict key prefix (named pair "fc1", plain construction "0")
local seqsd = nn.Sequential{ { "fc1", nn.Linear{2, 3} } }
local sd2 = seqsd:state_dict()
check(sd2["fc1.weight"] ~= nil, "Sequential state_dict uses pair name")
local seqsd2 = nn.Sequential{ nn.Linear{2, 3} }
local sd3 = seqsd2:state_dict()
check(sd3["0.weight"] ~= nil, "Sequential state_dict uses 0-based name")
check(seq:is_a(nn.Layer) and seq2:is_a(nn.Layer), "Sequential is_a(nn.Layer)")

-- ---------------------------------------------------------------------
-- 4. LayerDict: construction / update / keys / values / iter / len
-- ---------------------------------------------------------------------
local ld = nn.LayerDict{ { "conv1", l1 }, { "conv2", l2 }, { "conv3", l3 } }
check(ld:len() == 3, "LayerDict len == 3")
check(ld["conv1"] == l1 and ld["conv3"] == l3, "LayerDict string access")
local keys = ld:keys()
check(#keys == 3 and keys[1] == "conv1" and keys[3] == "conv3",
  "LayerDict keys in insertion order")
local vals = ld:values()
check(#vals == 3 and vals[2] == l2, "LayerDict values in order")
local dseen = {}
for k, l in ld:iter() do
  dseen[#dseen + 1] = { k, l }
end
check(#dseen == 3 and dseen[2][1] == "conv2" and dseen[3][2] == l3,
  "LayerDict iter yields (key, layer) in order")
-- update: new key len+1, overwrite key len unchanged (container.py:39-330)
ld:update("conv4", lx)
check(ld:len() == 4 and ld["conv4"] == lx, "LayerDict update adds key")
ld:update("conv2", lx)
check(ld:len() == 4 and ld["conv2"] == lx, "LayerDict update overwrites key")
local okk = pcall(function() nn.LayerDict{ { 1, l1 } } end)
check(not okk, "LayerDict non-string key must raise")
check(ld:is_a(nn.Layer), "LayerDict is_a(nn.Layer)")
-- state_dict (D-R15: the key name is the sublayer's name)
local ldsd = nn.LayerDict{ { "fc", nn.Linear{2, 3} } }
local sd4 = ldsd:state_dict()
check(sd4["fc.weight"] ~= nil, "LayerDict state_dict uses key name")

-- ---------------------------------------------------------------------
-- 5. real tensor path: Sequential(Linear) numeric shape (mirroring
--    the shape assertions of test_imperative_container_layerlist.py)
-- ---------------------------------------------------------------------
local net = nn.Sequential{ nn.Linear{4, 4}, nn.Linear{4, 2} }
local x = ctensor({ 5, 4 }, 1.0)
local y = net(x)
local sh = shape_of(y)
check(sh[1] == 5 and sh[2] == 2,
  "Sequential(Linear,Linear) forward shape [5,4]->[5,2]")

print(("NN_CONTAINERS_SMOKE PASS (%d assertions)"):format(ntests))