-- busted port of tools/smoke/nn_containers_smoke.lua.
-- paddle.nn containers (M1 2.9.5): Sequential / LayerList / LayerDict,
-- mirroring the Python container tests (test_layerlist.py empty-list
-- insert boundaries, test_imperative_container_layerlist.py append/
-- insert/extend/negative index/len/forward order by shape, container.py
-- LayerDict) plus the 5.1 `#ml == 0` behaviour (ipairs runs empty) and
-- the argrule gates.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
local nn = paddle.nn
local class = require "pl.class"

local F32 = core.PD_DTYPE_FLOAT32
local CPU = core.pd_place_new(core.PD_PLACE_CPU, 0)

local function item(t, i)
  return t:item(i or 1)
end

local function ctensor(shape, v)
  return core.pd_op_full(shape, v, F32, CPU)
end

-- forward appends its tag to the input table and returns it -- verifies
-- "run in order + pass arguments" independent of tensor values. Must use
-- the positional call SeqProbe("a"): pl.class's table call would pass the
-- whole { "a" } table as the single argument to _init(tag).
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

describe("paddle.nn containers", function()
  it("LayerList: construction / len / iter / index", function()
    local l1, l2, l3 = nn.Linear{2, 4}, nn.Linear{4, 8}, nn.Linear{8, 2}
    local ml = nn.LayerList{ l1, l2, l3 }
    assert(ml:len() == 3, "LayerList len == 3")
    assert(ml[1] == l1 and ml[2] == l2 and ml[3] == l3,
           "LayerList index 1-based")
    assert(ml[-1] == l3, "LayerList negative index -1 -> last")
    assert(ml[-3] == l1, "LayerList negative index -3 -> first")
    assert(ml[4] == nil, "LayerList out-of-range index -> nil")
    assert(ml:is_a(nn.Layer), "LayerList is_a(nn.Layer) (D27)")
    assert(#ml == 0, "5.1: #ml == 0 (ipairs runs empty)")
    local seen = {}
    for i, l in ml:iter() do
      seen[#seen + 1] = { i, l }
    end
    assert(#seen == 3 and seen[1][1] == 1 and seen[3][2] == l3,
           "LayerList iter is 1-based in order")
  end)

  it("LayerList: append / insert / extend / state_dict keys", function()
    local l1, l2 = nn.Linear{2, 4}, nn.Linear{4, 8}
    local ml2 = nn.LayerList{}
    ml2:append(l1)
    ml2:append(l2)
    assert(ml2:len() == 2 and ml2[2] == l2, "LayerList append")
    local lx = nn.Linear{2, 2}
    ml2:insert(1, lx)
    assert(ml2:len() == 3 and ml2[1] == l1 and ml2[2] == lx and ml2[3] == l2,
           "LayerList insert(1) shifts right")
    local ly = nn.Linear{2, 2}
    ml2:insert(-1, ly)
    -- Python [l1,lx,l2].insert(-1, ly) -> 0-based index 2 -> [l1,lx,ly,l2];
    -- Lua 1-based: ml2[3]==ly, ml2[4]==l2 (container.py:689-695)
    assert(ml2:len() == 4 and ml2[3] == ly and ml2[4] == l2,
           "LayerList insert(-1) == before last (container.py:689-695)")
    -- empty-list insert(0) succeeds, insert(1) raises (test_layerlist.py)
    local mt0 = nn.LayerList{}
    mt0:insert(0, l1)
    assert(mt0:len() == 1 and mt0[1] == l1, "LayerList empty insert(0) ok")
    assert(not pcall(function() nn.LayerList{}:insert(1, l1) end),
           "LayerList empty insert(1) must raise (test_layerlist.py)")
    local ml3 = nn.LayerList{}
    ml3:extend({ l1, l2 })
    assert(ml3:len() == 2 and ml3[1] == l1 and ml3[2] == l2,
           "LayerList extend")
    -- state_dict key names 0-based (character-identical to Python)
    local sd = nn.LayerList{ nn.Linear{2, 3} }:state_dict()
    assert(sd["0.weight"] ~= nil and sd["0.bias"] ~= nil,
           'LayerList state_dict keys are 0-based ("0.weight")')
    assert(sd["1.weight"] == nil, "LayerList state_dict has no phantom key")
  end)

  it("Sequential: forward runs in order; named-pair construction", function()
    local l3 = nn.Linear{8, 2}
    local seq = nn.Sequential{ SeqProbe("a"), SeqProbe("b"), SeqProbe("c") }
    local acc = seq({})
    assert(acc[1] == "a" and acc[2] == "b" and acc[3] == "c",
           "Sequential forward runs layers in order")
    assert(seq:len() == 3, "Sequential len")
    assert(seq[1] ~= nil and seq[3] ~= nil, "Sequential int index works")
    -- named-pair construction (the (name, layer) pair list, container.py:808-816)
    local seq2 = nn.Sequential{ { "fc1", SeqProbe("a") },
                                { "fc2", SeqProbe("b") } }
    assert(seq2:len() == 2, "Sequential named pairs len")
    assert(seq2["fc1"] ~= nil and seq2["fc2"] ~= nil,
           "Sequential named access by string")
    assert(seq2[1] ~= nil and seq2[2] ~= nil,
           "Sequential named pairs still indexable by order")
    local acc2 = seq2({})
    assert(acc2[1] == "a" and acc2[2] == "b",
           "Sequential named forward runs in order")
    assert(seq2:iter() ~= nil, "Sequential iter exists")
    -- append works on named-pair containers too (key str(len), container.py:848)
    seq2:append(l3)
    assert(seq2:len() == 3 and seq2[3] == l3,
           "Sequential append on named pairs")
  end)

  it("Sequential: insert/extend/gates/state_dict prefixes", function()
    local l1 = nn.Linear{2, 3}
    local seq3 = nn.Sequential{ SeqProbe("x"), SeqProbe("y") }
    seq3:insert(1, SeqProbe("z"))
    assert(seq3:len() == 3 and seq3[2] ~= nil, "Sequential insert shifts")
    seq3:extend({ SeqProbe("w") })
    assert(seq3:len() == 4, "Sequential extend")
    assert(not pcall(function() nn.Sequential{ l1, "not-a-layer" } end),
           "Sequential non-Layer element must raise")
    assert(not pcall(function() nn.Sequential{ { l1, l1 } } end),
           "Sequential pair without string name must raise")
    assert(nn.Sequential{ { "fc1", nn.Linear{2, 3} } }:state_dict()
             ["fc1.weight"] ~= nil,
           "Sequential state_dict uses pair name")
    assert(nn.Sequential{ nn.Linear{2, 3} }:state_dict()["0.weight"] ~= nil,
           "Sequential state_dict uses 0-based name")
    local seq = nn.Sequential{ SeqProbe("a") }
    assert(seq:is_a(nn.Layer), "Sequential is_a(nn.Layer)")
  end)

  it("LayerDict: construction / update / keys / values / iter / len", function()
    local l1, l2, l3 = nn.Linear{2, 4}, nn.Linear{4, 8}, nn.Linear{8, 2}
    local lx = nn.Linear{2, 2}
    local ld = nn.LayerDict{ { "conv1", l1 }, { "conv2", l2 },
                             { "conv3", l3 } }
    assert(ld:len() == 3, "LayerDict len == 3")
    assert(ld["conv1"] == l1 and ld["conv3"] == l3, "LayerDict string access")
    local keys = ld:keys()
    assert(#keys == 3 and keys[1] == "conv1" and keys[3] == "conv3",
           "LayerDict keys in insertion order")
    local vals = ld:values()
    assert(#vals == 3 and vals[2] == l2, "LayerDict values in order")
    local dseen = {}
    for k, l in ld:iter() do
      dseen[#dseen + 1] = { k, l }
    end
    assert(#dseen == 3 and dseen[2][1] == "conv2" and dseen[3][2] == l3,
           "LayerDict iter yields (key, layer) in order")
    -- update: new key len+1, overwrite key len unchanged (container.py:39-330)
    ld:update("conv4", lx)
    assert(ld:len() == 4 and ld["conv4"] == lx, "LayerDict update adds key")
    ld:update("conv2", lx)
    assert(ld:len() == 4 and ld["conv2"] == lx, "LayerDict update overwrites")
    assert(not pcall(function() nn.LayerDict{ { 1, l1 } } end),
           "LayerDict non-string key must raise")
    assert(ld:is_a(nn.Layer), "LayerDict is_a(nn.Layer)")
    assert(nn.LayerDict{ { "fc", nn.Linear{2, 3} } }:state_dict()
             ["fc.weight"] ~= nil,
           "LayerDict state_dict uses key name")
  end)

  it("real tensor path: Sequential(Linear) forward shape", function()
    local net = nn.Sequential{ nn.Linear{4, 4}, nn.Linear{4, 2} }
    local y = net(ctensor({ 5, 4 }, 1.0))
    local sh = y:shape()
    assert(sh[1] == 5 and sh[2] == 2,
           "Sequential(Linear,Linear) forward shape [5,4]->[5,2]")
  end)
end)
