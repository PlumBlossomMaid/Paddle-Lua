-- busted port of tools/smoke/nn_layer_smoke.lua.
-- paddle.nn.Layer base class (M1 2.9.1), the acceptance subset that belongs
-- to the base (09-nn.md sec.5): auto-registration on a THREE-LEVEL class
-- chain (proving _class_init rewires __index/__newindex on every subclass),
-- the insertion-order book, state_dict key format byte-for-byte with Python,
-- train/eval recursion, print() safety, the 200-layer no-overflow case,
-- class.cast being forbidden, and the explicit registration APIs.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local ok, core = pcall(require, "paddle_core")
assert(ok, "require paddle_core failed: " .. tostring(core))
core.init()

require "paddle.tensor"
local paddle = require "paddle"
assert(paddle.nn ~= nil, "paddle.nn lazy module loads")
assert(paddle.nn.Layer ~= nil, "paddle.nn.Layer exported")

local class = require "pl.class"
local Layer = paddle.nn.Layer
local List = require "pl.List"
local FIELDS = paddle.nn._FIELDS

local function fields_of(l)
  return rawget(l, FIELDS)
end

local function assert_close(a, b, msg)
  assert(math.abs(a - b) < 1e-6, msg)
end

-- three-level chain used by most cases
local MyLeaf = class(Layer)
MyLeaf._name = "MyLeaf"
function MyLeaf:_init()
  self:super()
  self.w = self:create_parameter{ shape = {1, 1} }
end
local MyBlock2 = class(Layer)
MyBlock2._name = "MyBlock2"
function MyBlock2:_init()
  self:super()
  self.w = self:create_parameter{ shape = {2, 2} }
  self.b = self:create_parameter{ shape = {2} }
  self.leaf = MyLeaf()
end
local MyNet = class(MyBlock2)
MyNet._name = "MyNet"
function MyNet:_init()
  self:super()
  self.fc = MyBlock2()
end

describe("paddle.nn.Layer base", function()
  it("auto-registers on a three-level class chain", function()
    local net = MyNet()
    -- _class_init rewired every level: __index is the shared dispatcher
    assert(getmetatable(MyNet).__index == getmetatable(MyBlock2).__index,
           "MyNet and MyBlock2 share the same __index dispatcher")
    assert(getmetatable(MyLeaf).__index == getmetatable(Layer).__index,
           "MyLeaf (second level) also rewired")
    -- instance raw table is EMPTY except FIELDS (09-nn.md sec.3.2 invariant)
    local nraw = 0
    for _ in pairs(net) do nraw = nraw + 1 end
    assert(nraw == 1, "raw table has exactly one key (FIELDS), got " .. nraw)
    assert(fields_of(net) ~= nil, "FIELDS present on instance")
    -- auto-registration: sublayer + params visible through named_parameters
    local names = {}
    for name in net:named_parameters() do names[#names + 1] = name end
    assert(names[1] == "w", "first param name == 'w'")
    assert(names[2] == "b", "second param == 'b'")
    assert(names[3] == "leaf.w", "third == 'leaf.w'")
    assert(names[4] == "fc.w", "fourth == 'fc.w'")
    assert(names[5] == "fc.b", "fifth == 'fc.b'")
    assert(names[6] == "fc.leaf.w", "sixth == 'fc.leaf.w'")
    assert(#names == 6, ("6 named params, got %d"):format(#names))
  end)

  it("order book: replace keeps position, nil removes", function()
    local M = class(Layer)
    M._name = "M"
    function M:_init()
      self:super()
      self.a = self:create_parameter{ shape = {1} }
      self.b = self:create_parameter{ shape = {1} }
      self.c = self:create_parameter{ shape = {1} }
    end
    local m = M()
    local f = fields_of(m)
    assert(f.order[1] == "a" and f.order[2] == "b" and f.order[3] == "c",
           "order = a,b,c")
    -- build the replacement BEFORE assigning (nil assigns delete)
    local w2 = m:create_parameter{ shape = {1} }
    m.b = w2
    assert(f.order[1] == "a" and f.order[2] == "b" and f.order[3] == "c",
           "replace keeps order position")
    m.c = nil
    assert(f.order[1] == "a" and f.order[2] == "b" and f.order[3] == nil,
           "nil removes from order")
    assert(f.params.c == nil, "nil removes from params")
  end)

  it("plain fields stay out of the order book and state_dict", function()
    local P = class(Layer)
    P._name = "P"
    function P:_init()
      self:super()
      self.w = self:create_parameter{ shape = {1} }
      self.notes = "hello"
    end
    local p = P()
    assert(p.notes == "hello", "plain field readable")
    assert(fields_of(p).order[1] == "w" and fields_of(p).order[2] == nil,
           "plain field not in order book")
    local sd = p:state_dict()
    assert(sd.w ~= nil and sd.notes == nil, "plain field absent from sd")
  end)

  it("state_dict key format + set_state_dict round trip", function()
    local net = MyNet()
    local sd = net:state_dict()
    assert(sd["w"] ~= nil, "state_dict has 'w'")
    assert(sd["leaf.w"] ~= nil, "state_dict has 'leaf.w'")
    assert(sd["fc.w"] ~= nil, "state_dict has 'fc.w'")
    assert(sd["fc.leaf.w"] ~= nil, "state_dict has 'fc.leaf.w'")
    local nkeys = 0
    for _ in pairs(sd) do nkeys = nkeys + 1 end
    assert(nkeys == 6, ("6 keys, got %d"):format(nkeys))
    local sd2 = {}
    for k, v in pairs(sd) do
      sd2[k] = core.pd_op_full({1}, 2.0, core.PD_DTYPE_FLOAT32,
                               core.pd_place_new(core.PD_PLACE_CPU, 0))
    end
    assert(net:set_state_dict(sd2) == 6, "set_state_dict set 6")
  end)

  it("train/eval recurses and keeps the training flag consistent", function()
    local net = MyNet()
    net:train()
    assert(net.training == true, "root training == true after train()")
    for _, sub in net:named_sublayers() do
      assert(sub.training == true, "sublayer training == true after train()")
    end
    net:eval()
    for _, sub in net:named_sublayers() do
      assert(sub.training == false, "sublayer training == false after eval()")
    end
  end)

  it("print(layer) does not crash (default __tostring pitfall)", function()
    local net = MyNet()
    local okp, serr = pcall(function() return tostring(net) end)
    assert(okp, "print(layer) must not crash: " .. tostring(serr))
    assert(pcall(function() print(net) end), "print(net) no crash")
  end)

  it("200-layer chain state_dict does not overflow (explicit stack)", function()
    local Deep = class(Layer)
    Deep._name = "Deep"
    function Deep:_init(depth)
      self:super()
      self.w = self:create_parameter{ shape = {1} }
      if depth > 1 then
        self.next = Deep(depth - 1)
      end
    end
    local deep = Deep(200)
    local okd, sddeep = pcall(function() return deep:state_dict() end)
    assert(okd, "200-layer state_dict must not overflow: " .. tostring(sddeep))
    assert(type(sddeep) == "table" and sddeep["w"] ~= nil, "deep sd has w")
    assert(sddeep["next.w"] ~= nil, "deep sd has next.w")
  end)

  it("class.cast is forbidden (broken instance without FIELDS)", function()
    -- class.cast is NOT a function on the class TABLE (pl.class __index
    -- turns it into "make a class named cast"); the cast METHOD lives on
    -- each class instance/class. Foundations sec.1.5 2 forbids it because
    -- it swaps the metatable without running _create.
    local fake = {}
    local okc, cerr = pcall(function()
      local broken = MyLeaf:cast(fake)
      broken.w = 1   -- must error: no FIELDS
    end)
    assert(not okc, "assignment on class.cast'd instance must error")
    assert(tostring(cerr):find("FIELDS") ~= nil,
           "error mentions FIELDS: " .. tostring(cerr))
  end)

  it("named_sublayers / sublayers()", function()
    local net = MyNet()
    local sub_names = {}
    for name, sub in net:named_sublayers() do
      sub_names[#sub_names + 1] = name
    end
    assert(sub_names[1] == "leaf" and sub_names[2] == "fc"
           and sub_names[3] == "fc.leaf",
           ("sublayers == leaf,fc,fc.leaf got %s")
             :format(table.concat(sub_names, ",")))
    local subs = net:sublayers()
    assert(type(subs) == "table" and subs:is_a(List),
           "sublayers() returns pl.List")
    assert(subs:len() == 3, ("3 sublayers, got %d"):format(subs:len()))
  end)

  it("parameters() returns a pl.List of the 6 params", function()
    local net = MyNet()
    local params = net:parameters()
    assert(params:is_a(List), "parameters() returns pl.List")
    assert(params:len() == 6, ("6 params, got %d"):format(params:len()))
  end)

  it("forward dispatches through __call", function()
    local Lin = class(Layer)
    Lin._name = "Lin"
    function Lin:_init()
      self:super()
      self.w = self:create_parameter{ shape = {1} }
    end
    function Lin:forward(x)
      return core.pd_op_multiply(x, self.w)
    end
    local lin = Lin()
    local x = core.pd_op_full({1}, 3.0, core.PD_DTYPE_FLOAT32,
                              core.pd_place_new(core.PD_PLACE_CPU, 0))
    local y = lin(x)
    assert(y:numel() == 1, "forward through __call")
    assert_close(y:item(1), 0.0, "w initialized to 0 -> 3*0 == 0")
    assert_close(lin:forward(x):item(1), 0.0, "explicit :forward same")
  end)

  it("apply(fn) visits self + every sublayer", function()
    local net = MyNet()
    local visited = 0
    net:apply(function() visited = visited + 1 end)
    assert(visited == 4, ("apply visits 4 layers, got %d"):format(visited))
  end)

  it("to(place)/cpu() are identity round trips on CPU", function()
    local net = MyNet()
    assert(pcall(function() return net:to(paddle.CPUPlace()) end),
           "to(CPUPlace) works")
    assert(pcall(function() return net:cpu() end), "cpu() works")
  end)

  it("add_sublayer / add_parameter explicit APIs", function()
    local E = class(Layer)
    E._name = "E"
    function E:_init()
      self:super()
      local w = self:create_parameter{ shape = {1} }
      self:add_parameter("w", w)
      self:add_sublayer("sub", MyLeaf())
    end
    local e = E()
    assert(e.w ~= nil, "add_parameter registered")
    assert(e.sub ~= nil, "add_sublayer registered")
    local enames = {}
    for name in e:named_parameters() do enames[#enames + 1] = name end
    assert(enames[1] == "w" and enames[2] == "sub.w",
           ("explicit reg names == w,sub.w got %s")
             :format(table.concat(enames, ",")))
  end)

  -- ③ (2026-12-04): the inherited Layer methods are argrule contracts;
  -- misuse gets a Lua error with a usage block, and a '.' call is nudged.
  it("method contracts: type checks, dot nudge, named forms", function()
    local net = MyNet()
    local ok1, e1 = pcall(function() return net:train("x") end)
    assert(not ok1 and tostring(e1):find("bad argument #2 'mode'", 1, true),
      "train('x'): " .. tostring(e1))
    local ok2, e2 = pcall(function() return net:apply(5) end)
    assert(not ok2 and tostring(e2):find("bad argument #2 'fn'", 1, true),
      "apply(5): " .. tostring(e2))
    local ok3, e3 = pcall(function() return net:named_parameters(5) end)
    assert(not ok3 and tostring(e3):find("bad argument #2 'prefix'", 1, true),
      "named_parameters(5): " .. tostring(e3))
    local ok4, e4 = pcall(function() return net.named_parameters(5) end)
    assert(not ok4 and tostring(e4):find("method calls use ':'", 1, true),
      "dot call nudge: " .. tostring(e4))
    -- set_state_dict: first rule is NOT "self", so a dict argument parses
    -- positionally (the parse_self_call misread documented in layer.lua)
    local sd = net:state_dict()
    net:set_state_dict(sd)
    local ok5, e5 = pcall(function() return net:set_state_dict(5) end)
    assert(not ok5 and tostring(e5):find("bad argument #2 'dict'", 1, true),
      "set_state_dict(5): " .. tostring(e5))
    -- named table forms
    net:train{ mode = false }
    net:train{}
    assert(net.training == true, "train{} defaults to true")
    local names = {}
    for name in net:named_parameters{ prefix = "p" } do
      names[#names + 1] = name
    end
    assert(#names > 0 and names[1]:sub(1, 2) == "p.",
      "named table prefix: " .. tostring(names[1]))
    -- to() accepts a device string now
    assert(pcall(function() return net:to("cpu") end), "to('cpu') string")
  end)
end)
