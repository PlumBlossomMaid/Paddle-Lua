-- lua/paddle/nn/containers.lua -- paddle.nn containers (Sequential / LayerList /
-- LayerDict). WORKPLAN 2.9.5.
--
-- Upstream blueprint: python/paddle/nn/layer/container.py
--   Sequential:750-872 / LayerList:566-750 / LayerDict:39-330
--
-- design constraints (09-nn.md sec.3.2/D27/D-R15):
--   - all three containers inherit Layer (pl.class) -- is_a(nn.Layer) is true,
--     parameters()/state_dict()/train() recursive traversal needs no special case.
--   - the instance raw table stays empty: sublayers go through add_sublayer via __newindex auto-registration
--     (FIELDS.sublayers + order book); never rawset integer keys.
--   - on Lua 5.1 #ml / ipairs(ml) silently fail -> provide ml:len() / ml:iter(),
--     docs and generated code use only these two.
--   - the user subscript ml[i] is 1-based (the only C4 exception); negative from the end
--     (Python _get_abs_idx container.py:606); state_dict key names are
--     0-based strings "0","1",... (D-R15, char-for-char with Python).
--     the conversion happens at the container method layer: take the k-th sublayer by
--     order-book order (named containers' key names are not "0","1", but the order book gives insertion order, subscript semantics unchanged).
--
-- constructor argrule form (varargs):
--   the pl.class construction chain turns Sequential{ l1, l2 } into _init(obj, {l1,l2});
--   argrule's parse_whole_first merges "self + the whole call table" into one table
--   passed as the single argument to the callback -- the callback receives whole, whole[1] = the self instance,
--   whole[2..] = the layer list. So the rule table has one self slot (type relaxed to
--   table, the real instance is whole[1]), the callback unpacks then self:super().

local class = require "pl.class"
local argrule = require "argrule"
local rule = require "argrule.rule"
local layer_module = require "paddle.nn.layer"
local Layer = layer_module.Layer
-- FIELDS is a private key (layer.lua:36 local FIELDS = {}), exported via the module return table
-- (layer.lua:602 return { Layer, FIELDS, ... }) -- not on the Layer class table.
local FIELDS = layer_module.FIELDS

local is_layer = function(v)
  if type(v) ~= "table" then return false end
  local mt = getmetatable(v)
  if mt == nil or type(mt.is_a) ~= "function" then return false end
  return v:is_a(Layer)
end

local LayerContract = argrule.alias { is_layer }

-- ---------------------------------------------------------------------
-- LayerList(container.py:566)
-- ---------------------------------------------------------------------

local LayerList = class(Layer)
LayerList._name = "LayerList"

-- varargs construction. argrule has two forms (probe measured 2026-10-26):
--   with sublayers -> parse_whole_first: whole = {self, l1, l2, ...} (plain table, no FIELDS)
--   empty construction -> parse_position_table: passes the self instance directly (has FIELDS)
-- distinguish via rawget(whole, FIELDS); empty construction has #whole = 0 and the loop does not run.
LayerList._init = rule {
  { name = "self", type = argrule.table,
    doc = "whole call table ([1]=self) or self instance (empty ctor)" },
}(function(whole)
  local f = rawget(whole, FIELDS)
  local self = f and whole or whole[1]
  self:super()
  self._len = 0
  for i = (f and 1 or 2), #whole do
    self:append(whole[i])
  end
end)

-- take the k-th sublayer by order-book order (1-based; negative from the end, Python _get_abs_idx).
-- returns nil for out of range (Lua array convention; Python raises IndexError, difference noted in
-- nn.md sec.4 -- v1 returns nil; Lua's ecosystem array out-of-range read is nil).
local function layer_at(self, k)
  local f = rawget(self, FIELDS)
  if f == nil then return nil end
  local n = self._len
  if k >= 1 and k <= n then
    -- positive: the k-th (by order-book order)
  elseif k < 0 and -k <= n then
    k = n + k + 1
  else
    return nil
  end
  local idx = 0
  for _, name in ipairs(f.order) do
    local v = f.sublayers[name]
    if v ~= nil then
      idx = idx + 1
      if idx == k then return v end
    end
  end
  return nil
end

function LayerList:len()
  return self._len
end

-- (i, layer) iterator, i starts at 1 (matches the subscript)
function LayerList:iter()
  local i = 0
  local n = self._len
  return function()
    i = i + 1
    if i > n then return nil end
    return i, layer_at(self, i)
  end
end

-- numeric-subscript access (1-based, converted at the container method layer). __index special-cases a numeric key ->
-- layer_at; string/other keys go through Layer.__index (methods, params, buffers).
local base_index = Layer.__index
function LayerList:__index(k)
  if type(k) == "number" and k == math.floor(k) then
    local v = layer_at(self, k)
    if v ~= nil then return v end
  end
  return base_index(self, k)
end

-- the method rule table's first rule is NOT named "self": argrule's parse_self_call only does the pl.class construction-chain
-- expansion (table_with_self) for "first rule named self + second arg is a bare table"
-- -- the method call self:extend({l1,l2})'s second arg is exactly a
-- bare table list -- if named self it would be misread as a construction call (probe measured 2026-10-26:
-- "too many positional table arguments"). The rule name does not matter; the type check
-- still rejects a first argument that is not a Layer.
LayerList.append = rule {
  { name = "container", type = Layer, doc = "the LayerList itself" },
  { name = "sublayer", type = LayerContract },
}(function(self, sublayer)
  -- key name is a 0-based string (container.py:666 str(len) -> Lua tostring(n))
  local name = tostring(self._len)
  self:add_sublayer(name, sublayer)
  self._len = self._len + 1
  return self
end)

LayerList.insert = rule {
  { name = "container", type = Layer, doc = "the LayerList itself" },
  { name = "index", type = argrule.number },
  { name = "sublayer", type = LayerContract },
}(function(self, index, sublayer)
  local n = self._len
  -- container.py:689-695: allow -n <= index <= n, negative +n
  if not (-n <= index and index <= n) then
    error(("index should be an integer in range [%d, %d]")
      :format(-n, n), 2)
  end
  local idx = index
  if idx < 0 then idx = idx + n end
  local f = rawget(self, FIELDS)
  -- value move (container.py:693): the value of key tostring(i-1) -> tostring(i),
  -- decreasing from n to idx+1. Key names unchanged, the order book only appends the new key tostring(n).
  for i = n, idx + 1, -1 do
    f.sublayers[tostring(i)] = f.sublayers[tostring(i - 1)]
  end
  -- the new key tostring(n) introduced by the move goes to the end of the order book
  -- (a move only happens when idx < n; idx == n is an append, handled by add_sublayer's push_order)
  if idx < n then
    f.order[#f.order + 1] = tostring(n)
  end
  self:add_sublayer(tostring(idx), sublayer)
  self._len = n + 1
  return self
end)

LayerList.extend = rule {
  { name = "container", type = Layer, doc = "the LayerList itself" },
  { name = "sublayers", type = argrule.List { LayerContract } },
}(function(self, sublayers)
  for _, l in ipairs(sublayers) do self:append(l) end
  return self
end)

-- ---------------------------------------------------------------------
-- Sequential(container.py:750)
-- ---------------------------------------------------------------------

local Sequential = class(Layer)
Sequential._name = "Sequential"

-- varargs construction (form same as LayerList: empty construction takes the self instance, with sublayers takes a whole table).
Sequential._init = rule {
  { name = "self", type = argrule.table,
    doc = "whole call table ([1]=self) or self instance (empty ctor)" },
}(function(whole)
  local f = rawget(whole, FIELDS)
  local self = f and whole or whole[1]
  self:super()
  self._len = 0
  -- mirrors container.py:799-816: a single OrderedDict / a list of (name,layer) pairs /
  -- a pure Layer list. Lua side: elements of whole[2..]; if a Layer -> a pure layer;
  -- if a {name, layer} two-element table -> a named pair. Empty construction has whole as the self
  -- instance (raw table empty, cannot read whole[2]), first stays nil to take the pure-layer branch and
  -- the loop #whole=0 does not run.
  local first = (f == nil) and whole[2] or nil
  local named_pairs = type(first) == "table" and getmetatable(first) == nil
    and first[1] ~= nil and type(first[1]) == "string"
    and is_layer(first[2])
  if named_pairs then
    for i = 2, #whole do
      local pair = whole[i]
      if type(pair) ~= "table" or type(pair[1]) ~= "string"
        or not is_layer(pair[2]) then
        error("paddle.nn.Sequential: expected (name, layer) pairs, got "
          .. tostring(pair), 2)
      end
      self:add_sublayer(pair[1], pair[2])
      self._len = self._len + 1
    end
  else
    for i = 2, #whole do
      if not is_layer(whole[i]) then
        error("paddle.nn.Sequential: expected Layers or (name, layer) "
          .. "pairs, got " .. tostring(whole[i]), 2)
      end
      self:add_sublayer(tostring(self._len), whole[i])
      self._len = self._len + 1
    end
  end
end)

function Sequential:__index(k)
  if type(k) == "number" and k == math.floor(k) then
    local v = layer_at(self, k)
    if v ~= nil then return v end
  elseif type(k) == "string" then
    local f = rawget(self, FIELDS)
    local v = f and f.sublayers[k]
    if v ~= nil then return v end
  end
  return base_index(self, k)
end

function Sequential:len()
  return self._len
end

function Sequential:iter()
  local i = 0
  local n = self._len
  return function()
    i = i + 1
    if i > n then return nil end
    return i, layer_at(self, i)
  end
end

function Sequential:forward(input)
  for _, layer in self:iter() do
    input = layer(input)
  end
  return input
end

Sequential.append = LayerList.append
Sequential.insert = LayerList.insert
Sequential.extend = LayerList.extend
-- Sequential.append/insert key names are the same as LayerList (tostring(len))

-- ---------------------------------------------------------------------
-- LayerDict(container.py:39)
-- ---------------------------------------------------------------------

local LayerDict = class(Layer)
LayerDict._name = "LayerDict"

-- varargs construction (form same as LayerList: empty construction takes the self instance, with sublayers takes a whole table).
LayerDict._init = rule {
  { name = "self", type = argrule.table,
    doc = "whole call table ([1]=self) or self instance (empty ctor)" },
}(function(whole)
  local f = rawget(whole, FIELDS)
  local self = f and whole or whole[1]
  self:super()
  self._len = 0
  for i = 2, #whole do
    local pair = whole[i]
    if type(pair) ~= "table" or type(pair[1]) ~= "string"
      or not is_layer(pair[2]) then
      error("paddle.nn.LayerDict: expected (key, layer) pairs, got "
        .. tostring(pair), 2)
    end
    self:update(pair[1], pair[2])
  end
end)

function LayerDict:__index(k)
  if type(k) == "string" then
    local f = rawget(self, FIELDS)
    local v = f and f.sublayers[k]
    if v ~= nil then return v end
  end
  return base_index(self, k)
end

function LayerDict:len()
  return self._len
end

function LayerDict:iter()
  local f = rawget(self, FIELDS)
  local names = {}
  for _, name in ipairs(f.order) do
    if f.sublayers[name] ~= nil then names[#names + 1] = name end
  end
  local i = 0
  return function()
    i = i + 1
    if i > #names then return nil end
    return names[i], f.sublayers[names[i]]
  end
end

LayerDict.update = rule {
  { name = "container", type = Layer, doc = "the LayerDict itself" },
  { name = "key", type = argrule.string },
  { name = "sublayer", type = LayerContract },
}(function(self, key, sublayer)
  local f = rawget(self, FIELDS)
  local existed = f.sublayers[key] ~= nil
  self:add_sublayer(key, sublayer)
  if not existed then self._len = self._len + 1 end
  return self
end)

LayerDict.keys = function(self)
  local f = rawget(self, FIELDS)
  local out = {}
  for _, name in ipairs(f.order) do
    if f.sublayers[name] ~= nil then out[#out + 1] = name end
  end
  return out
end

LayerDict.values = function(self)
  local out = {}
  for _, name in ipairs(self:keys()) do
    out[#out + 1] = self[name]
  end
  return out
end

return {
  Sequential = Sequential,
  LayerList = LayerList,
  LayerDict = LayerDict,
}