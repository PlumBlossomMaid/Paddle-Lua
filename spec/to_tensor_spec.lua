-- busted port of tools/smoke/to_tensor_smoke.lua.
-- paddle.to_tensor brace-rank rule (2026-12-01): the outer braces ARE part of
-- the tensor while the table is a pure data array (brace depth == rank); an
-- option (named key / boolean / dtype string) turns the outer table into the
-- ARGUMENT wrapper with data as its first element.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()

local paddle = require "paddle"

local function shape_str(t)
  local s = t:shape()
  if #s == 0 then return "{}" end
  local o = "{"
  for i = 1, #s do o = o .. tostring(s[i]) .. (i < #s and "," or "") end
  return o .. "}"
end

local function expect_shape(src, t, want)
  assert(shape_str(t) == want,
    src .. ": shape " .. shape_str(t) .. " ~= " .. want)
end

describe("paddle.to_tensor brace-rank", function()
  it("maps brace depth to rank", function()
    expect_shape("to_tensor{1,1}", paddle.to_tensor{1, 1}, "{2}")
    expect_shape("to_tensor{{1,1}}", paddle.to_tensor{{1, 1}}, "{1,2}")
    expect_shape("to_tensor{{1,2},{3,4}}", paddle.to_tensor{{1, 2}, {3, 4}},
      "{2,2}")
    expect_shape("to_tensor{{{1,2},{3,4}}}",
      paddle.to_tensor{{{1, 2}, {3, 4}}}, "{1,2,2}")
    expect_shape("to_tensor{1}", paddle.to_tensor{1}, "{1}")
    expect_shape("to_tensor(1) scalar", paddle.to_tensor(1), "{1}")
  end)

  it("preserves every element value", function()
    local v2 = paddle.to_tensor{{1, 2}, {3, 4}}
    assert(v2:item(1) == 1 and v2:item(2) == 2 and v2:item(3) == 3
      and v2:item(4) == 4,
      ("2x2 item1=%s item2=%s item3=%s item4=%s")
        :format(v2:item(1), v2:item(2), v2:item(3), v2:item(4)))
    local v3 = paddle.to_tensor{{{1, 2}, {3, 4}}}
    assert(v3:item(1) == 1 and v3:item(2) == 2 and v3:item(3) == 3
      and v3:item(4) == 4, "3-D values")
  end)

  it("defaults to the default dtype (float32); ints need an explicit dtype",
  function()
    -- Lua has no int/float literal split (1 == 1.0 and both are the same
    -- number value), so integer-valued tables land on the default dtype too --
    -- unlike Python, where the literal's TYPE picks int64 vs float32.
    assert(tostring(paddle.to_tensor{1, 1}.dtype) == "float32",
      "integer-valued table lands on the default dtype")
    assert(tostring(paddle.to_tensor{1.5}.dtype) == "float32",
      "float lands on the default dtype")
    assert(tostring(paddle.to_tensor{{1, 2}, dtype = paddle.int64}.dtype)
      == "int64", "explicit dtype=int64 still works")
  end)

  it("treats an option as the ARGUMENT wrapper (data = first element)", function()
    expect_shape("to_tensor{{1,1},sg=false}",
      paddle.to_tensor{{1, 1}, stop_gradient = false}, "{2}")
    local sg = paddle.to_tensor{{1, 1}, stop_gradient = false}
    assert(sg.stop_gradient == false,
      "named stop_gradient=false, got " .. tostring(sg.stop_gradient))
    expect_shape("scalar+dtype {2,'float32'}",
      paddle.to_tensor{2, "float32"}, "{1}")
    local tsd = paddle.to_tensor{2, "float32"}
    assert(tostring(tsd.dtype) == "float32", "dtype string lands float32")
    expect_shape("2D-data+dtype args",
      paddle.to_tensor{{{1, 2}, {3, 4}}, "float32"}, "{2,2}")
    local t2d = paddle.to_tensor{{{1, 2}, {3, 4}}, "float32"}
    assert(tostring(t2d.dtype) == "float32", "2D-data+dtype lands float32")
  end)

  it("rejects a positional boolean and points at the named stop_gradient", function()
    -- Python to_tensor(data, False) is a TypeError too; stop_gradient must be
    -- passed by NAME.
    local okb, eb = pcall(function()
      return paddle.to_tensor{{1, 1}, false}
    end)
    assert(not okb, "positional boolean should be rejected")
    assert(tostring(eb):find("stop_gradient", 1, true) ~= nil,
      "error should hint stop_gradient, got " .. tostring(eb))
  end)

  it("passes a Tensor through (no copy; cast only on demand)", function()
    local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)
    local src = core.pd_op_full({2, 2}, 7.0, core.PD_DTYPE_FLOAT32, cpu)
    assert(paddle.to_tensor(src) == src, "Tensor passthrough")
    assert(paddle.to_tensor(src, "float32") == src,
      "same-dtype cast is a no-op")
  end)

  it("rejects a ragged nested table naming the dim", function()
    local okr, er = pcall(function()
      return paddle.to_tensor{{1, 2}, {3}}
    end)
    assert(not okr, "ragged nested table should be rejected")
    assert(tostring(er):find("ragged", 1, true) ~= nil,
      "error should mention ragged, got " .. tostring(er))
  end)

  it("defaults stop_gradient to true", function()
    assert(paddle.to_tensor{1, 1}.stop_gradient == true,
      "default stop_gradient=true")
  end)
end)
