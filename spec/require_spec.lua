-- busted port of tools/smoke/require_smoke.lua.
-- The exact route a user takes: require the built C module, then the pure-Lua
-- entry point. Proves the build produces a loadable paddle_core.dll whose
-- luaopen works and whose C ABI surface (init / tensor / slice_spec) answers.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"

describe("require paddle_core + paddle", function()
  it("loads paddle_core and answers the C ABI surface", function()
    assert(type(core) == "table", "module is a table")
    assert(core.version() == "0.1.0", "version() == 0.1.0")
    assert(core.init() == true, "init() idempotent")

    local t = core.tensor{2, 3}
    assert(t.ndim == 2 and t:numel() == 6, "tensor{2,3} ndim/numel")
    local s = t:shape()
    assert(s[1] == 2 and s[2] == 3, "shape {2,3}")
    assert(t:is_contiguous() == true, "is_contiguous")
    assert(tostring(t.dtype) == "float32", "dtype FLOAT32")

    assert(core.slice_spec("1:3") == "0:2", "slice_spec 1:3")
    assert(core.slice_spec("2,1:-1") == "1,0:-1", "slice_spec multi-dim")
  end)

  it("require 'paddle' initialises the runtime itself (no paddle.init)", function()
    local ok, P = pcall(require, "paddle")
    assert(ok, "require paddle failed: " .. tostring(P))
    -- Python has no paddle.init(); require "paddle" initialises the runtime on
    -- its own, so there is no public init() to call (2026-12-02 alignment).
    assert(P.init == nil, "paddle.init must not exist (align with Python)")
    assert(P._core ~= nil and P._core.version() == P._version,
      "runtime already initialised at require time")
    assert(P._version == "0.1.0", "paddle._version")
  end)
end)
