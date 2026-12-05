-- tests/parity/compare.lua -- diff the two parity dumps (2.3 acceptance).
--
-- Both dumps carry "<case>|<dims>|<values>" with %.17g values, so a float
-- pair is bit-identical iff the text is identical. Two documented
-- exceptions, see the tables below: index outputs (1-based on the Lua
-- side, emit_capi returns_index) shift numerically; transcendental cases
-- (our source build vs the released wheel round the last f32 bit
-- differently) compare within ~1 ulp.
--
-- Usage: lua tests/parity/compare.lua <lua.txt> <py.txt>
-- Exit 0 = all cases bit-identical (or shifted for index outputs).

local function load(path)
  local fh = assert(io.open(path, "rb"), "cannot read " .. path)
  local cases = {}
  for line in fh:lines() do
    local name, dims, vals = string.match(line, "^([^|]*)|([^|]*)|(.*)$")
    assert(name ~= nil, "bad line: " .. tostring(line))
    assert(cases[name] == nil, "duplicate case " .. name)
    local values = {}
    for v in string.gmatch(vals, "[^,]+") do
      values[#values + 1] = v
    end
    cases[name] = { dims = dims, values = values }
  end
  fh:close()
  return cases
end

-- 1-based Lua index outputs vs Python's 0-based (returns_index ops)
local SHIFT = {
  argmax_axis = 1,
}

-- Transcendental outputs differ in the LAST float32 bit between binary
-- builds: our source-built libpaddle (MSVC CRT) vs the released wheel's
-- libm round exp/log/sin differently (softmax rides exp). Those cases
-- compare within ~1 f32 ulp (1.2e-7 relative); everything else must be
-- BIT-identical -- the harness would scream on any real semantic drift.
local REL_TOL = {
  log = 1.2e-7,
  sin = 1.2e-7,
  softmax_axis = 1.2e-7,
}

local function close_enough(name, a, b)
  local tol = REL_TOL[name]
  if tol == nil then return a == b end
  local mag = math.max(math.abs(a), math.abs(b))
  return math.abs(a - b) <= tol * mag
end

local function main(lua_path, py_path)
  local lua = load(lua_path)
  local py = load(py_path)
  local fails, checked = 0, 0
  for name in pairs(lua) do
    assert(py[name] ~= nil, "case " .. name .. " missing from py dump")
  end
  for name, p in pairs(py) do
    local l = assert(lua[name], "case " .. name .. " missing from lua dump")
    checked = checked + 1
    local shift = SHIFT[name] or 0
    if l.dims ~= p.dims then
      print(("FAIL %s dims: lua %s vs py %s"):format(
        name, l.dims, p.dims))
      fails = fails + 1
    elseif #l.values ~= #p.values then
      print(("FAIL %s value count: %d vs %d"):format(
        name, #l.values, #p.values))
      fails = fails + 1
    else
      for i = 1, #l.values do
        local ok
        if shift ~= 0 then
          ok = tonumber(l.values[i]) == tonumber(p.values[i]) + shift
        else
          ok = close_enough(name, tonumber(l.values[i]),
                           tonumber(p.values[i]))
        end
        if not ok then
          print(("FAIL %s value #%d: lua %s vs py %s%s"):format(
            name, i, l.values[i], p.values[i],
            shift ~= 0 and " (1-based shift)" or ""))
          fails = fails + 1
        end
      end
    end
  end
  if fails > 0 then
    print(("compare: %d/%d cases FAILED"):format(fails, checked))
    os.exit(1)
  end
  print(("compare: %d cases bit-identical"):format(checked))
end

main(arg[1], arg[2])
