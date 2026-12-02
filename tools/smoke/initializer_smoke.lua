-- tools/smoke/initializer_smoke.lua -- paddle.nn.initializer (P9 leftover fill)
-- Validates lua/paddle/nn/initializer.lua against the Python contracts:
--   initializer.py:154 calculate_gain  (gain table + leaky_relu param)
--   initializer.py:173 _compute_fans   (0/1/2-d + conv kernel)
--   normal.py / uniform.py / xavier.py / kaiming.py / constant.py /
--   assign.py                          (fill semantics + bounds)
--   Layer:create_parameter integration (default_initializer protocol)
-- plus the Linear wiring: weight_attr/bias_attr + upstream defaults
-- (param_attr.py:163 XavierUniform / :175 Constant(0.0)).
--
-- Run: repo root, x64 env (same PATH as the other smokes).
package.path = "./lua/?.lua;./lua/?/init.lua;" .. package.path
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
local paddle = require "paddle"
local init = paddle.nn.initializer

local ntests = 0
local function check(cond, msg)
  ntests = ntests + 1
  if not cond then
    error(("assertion #%d failed: %s"):format(ntests, msg), 2)
  end
end

-- f32 LE decode / flatten (same helpers as the other smokes).
local function f32_at(s, idx)
  local b1, b2, b3, b4 = s:byte(idx, idx + 3)
  local bits = b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
  local sign = bits >= 2147483648 and 1 or 0
  local exp = math.floor(bits / 8388608) % 256
  local mant = bits % 8388608
  if exp == 0 then return 0.0 end
  if exp == 255 then return math.huge end
  local v = (1 + mant / 8388608) * 2 ^ (exp - 127)
  return sign == 1 and -v or v
end

local function vals(t)
  local bytes = t:to_host_bytes()
  local n = math.floor(#bytes / 4)
  local out = {}
  for i = 1, n do out[i] = f32_at(bytes, (i - 1) * 4 + 1) end
  return out
end

local function minmax(v)
  local mn, mx = v[1], v[1]
  for i = 2, #v do
    if v[i] < mn then mn = v[i] end
    if v[i] > mx then mx = v[i] end
  end
  return mn, mx
end

local function all_abs_le(v, bound)
  for i = 1, #v do
    if math.abs(v[i]) > bound then return false, v[i] end
  end
  return true
end

local function mean(v)
  local s = 0
  for i = 1, #v do s = s + v[i] end
  return s / #v
end

local function new_param(...)
  return paddle.zeros(...)
end

-- ---- calculate_gain (initializer.py:154-206) -------------------------
check(math.abs(init.calculate_gain{ nonlinearity = "relu" } - math.sqrt(2))
      < 1e-12, "calculate_gain relu == sqrt(2)")
check(math.abs(init.calculate_gain{ nonlinearity = "tanh" } - 5 / 3)
      < 1e-12, "calculate_gain tanh == 5/3")
check(init.calculate_gain{ nonlinearity = "linear" } == 1,
      "calculate_gain linear == 1")
check(init.calculate_gain{ nonlinearity = "conv2d" } == 1,
      "calculate_gain conv2d == 1")
check(math.abs(init.calculate_gain{ nonlinearity = "selu" } - 0.75) < 1e-12,
      "calculate_gain selu == 3/4")
-- leaky_relu: sqrt(2/(1+param^2)), default param 0.01 (initializer.py:204)
check(math.abs(init.calculate_gain{ nonlinearity = "leaky_relu" }
      - math.sqrt(2 / (1 + 0.01 * 0.01))) < 1e-12,
      "calculate_gain leaky_relu default param 0.01")
check(math.abs(init.calculate_gain{ nonlinearity = "leaky_relu", param = 1.0 }
      - 1.0) < 1e-12, "calculate_gain leaky_relu param=1 -> 1.0")
-- positional call shape works too (argrule)
check(init.calculate_gain("sigmoid") == 1, "calculate_gain positional form")
local ok_unknown = pcall(init.calculate_gain, "softmax2d")
check(not ok_unknown, "calculate_gain unknown nonlinearity errors")

-- ---- Initializer base exported ---------------------------------------
check(init.Initializer ~= nil, "nn.initializer.Initializer exported")
check(type(init.Normal) == "function", "nn.initializer.Normal exported")

-- ---- Normal (normal.py:138; gaussian fill) ---------------------------
do
  local p = new_param{ 1000 }
  local o = init.Normal{ mean = 5.0, std = 0.001 }
  check(getmetatable(o) ~= nil, "Normal returns an object table")
  local ret = o(p)
  check(ret == p, "initializer __call__ returns the param")
  local v = vals(p)
  local mn, mx = minmax(v)
  -- 10-sigma window: essentially deterministic
  check(mn > 5.0 - 0.01 and mx < 5.0 + 0.01,
        ("Normal mean=5 std=0.001 within 10 sigma (got [%g,%g])"):format(mn, mx))
  check(mx - mn > 0, "Normal produced non-constant values")
  check(math.abs(mean(v) - 5.0) < 0.001, "Normal sample mean near 5")
end

-- ---- Uniform (uniform.py:33) -----------------------------------------
do
  local p = new_param{ 500 }
  init.Uniform{ low = -0.5, high = 0.5 }(p)
  local v = vals(p)
  local okb, bad = all_abs_le(v, 0.5)
  check(okb, "Uniform within [-0.5,0.5] (offender " .. tostring(bad) .. ")")
  local mn, mx = minmax(v)
  check(mx - mn > 0, "Uniform produced non-constant values")
  local ok = pcall(init.Uniform, { low = 1.0, high = 0.0 })
  check(not ok, "Uniform low > high errors (uniform.py:206)")
end

-- ---- TruncatedNormal (normal.py:346) ---------------------------------
do
  local p = new_param{ 500 }
  init.TruncatedNormal{ mean = 0.0, std = 0.5, a = -1.0, b = 1.0 }(p)
  local v = vals(p)
  local okb, bad = all_abs_le(v, 1.0)
  check(okb, "TruncatedNormal within [-1,1] (offender " .. tostring(bad) .. ")")
  local mn, mx = minmax(v)
  check(mx - mn > 0, "TruncatedNormal produced non-constant values")
end

-- ---- Xavier (xavier.py:49/50) ----------------------------------------
do
  -- 2-d fan: fan_in=2, fan_out=4 -> limit = sqrt(6/6) = 1
  local p = new_param{ 2, 4 }
  init.XavierUniform{}(p)
  local v = vals(p)
  local okb, bad = all_abs_le(v, 1.0 + 1e-6)
  check(okb, "XavierUniform 2x4 bound sqrt(6/(2+4))=1 (offender "
    .. tostring(bad) .. ")")

  -- conv kernel fans: [64,3,7,7] -> fan_in=147, fan_out=3136
  local k = new_param{ 64, 3, 7, 7 }
  init.XavierUniform{}(k)
  local bound = math.sqrt(6.0 / (3 * 49 + 64 * 49))
  local okk, badk = all_abs_le(vals(k), bound + 1e-6)
  check(okk, "XavierUniform conv kernel bound " .. bound
    .. " (offender " .. tostring(badk) .. ")")

  -- explicit fan override wins over the inferred shape
  local q = new_param{ 2, 4 }
  init.XavierUniform{ fan_in = 0, fan_out = 4 }(q)
  local mn, mx = minmax(vals(q))
  check(mn == 0.0 and mx == 0.0, "XavierUniform fan_in=0 -> limit 0 (zeros)")

  -- normal variant on a big tensor: std = sqrt(2/6) = 0.5774
  local n = new_param{ 256, 256 }
  init.XavierNormal{}(n)
  local vn = vals(n)
  local m = mean(vn)
  local stdev = math.sqrt(2.0 / 6.0)
  local okn, badn = all_abs_le(vn, 6 * stdev)
  check(math.abs(m) < 0.05, "XavierNormal sample mean ~ 0 (got " .. m .. ")")
  check(okn, "XavierNormal within 6 sigma (offender " .. tostring(badn) .. ")")
end

-- ---- Kaiming (kaiming.py:288/343) ------------------------------------
do
  -- {2,4}: mode fan_in -> fan=2, gain=sqrt(2), std=1, limit=sqrt(3)
  local p = new_param{ 2, 4 }
  init.KaimingUniform{}(p)
  local okb, bad = all_abs_le(vals(p), math.sqrt(3) + 1e-6)
  check(okb, "KaimingUniform fan_in limit sqrt(3) (offender "
    .. tostring(bad) .. ")")

  -- mode fan_out -> fan=4, std=sqrt(2)/2, limit=sqrt(3)/2*sqrt(2)
  local q = new_param{ 2, 4 }
  init.KaimingUniform{ mode = "fan_out" }(q)
  local lim = math.sqrt(3) * math.sqrt(2) / math.sqrt(4)
  local okq, badq = all_abs_le(vals(q), lim + 1e-6)
  check(okq, "KaimingUniform fan_out limit " .. lim .. " (offender "
    .. tostring(badq) .. ")")

  -- KaimingNormal std = gain/sqrt(fan_in) = sqrt(2)/sqrt(2) = 1
  local n = new_param{ 2000 }
  init.KaimingNormal{}(n)
  local vn = vals(n)
  check(math.abs(mean(vn)) < 0.15,
        "KaimingNormal sample mean ~ 0 (got " .. mean(vn) .. ")")
  local okn, badn = all_abs_le(vn, 5.5)
  check(okn, "KaimingNormal within 5.5 sigma (offender "
    .. tostring(badn) .. ")")

  -- mode validation (kaiming.py:91-99)
  check(not pcall(init.KaimingNormal, { mode = "fan_sideways" }),
        "KaimingNormal bad mode errors")
  check(not pcall(init.KaimingUniform, { mode = "fan_out", fan_in = 2 }),
        "KaimingUniform fan_out + fan_in errors")
end

-- ---- Constant / Assign ------------------------------------------------
do
  local p = new_param{ 2, 3 }
  init.Constant{ value = 1.5 }(p)
  local v = vals(p)
  local all = true
  for i = 1, #v do all = all and (v[i] == 1.5) end
  check(all, "Constant{1.5} fills exactly 1.5")

  local q = new_param{ 2, 3 }
  init.Assign{ value = 2.25 }(q)
  local vq = vals(q)
  local allq = true
  for i = 1, #vq do allq = allq and (vq[i] == 2.25) end
  check(allq, "Assign{number} fills exactly 2.25")

  local src = paddle.full{ { 2, 3 }, 7.0 }
  local r = new_param{ 2, 3 }
  init.Assign{ value = src }(r)
  local vr = vals(r)
  local allr = true
  for i = 1, #vr do allr = allr and (vr[i] == 7.0) end
  check(allr, "Assign{Tensor} copies 7.0")

  check(not pcall(init.Assign, { value = { 1, 2, 3 } }),
        "Assign{Lua array} errors (Insight bridge pending)")
  local bad = paddle.full{ { 3, 2 }, 1.0 }
  check(not pcall(function() init.Assign{ value = bad }(r) end),
        "Assign shape mismatch errors")
end

-- ---- Layer / Linear integration --------------------------------------
do
  local Linear = paddle.nn.Linear
  local lin = Linear{
    in_features = 2, out_features = 4,
    weight_attr = init.Constant{ value = 0.5 },
    bias_attr = init.Constant{ value = 0.25 },
  }
  local wv = vals(lin.weight)
  local allw = true
  for i = 1, #wv do allw = allw and (wv[i] == 0.5) end
  check(allw, "Linear weight_attr Constant(0.5) applied")
  local bv = vals(lin.bias)
  local allb = true
  for i = 1, #bv do allb = allb and (bv[i] == 0.25) end
  check(allb, "Linear bias_attr Constant(0.25) applied")
  check(core.has_grad() == true, "has_grad restored after initialization")

  -- graph stays intact: d(sum)/dW = 1 for x = ones
  local x = paddle.full{ { 1, 2 }, 1.0 }
  local y = lin(x)
  local s = paddle.sum{ y }
  s:backward()
  local gw = lin.weight:grad()
  check(gw ~= nil, "weight grad exists after init")
  local gv = vals(gw)
  local allg = true
  for i = 1, #gv do allg = allg and (math.abs(gv[i] - 1.0) < 1e-6) end
  check(allg, "grad_w == 1 for x=ones (graph not broken by init)")

  -- upstream defaults: weight XavierUniform, bias Constant(0)
  core.set_has_grad(true)
  local d = Linear{ 2, 5 }
  local dw = vals(d.weight)
  local okd, badd = all_abs_le(dw, math.sqrt(6.0 / (2 + 5)) + 1e-6)
  check(okd, "Linear default weight is XavierUniform (bound "
    .. math.sqrt(6.0 / 7) .. ", offender " .. tostring(badd) .. ")")
  local db = vals(d.bias)
  local allz = true
  for i = 1, #db do allz = allz and (db[i] == 0.0) end
  check(allz, "Linear default bias is Constant(0)")
end

print(("INITIALIZER_SMOKE PASS: %d assertions"):format(ntests))
