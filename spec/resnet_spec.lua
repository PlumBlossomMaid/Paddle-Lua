-- busted port of tools/smoke/resnet_smoke.lua.
-- paddle.vision.models.ResNet / resnet18 (M2 3.4), mirroring the Python
-- ResNet structure test + M2 acceptance prerequisites: the CIFAR cfg
-- {2,2,2,2} stages with 64/128/256/512 planes (resnet.py:260-266/288-293),
-- a [1,3,32,32] forward -> [1,10] logits, state_dict keys as Python
-- prefix.name dot paths, a backward + SGD step, and the depth guard.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;" .. package.cpath

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"
local nn = paddle.nn

local F32 = core.PD_DTYPE_FLOAT32
local cpu = core.pd_place_new(core.PD_PLACE_CPU, 0)

describe("paddle.vision.models.resnet18", function()
  it("constructs and forwards [1,3,32,32] -> [1,10]", function()
    local model = paddle.vision.models.resnet18{ num_classes = 10 }
    assert(model ~= nil, "resnet18() constructs")
    local x = core.pd_op_full({ 1, 3, 32, 32 }, 0.5, F32, cpu)
    local out = model(x)
    assert(out:ndim() == 2, ("forward ndim == 2 (got %d)"):format(out:ndim()))
    assert(out:shape()[1] == 1 and out:shape()[2] == 10,
           ("forward shape == {1,10} (got {%d,%d})")
             :format(out:shape()[1], out:shape()[2]))
  end)

  it("state_dict keys match Python dot-path naming", function()
    local model = paddle.vision.models.resnet18{ num_classes = 10 }
    local keys = {}
    for k in pairs(model:state_dict()) do keys[#keys + 1] = k end
    table.sort(keys)
    local joined = table.concat(keys, ",")
    assert(joined:find("conv1.weight", 1, true) ~= nil, "has conv1.weight")
    assert(joined:find("bn1.weight", 1, true) ~= nil, "has bn1.weight")
    assert(joined:find("layer1.0.conv1.weight", 1, true) ~= nil,
           "has layer1.0.conv1.weight (Python dot path)")
    assert(joined:find("layer4.1.bn2.bias", 1, true) ~= nil,
           "has layer4.1.bn2.bias")
    assert(joined:find("fc.weight", 1, true) ~= nil, "has fc.weight")
    for _, k in ipairs(keys) do
      local legal = k:match("^conv") or k:match("^bn") or k:match("^layer")
        or k:match("^fc") or k:match("^relu") or k:match("^maxpool")
      assert(legal ~= nil, "key prefix legal: " .. tostring(k))
    end
    -- each BasicBlock has 5 tensors (2 conv weights + 2 bn weights +
    -- 1 bn bias); 16 blocks + stem + bn1 + fc
    local nparams = 0
    for _ in model:named_parameters() do nparams = nparams + 1 end
    assert(nparams >= 2 * 16 + 6,
           ("named_parameters count sane (got %d)"):format(nparams))
  end)

  it("backward + SGD step runs (the M2 training path)", function()
    local model = paddle.vision.models.resnet18{ num_classes = 10 }
    local x = core.pd_op_full({ 1, 3, 32, 32 }, 0.5, F32, cpu)
    local out = model(x)
    local loss_fn = nn.MSELoss{}
    local target = core.pd_op_full({ 1, 10 }, 0.0, F32, cpu)
    local opt = paddle.optimizer.SGD{ parameters = model:parameters(),
                                      learning_rate = 0.01 }
    local old_has_grad = core.has_grad()
    core.set_has_grad(true)
    local loss_out = loss_fn(out, target)
    -- MSELoss returns a 0-d scalar; pass it straight to backward.
    -- NOTE: core.backward's binding is POSITIONAL (sol table, gts,
    -- retain) -- a named-table call crashes (0xC0000005, diag_bk
    -- 2026-10-30). paddle.autograd.backward wraps positionally
    -- (autograd.lua:43-44), the accepted form (autograd_spec too).
    paddle.autograd.backward{ tensors = { loss_out } }
    opt:step()
    opt:clear_grad()
    core.set_has_grad(old_has_grad)
  end)

  it("an unsupported depth raises a clear error", function()
    local ok_d, err_d = pcall(function()
      paddle.vision.models.ResNet{ Block = paddle.vision.models.BasicBlock,
                                   depth = 47 }
    end)
    assert(not ok_d, "unsupported depth raises")
    assert(tostring(err_d):find("depth", 1, true) ~= nil,
           "error mentions depth")
  end)
end)
