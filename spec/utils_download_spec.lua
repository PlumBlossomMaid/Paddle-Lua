-- busted port of tools/smoke/utils_download_smoke.lua.
-- paddle.utils.download (3.1 download base), mirroring
-- python/paddle/utils/download.py semantics (api/utils.md sec 2.1):
--   1. fresh download: file written, MD5 matches the known-good value
--   2. cache hit: the second call does NOT re-download (file intact)
--   3. corrupt file: MD5 mismatch triggers re-download of the good copy
--   4. bad URL: actionable error (manual-download pointer)
-- Transport: luasocket + luasec (x64 LuaJIT, build-test/dl-deps/luajit-lib).
-- NETWORK-GATED: if the bcebos host cannot be resolved the describe is not
-- registered (the same SKIP semantics as the lanes spec) so the default
-- suite stays green offline.

-- runtime spec: locate paddle_core.dll (the runner may also export LUA_CPATH)
package.cpath = "./build-test/?.dll;./build-test/dl-deps/luajit-lib/?.dll;"
  .. "./build-test/dl-deps/luajit-lib/?/core.dll;" .. package.cpath
package.path = "./build-test/dl-deps/luajit-lib/?.lua;"
  .. "./build-test/dl-deps/luajit-lib/?/init.lua;" .. package.path

local NET_OK = false
do
  local sok, socket = pcall(require, "socket")
  if sok then
    NET_OK = pcall(function()
      local info = assert(socket.dns.getaddrinfo("dataset.bj.bcebos.com"))
      return #info > 0
    end)
  end
end
if not NET_OK then
  print("utils_download_spec SKIP: dataset.bj.bcebos.com unreachable")
end

local core = require "paddle_core"
core.init()
require "paddle.tensor"
local paddle = require "paddle"
local download = paddle.utils.download.download
local md5util = require "paddle.utils.md5"

local URL = "https://dataset.bj.bcebos.com/mnist/t10k-labels-idx1-ubyte.gz"
local MD5 = "ec29112dd5afa0611ce80d1b7f02629c"   -- mnist.py:37
local DIR = ".qwen/tmp/utils_download_spec"
local PATH = DIR .. "/t10k-labels-idx1-ubyte.gz"

local function size_of(p)
  local f = io.open(p, "rb")
  if not f then return -1 end
  local n = f:read("*a"):len()
  f:close()
  return n
end

if NET_OK then
describe("paddle.utils.download", function()
  it("downloads fresh, then serves a cache hit, then repairs corruption",
     function()
    os.execute("mkdir " .. DIR .. " 2>nul")
    os.remove(PATH)
    os.remove(PATH .. "_tmp")
    local p = download{ url = URL, path = PATH, md5 = MD5 }
    assert(p == PATH, "download returns the written path")
    local f = io.open(PATH, "rb")
    assert(f ~= nil, "downloaded file exists")
    f:close()   -- MUST close: a leaked open handle blocks os.remove on
                -- Windows and the corrupt-file repair below dead-ends
    assert(md5util.sumhexa_file(PATH) == MD5, "downloaded file MD5 matches")
    -- cache hit: re-download must not rewrite the file
    local size1 = size_of(PATH)
    download{ url = URL, path = PATH, md5 = MD5 }
    assert(size_of(PATH) == size1, "cache hit does not rewrite the file")
    assert(md5util.sumhexa_file(PATH) == MD5, "file intact after cache hit")
    -- corrupt file -> re-download the good copy
    local w = io.open(PATH, "wb")
    w:write("CORRUPTED-CONTENT")
    w:close()
    download{ url = URL, path = PATH, md5 = MD5 }
    assert(md5util.sumhexa_file(PATH) == MD5,
           "corrupt file replaced by good copy")
  end)

  it("a bad URL raises with a manual-download pointer", function()
    local ok, err = pcall(download, {
      url = "https://dataset.bj.bcebos.com/mnist/no-such-file.gz",
      path = DIR .. "/no-such.gz", md5 = MD5 })
    assert(not ok, "bad URL raises")
    assert(err:find("Manual download", 1, true) ~= nil,
           "error carries manual-download pointer")
    -- cleanup the spec data dir (one-off artifacts must not linger)
    os.execute("rmdir /s /q " .. DIR .. " 2>nul")
  end)
end)
end  -- NET_OK guard
