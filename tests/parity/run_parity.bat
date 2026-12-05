@echo off
rem Operator parity gate (plan/modules/03-codegen.md sec.5 acceptance):
rem generated _ops wrappers (Lua) vs installed Paddle (Python baseline, R42).
rem Local-only: needs the libpaddle runtime on PATH and Python paddle.
set P=E:\code\Paddle\build-nopy\paddle\common;E:\code\Paddle\build-nopy\paddle\phi;E:\code\Paddle\build-nopy\paddle\fluid\inference;E:\code\Paddle\build-nopy\third_party\install\onednn\bin;E:\code\Paddle\build-nopy\third_party\install\mklml\lib;E:\code\Paddle\build-nopy\third_party\install\zlib\bin;E:\code\Insight7\build\bindings\lua;E:\code\Insight7\build\backends\cpu;E:\code\vcpkg\installed\x64-windows\tools\luajit;E:\code\vcpkg\installed\x64-windows\bin;E:\code\paddle-lua\build-test\dl-deps\luajit-lib;E:\code\paddle-lua\build-test
set PATH=%P%;%PATH%
set LUA_PATH=E:\code\paddle-lua\lua\?.lua;E:\code\paddle-lua\lua\?\init.lua;%LUA_PATH%;E:\code\Insight7\bindings\lua\?.lua;E:\code\Insight7\bindings\lua\?\init.lua;
set LUA_CPATH=E:\code\paddle-lua\build-test\dl-deps\luajit-lib\?.dll;E:\code\paddle-lua\build-test\?.dll;%LUA_CPATH%
cd /d %~dp0\..\..
if not exist tests\parity\_out mkdir tests\parity\_out
E:\code\vcpkg\installed\x64-windows\tools\luajit\luajit.exe tests\parity\run_lua.lua tests\parity\_out\lua.txt
if errorlevel 1 goto :fail
python tests\parity\gen_ref.py tests\parity\_out\py.txt
if errorlevel 1 goto :fail
lua tests\parity\compare.lua tests\parity\_out\lua.txt tests\parity\_out\py.txt
echo PARITY_RC=%errorlevel%
goto :eof
:fail
echo PARITY_RC=1
