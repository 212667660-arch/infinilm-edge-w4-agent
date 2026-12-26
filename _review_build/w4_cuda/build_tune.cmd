@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "deps=%TEMP%\codex-contest-w4-win"
set "sdk=%deps%\install"
set "ops=%deps%\InfiniOps-probe"
set "lm=%~dp0..\..\InfiniLM"
set "ccl=%~dp0msvc\include"
set "bin=%~dp0tune"
if /i "%1"=="policy" set "bin=%CD%"
if /i "%1"=="resident" set "bin=%~dp0resident"
if /i "%1"=="trial" set "bin=%CD%"
if not exist "%bin%" mkdir "%bin%"
cd /d "%bin%" || exit /b 2
set "inc=/I"%lm%\csrc" /I"%lm%\third_party\spdlog\include" /I"%lm%\third_party\json\single_include" /I"%sdk%\include" /I"%ops%\include" /I"%ops%\generated\include" /I"%ops%\src" /I"%CUDA_PATH%\include" /I"%CUDA_PATH%\include\cccl" /I"%ccl%" /I"%ccl%\infiniccl" /I"%lm%\csrc\layers\quantization""
set "flags=/nologo /c /utf-8 /std:c++17 /MD /EHsc /O2 /Gy /bigobj /DNDEBUG /DNOMINMAX /DUSE_INFINIRT_GRAPH /MP2"
if /i "%1"=="policy" goto policy
if /i "%1"=="trial" goto trial
if /i "%1"=="entry" goto entry
cl %flags% %inc% "%lm%\csrc\runtime\*.cc" "%lm%\csrc\runtime\tensor\*.cc" "%lm%\csrc\execution\trace\op_trace.cc" "%lm%\csrc\execution\graph\graph.cc" "%deps%\probe\w4_execution.cpp" "%lm%\csrc\layers\quantization\w4_marlin_adapter.cpp" || exit /b 3
:entry
cl %flags% %inc% "%lm%\test\native\w4_projection_test.cpp" || exit /b 4
:link
link /nologo /OPT:REF /OUT:test_w4_projection.exe /LIBPATH:"%deps%\build-ops-probe\src" /LIBPATH:"%sdk%\lib" /LIBPATH:"%CUDA_PATH%\lib\x64" *.obj infinirt.lib infiniops.lib cudart.lib || exit /b 5
copy /Y "%~dp0multi\infinirt.dll" . >nul || exit /b 6
copy /Y "%~dp0multi\infiniops.dll" . >nul || exit /b 7
exit /b 0
:policy
if not exist w4_projection_test.cpp exit /b 8
if exist *.obj exit /b 9
for %%f in ("%~dp0tune\*.obj") do if /i not "%%~nxf"=="w4_projection_test.obj" copy /Y "%%f" . >nul
cl %flags% %inc% w4_projection_test.cpp || exit /b 10
goto link
:trial
if not exist w4_execution.cpp exit /b 8
if exist *.obj exit /b 9
for %%f in ("%~dp0resident\*.obj") do if /i not "%%~nxf"=="w4_execution.obj" copy /Y "%%f" . >nul
cl %flags% %inc% w4_execution.cpp || exit /b 10
goto link
