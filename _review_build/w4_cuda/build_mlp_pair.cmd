@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "deps=%TEMP%\codex-contest-w4-win"
set "lm=%~dp0..\..\InfiniLM"
set "ccl=%~dp0msvc\include"
set "bin=%~dp0mlp_pair"
if /i "%1"=="paired" set "bin=%CD%"
if not exist "%bin%" mkdir "%bin%"
cd /d "%bin%" || exit /b 2
set "inc=/I"%lm%\csrc" /I"%lm%\third_party\spdlog\include" /I"%lm%\third_party\json\single_include" /I"%deps%\install\include" /I"%deps%\InfiniOps-mlp\include" /I"%deps%\InfiniOps-mlp\generated\include" /I"%deps%\InfiniOps-mlp\src" /I"%CUDA_PATH%\include" /I"%CUDA_PATH%\include\cccl" /I"%ccl%" /I"%ccl%\infiniccl" /I"%lm%\csrc\layers\quantization""
set "flags=/nologo /c /utf-8 /std:c++17 /MD /EHsc /O2 /Gy /bigobj /DNDEBUG /DNOMINMAX /DUSE_INFINIRT_GRAPH"
if /i "%1"=="paired" goto paired
cl %flags% %inc% "%lm%\test\native\w4_mlp_pair_test.cpp" || exit /b 3
for %%F in ("%~dp0mlp\*.obj") do if /I not "%%~nxF"=="w4_mlp_test.obj" copy /Y "%%~fF" . >nul || exit /b 4
:link
link /nologo /OPT:REF /OUT:test_w4_mlp_pair.exe /LIBPATH:"%deps%\build-ops-mlp\src" /LIBPATH:"%deps%\install\lib" /LIBPATH:"%CUDA_PATH%\lib\x64" *.obj infinirt.lib infiniops.lib cudart.lib || exit /b 5
copy /Y "%~dp0mlp\infinirt.dll" . >nul || exit /b 6
copy /Y "%~dp0mlp\infiniops.dll" . >nul || exit /b 7
exit /b 0
:paired
if exist *.obj exit /b 8
if not exist layers\quantization\w4_execution.hpp exit /b 9
cl %flags% /MP2 /I. %inc% layers\quantization\w4_execution.cpp "%lm%\test\native\w4_paired_test.cpp" || exit /b 3
for %%F in ("%~dp0mlp\*.obj") do if /I not "%%~nxF"=="w4_mlp_test.obj" if /I not "%%~nxF"=="w4_execution.obj" copy /Y "%%~fF" . >nul || exit /b 4
goto link
