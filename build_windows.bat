@echo off
echo ====================================================
echo Building Branch Clustering App Windows Executable
echo ====================================================


REM Check if uv is installed
where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [Error] 'uv' is not installed or not in PATH.
    echo Please install uv on Windows first.
    echo Run this command in a PowerShell terminal:
    echo     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    pause
    exit /b 1
)

echo.
echo [1/3] Syncing dependencies with uv...
call uv sync
if %errorlevel% neq 0 (
    echo [Error] Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo [2/3] Building executable with PyInstaller...
REM --onedir creates a folder with the executable and its dependencies (better for large libs like open3d)
REM --windowed prevents a command prompt window from appearing when the GUI starts
REM --noconfirm overwrites existing build directories without prompting
call uv run pyinstaller --noconfirm --onedir --windowed --name "PointCloudBranchPruneAnnotator" --distpath "builtApplication" Annotator.py
if %errorlevel% neq 0 (
    echo [Error] PyInstaller build failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Build successful!
echo The built application can be found in the "builtApplication\PointCloudBranchPruneAnnotator" folder.
echo You can run the application by double clicking "builtApplication\PointCloudBranchPruneAnnotator\PointCloudBranchPruneAnnotator.exe"
pause
