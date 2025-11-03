@echo off
echo ================================
echo 語言模型內部運作教學程式 - 快速安裝
echo ================================

REM 檢查 Python 版本
echo.
echo [1/5] 檢查 Python 版本...
python --version
if errorlevel 1 (
    echo ❌ 找不到 Python，請先安裝 Python 3.8 或以上版本
    pause
    exit /b 1
)

REM 建立虛擬環境
echo.
echo [2/5] 建立虛擬環境...
python -m venv llm_env
if errorlevel 1 (
    echo ❌ 無法建立虛擬環境
    pause
    exit /b 1
)

REM 啟動虛擬環境
echo.
echo [3/5] 啟動虛擬環境...
call llm_env\Scripts\activate.bat

REM 升級 pip
echo.
echo [4/5] 升級 pip...
python -m pip install --upgrade pip

REM 安裝套件
echo.
echo [5/5] 安裝相依套件（這可能需要幾分鐘）...
pip install -r requirements.txt

echo.
echo ================================
echo ✓ 安裝完成！
echo ================================
echo.
echo 接下來請執行以下步驟：
echo.
echo 1. 登入 Hugging Face（需要先註冊帳號並建立 Token）：
echo    huggingface-cli login
echo.
echo 2. 執行程式：
echo    python llm_internals_tutorial.py
echo.
echo 提示：如果你已經啟動虛擬環境，可以直接執行步驟 1 和 2
echo       如果關閉命令提示字元後要再次執行，請先啟動虛擬環境：
echo       llm_env\Scripts\activate.bat
echo.
pause
