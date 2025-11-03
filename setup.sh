#!/bin/bash

echo "================================"
echo "語言模型內部運作教學程式 - 快速安裝"
echo "================================"

# 檢查 Python 版本
echo ""
echo "[1/5] 檢查 Python 版本..."
python3 --version

if [ $? -ne 0 ]; then
    echo "❌ 找不到 Python3，請先安裝 Python 3.8 或以上版本"
    exit 1
fi

# 建立虛擬環境
echo ""
echo "[2/5] 建立虛擬環境..."
python3 -m venv llm_env

if [ $? -ne 0 ]; then
    echo "❌ 無法建立虛擬環境"
    exit 1
fi

# 啟動虛擬環境
echo ""
echo "[3/5] 啟動虛擬環境..."
source llm_env/bin/activate

# 升級 pip
echo ""
echo "[4/5] 升級 pip..."
pip install --upgrade pip

# 安裝套件
echo ""
echo "[5/5] 安裝相依套件（這可能需要幾分鐘）..."
pip install -r requirements.txt

echo ""
echo "================================"
echo "✓ 安裝完成！"
echo "================================"
echo ""
echo "接下來請執行以下步驟："
echo ""
echo "1. 登入 Hugging Face（需要先註冊帳號並建立 Token）："
echo "   huggingface-cli login"
echo ""
echo "2. 執行程式："
echo "   python llm_internals_tutorial.py"
echo ""
echo "提示：如果你已經啟動虛擬環境，可以直接執行步驟 1 和 2"
echo "      如果關閉終端機後要再次執行，請先啟動虛擬環境："
echo "      source llm_env/bin/activate"
echo ""
