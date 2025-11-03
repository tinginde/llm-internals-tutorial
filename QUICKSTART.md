# 🎯 快速開始指南

## 我該用哪個版本？

```
有 GPU？ 
  ├─ 是 NVIDIA GPU (GTX/RTX) 
  │   └─ 使用 llm_internals_tutorial_gpu.py ⚡ (最快)
  │
  ├─ 是 Apple Silicon (M1/M2/M3/M4)
  │   └─ 使用 llm_internals_tutorial_gpu.py ⚡ (快)
  │
  └─ 沒有 GPU 或不確定
      └─ 使用 llm_internals_tutorial.py 💻 (穩定)
```

## 三步驟快速開始

### 步驟 1️⃣：測試你的環境

```bash
python test_gpu.py
```

這會告訴你：
- ✅ 是否有可用的 GPU
- ✅ 應該用哪個版本
- ✅ 預期的加速效果

### 步驟 2️⃣：安裝對應的 PyTorch

**如果有 NVIDIA GPU:**
```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**如果是 Mac M1/M2/M3:**
```bash
pip3 install torch torchvision torchaudio
```

**如果只有 CPU:**
```bash
pip3 install torch torchvision torchaudio
```

### 步驟 3️⃣：執行程式

**GPU 版本（推薦）:**
```bash
python llm_internals_tutorial_gpu.py
```

**CPU 版本（穩定）:**
```bash
python llm_internals_tutorial.py
```

## 檔案說明

| 檔案 | 用途 | 適用對象 |
|------|------|----------|
| `test_gpu.py` | 🔍 測試 GPU | 所有人先執行這個 |
| `llm_internals_tutorial_gpu.py` | ⚡ GPU 加速版主程式 | 有 GPU 的使用者 |
| `llm_internals_tutorial.py` | 💻 CPU 版主程式 | 沒 GPU 或保守使用者 |
| `GPU_SETUP.md` | 📖 詳細 GPU 設定指南 | 遇到問題時參考 |
| `README.md` | 📋 完整說明文件 | 所有功能說明 |
| `requirements.txt` | 📦 套件清單 | pip 安裝用 |
| `setup.sh` / `setup.bat` | 🚀 自動安裝腳本 | 快速安裝環境 |

## 效能比較

### Llama-3.2-1B 模型執行時間

| 任務 | CPU (i7) | GPU (RTX 3060) | M2 Max |
|------|----------|----------------|--------|
| 載入模型 | 15秒 | 8秒 | 10秒 |
| 分析一句話 | 2秒 | 0.3秒 | 0.5秒 |
| 完整執行 | 5分鐘 | 1分鐘 | 1.5分鐘 |

**結論**: GPU 版本快 **3-5 倍** ⚡

## 記憶體需求

| 配置 | CPU RAM | GPU VRAM |
|------|---------|----------|
| 最低要求 | 8 GB | 2 GB |
| 建議配置 | 16 GB | 4 GB |
| 舒適配置 | 32 GB | 8 GB |

## 常見問題速查

### ❓ Q: 我不確定有沒有 GPU？
**A:** 執行 `python test_gpu.py` 就知道了！

### ❓ Q: GPU 版本報錯怎麼辦？
**A:** 用 CPU 版本 `llm_internals_tutorial.py`，功能完全相同！

### ❓ Q: 可以在 Colab 上跑嗎？
**A:** 可以！Colab 有免費 GPU，直接上傳程式執行即可。

### ❓ Q: Mac 要怎麼用 GPU？
**A:** M1/M2/M3/M4 都支援！直接執行 GPU 版本即可自動偵測。

### ❓ Q: 我有 AMD GPU？
**A:** 建議先用 CPU 版本，AMD GPU 支援較複雜。

### ❓ Q: 記憶體不足怎麼辦？
**A:** 
1. 關閉其他程式
2. 用 1B 模型（預設已經是）
3. 降低批次大小

## 疑難排解

### 🔧 CUDA 相關錯誤

**錯誤**: `CUDA out of memory`
```bash
# 解決方案：使用較小的模型或 CPU 版本
python llm_internals_tutorial.py
```

**錯誤**: `CUDA not available`
```bash
# 檢查 CUDA 安裝
nvidia-smi

# 重新安裝 PyTorch
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### 🔧 Mac MPS 相關錯誤

**錯誤**: `MPS backend not available`
```bash
# 更新 PyTorch
pip install --upgrade torch torchvision torchaudio
```

### 🔧 其他常見錯誤

**錯誤**: `ImportError: No module named 'transformers'`
```bash
pip install -r requirements.txt
```

**錯誤**: `401 Unauthorized (Hugging Face)`
```bash
huggingface-cli login
# 然後輸入你的 Token
```

## 取得幫助

1. 📖 先看 [GPU_SETUP.md](GPU_SETUP.md) 詳細說明
2. 🔍 執行 `python test_gpu.py` 診斷問題
3. 💬 在 GitHub Issues 發問
4. 📧 參考原課程論壇

## 祝你使用愉快！🎉

有任何問題都可以：
- 執行 `test_gpu.py` 診斷
- 查看 `GPU_SETUP.md` 詳細指南
- 使用 CPU 版本作為備案

**記住**：CPU 版本也很好用，只是慢一點而已！
