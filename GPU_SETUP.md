# GPU 加速版安裝指南

## 快速說明

GPU 版本的主程式是 `llm_internals_tutorial_gpu.py`，它會自動偵測並使用你的 GPU。

## GPU 支援情況

### ✅ NVIDIA GPU (CUDA)
- **支援的顯卡**: GTX 10 系列以上、RTX 系列
- **需要**: CUDA 11.8 或 12.1
- **加速效果**: 最明顯，通常快 5-10 倍

### ✅ Apple Silicon (M1/M2/M3/M4)
- **支援**: MacBook/Mac 的 M 系列晶片
- **使用**: Metal Performance Shaders (MPS)
- **加速效果**: 明顯，約快 3-5 倍

### ✅ AMD GPU (ROCm)
- **支援**: 部分 AMD GPU
- **較複雜**: 需要額外設定
- **建議**: 先試試 CPU 版本

## 安裝步驟

### 1️⃣ 確認你的 GPU 類型

**Windows/Linux:**
```bash
# NVIDIA GPU
nvidia-smi
```

**Mac:**
```bash
# Apple Silicon
system_profiler SPHardwareDataType | grep "Chip"
```

### 2️⃣ 安裝對應版本的 PyTorch

#### NVIDIA GPU (CUDA 11.8)
```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### NVIDIA GPU (CUDA 12.1) - 較新的顯卡
```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### Apple Silicon (M1/M2/M3/M4)
```bash
pip3 install torch torchvision torchaudio
```
注意：Mac 版本會自動支援 MPS

#### CPU 版本（沒有 GPU）
```bash
pip3 install torch torchvision torchaudio
```

### 3️⃣ 安裝其他套件
```bash
pip install -r requirements.txt
```

### 4️⃣ 測試 GPU 是否可用

```python
import torch

# 檢查 CUDA
if torch.cuda.is_available():
    print(f"✓ CUDA 可用: {torch.cuda.get_device_name(0)}")
    print(f"  GPU 數量: {torch.cuda.device_count()}")
    print(f"  CUDA 版本: {torch.version.cuda}")
    
# 檢查 Apple MPS
elif torch.backends.mps.is_available():
    print("✓ Apple MPS 可用")
    
else:
    print("⚠ 只能使用 CPU")
```

儲存為 `test_gpu.py` 並執行：
```bash
python test_gpu.py
```

### 5️⃣ 執行 GPU 加速版程式
```bash
python llm_internals_tutorial_gpu.py
```

## GPU 記憶體需求

| 模型 | 最低 VRAM | 建議 VRAM |
|------|-----------|-----------|
| Llama-3.2-1B | 2 GB | 4 GB |
| Llama-3.2-3B | 4 GB | 8 GB |
| Gemma-2-2B | 4 GB | 6 GB |

## 常見問題

### Q1: 顯示 "CUDA out of memory" 怎麼辦？

**解決方案:**
1. 關閉其他使用 GPU 的程式
2. 使用較小的模型（1B 而非 3B）
3. 減少批次大小
4. 改用 CPU 版本

### Q2: 我有 NVIDIA GPU 但程式還是用 CPU？

**可能原因:**
1. 沒有安裝 CUDA 版本的 PyTorch
2. CUDA 驅動版本太舊

**檢查方法:**
```bash
# 檢查 PyTorch CUDA
python -c "import torch; print(torch.version.cuda)"

# 檢查 NVIDIA 驅動
nvidia-smi
```

**解決方案:**
```bash
# 重新安裝 CUDA 版 PyTorch
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Q3: Mac M1/M2 要怎麼使用 GPU？

程式會自動偵測並使用 MPS。確保你的 PyTorch 版本 >= 2.0：
```bash
pip install --upgrade torch torchvision torchaudio
```

### Q4: GPU 加速效果不明顯？

可能原因：
1. 模型太小（1B 參數），CPU 也夠快
2. 資料傳輸成本高
3. GPU 記憶體不足，頻繁交換資料

### Q5: 可以同時用多張 GPU 嗎？

這個教學程式不需要多 GPU，但如果你要用大模型，可以修改：
```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    device_map="auto",  # 自動分配到多張 GPU
    torch_dtype=torch.float16
)
```

## GPU vs CPU 效能比較

以 Llama-3.2-1B 為例：

| 任務 | CPU (Intel i7) | GPU (RTX 3060) | GPU (M2 Max) |
|------|----------------|----------------|--------------|
| 載入模型 | 15 秒 | 8 秒 | 10 秒 |
| 推論一句 | 2 秒 | 0.3 秒 | 0.5 秒 |
| Hidden states | 5 秒 | 0.8 秒 | 1.2 秒 |
| Attention 分析 | 10 秒 | 1.5 秒 | 2 秒 |

## GPU 加速的技術細節

GPU 版本做了以下優化：

1. **自動裝置選擇**: 偵測 CUDA/MPS/CPU
2. **Mixed Precision**: GPU 使用 float16 節省記憶體
3. **記憶體管理**: 自動清理 GPU 快取
4. **批次處理**: 資料自動移到 GPU
5. **無梯度計算**: 使用 `torch.no_grad()` 節省記憶體

## 效能監控

程式會顯示：
- GPU 型號和記憶體大小
- 當前 GPU 記憶體使用量
- 最大 GPU 記憶體使用量

你也可以在另一個終端執行：
```bash
# NVIDIA
watch -n 1 nvidia-smi

# Mac (Activity Monitor)
# 開啟「活動監視器」查看「GPU 記錄」
```

## 進階優化（選用）

如果你想要更快的速度：

1. **使用 FlashAttention 2**
```bash
pip install flash-attn --no-build-isolation
```

2. **使用 8-bit 量化**
```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B-Instruct",
    load_in_8bit=True,
    device_map="auto"
)
```

3. **使用 BetterTransformer**
```python
model = model.to_bettertransformer()
```

## 參考資料

- PyTorch GPU 教學: https://pytorch.org/get-started/locally/
- CUDA 安裝指南: https://developer.nvidia.com/cuda-downloads
- Hugging Face 加速: https://huggingface.co/docs/transformers/perf_train_gpu_one
