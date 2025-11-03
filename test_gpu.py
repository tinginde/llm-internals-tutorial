"""
GPU 偵測與測試腳本
執行這個腳本來確認你的 GPU 是否可用
"""

import torch
import sys

print("=" * 80)
print("GPU 偵測與測試")
print("=" * 80)

# 1. PyTorch 版本
print(f"\n[1] PyTorch 版本")
print(f"    版本: {torch.__version__}")
print(f"    安裝路徑: {torch.__file__}")

# 2. CUDA 支援
print(f"\n[2] NVIDIA CUDA 支援")
print(f"    CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    CUDA 版本: {torch.version.cuda}")
    print(f"    cuDNN 版本: {torch.backends.cudnn.version()}")
    print(f"    GPU 數量: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\n    GPU {i}:")
        print(f"      - 名稱: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"      - 總記憶體: {props.total_memory / 1024**3:.2f} GB")
        print(f"      - 計算能力: {props.major}.{props.minor}")
        print(f"      - 多處理器數: {props.multi_processor_count}")
else:
    print(f"    ❌ CUDA 不可用")

# 3. Apple MPS 支援
print(f"\n[3] Apple Silicon (MPS) 支援")
print(f"    MPS 可用: {torch.backends.mps.is_available()}")
if torch.backends.mps.is_available():
    print(f"    ✓ 可以使用 Apple Silicon GPU 加速")

# 4. 建議的裝置
print(f"\n[4] 建議使用的裝置")
if torch.cuda.is_available():
    device = "cuda"
    print(f"    裝置: {device}")
    print(f"    ✓ 將使用 NVIDIA GPU 加速")
elif torch.backends.mps.is_available():
    device = "mps"
    print(f"    裝置: {device}")
    print(f"    ✓ 將使用 Apple Silicon GPU 加速")
else:
    device = "cpu"
    print(f"    裝置: {device}")
    print(f"    ⚠ 將使用 CPU（較慢）")

# 5. 簡單的效能測試
print(f"\n[5] 簡單效能測試")
print(f"    正在進行矩陣乘法測試...")

size = 2000
device_obj = torch.device(device)

# CPU 測試
import time
a = torch.randn(size, size)
b = torch.randn(size, size)
start = time.time()
c = torch.mm(a, b)
cpu_time = time.time() - start
print(f"    CPU 時間: {cpu_time:.4f} 秒")

# GPU 測試（如果可用）
if device != "cpu":
    a = a.to(device_obj)
    b = b.to(device_obj)
    
    # Warm up
    _ = torch.mm(a, b)
    if device == "cuda":
        torch.cuda.synchronize()
    
    start = time.time()
    c = torch.mm(a, b)
    if device == "cuda":
        torch.cuda.synchronize()
    gpu_time = time.time() - start
    
    print(f"    {device.upper()} 時間: {gpu_time:.4f} 秒")
    print(f"    加速倍率: {cpu_time/gpu_time:.2f}x")

# 6. 記憶體資訊
if torch.cuda.is_available():
    print(f"\n[6] GPU 記憶體資訊")
    for i in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        free = total - allocated
        
        print(f"    GPU {i}:")
        print(f"      - 總記憶體: {total:.2f} GB")
        print(f"      - 已使用: {allocated:.2f} GB")
        print(f"      - 可用: {free:.2f} GB")

# 7. 安裝建議
print(f"\n[7] 安裝建議")
if not torch.cuda.is_available() and not torch.backends.mps.is_available():
    print(f"    ⚠ 未偵測到 GPU")
    print(f"\n    如果你有 NVIDIA GPU:")
    print(f"    1. 確認已安裝 NVIDIA 驅動: nvidia-smi")
    print(f"    2. 安裝 CUDA 版本的 PyTorch:")
    print(f"       pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print(f"\n    如果你使用 Mac M1/M2/M3:")
    print(f"    1. 更新 PyTorch 到最新版本:")
    print(f"       pip3 install --upgrade torch torchvision torchaudio")
    print(f"\n    否則使用 CPU 版本也可以執行，只是會比較慢")
else:
    print(f"    ✓ GPU 設定正確，可以開始使用！")

print("\n" + "=" * 80)
print("測試完成！")
print("=" * 80)

# 8. 總結建議
print(f"\n建議:")
if torch.cuda.is_available():
    print(f"  ✓ 執行: python llm_internals_tutorial_gpu.py")
    print(f"  ✓ 你的 GPU 可以大幅加速程式執行")
elif torch.backends.mps.is_available():
    print(f"  ✓ 執行: python llm_internals_tutorial_gpu.py")
    print(f"  ✓ Apple Silicon 會提供不錯的加速效果")
else:
    print(f"  • 執行: python llm_internals_tutorial.py (CPU 版本)")
    print(f"  • 或是: python llm_internals_tutorial_gpu.py (會自動使用 CPU)")
    print(f"  • CPU 版本會比較慢，但功能完全相同")

print()
