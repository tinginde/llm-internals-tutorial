# 語言模型內部運作教學程式

這是李宏毅教授《生成式人工智慧及機器學習導論》第三講的配套程式碼，已從 Google Colab 轉換為可在本地環境執行。

## 系統需求

- Python 3.8 或以上
- 建議至少 8GB RAM（16GB 更佳）
- 約 5GB 的硬碟空間（用於儲存模型）
- 如果有 GPU 會更快，但 CPU 也可以執行

## 安裝步驟

### 1. 建立虛擬環境（建議）

```bash
# 使用 venv
python -m venv llm_env
source llm_env/bin/activate  # Linux/Mac
# 或
llm_env\Scripts\activate  # Windows

# 或使用 conda
conda create -n llm_env python=3.10
conda activate llm_env
```

### 2. 安裝相依套件

```bash
pip install -r requirements.txt
```

### 3. 設定 Hugging Face Token（重要！）

在執行程式之前，你需要：

1. 前往 https://huggingface.co/ 註冊帳號
2. 前往 https://huggingface.co/settings/tokens 建立一個 Token
3. 前往 https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct 同意使用條款
4. 執行以下指令登入：

```bash
huggingface-cli login
```

或在 Python 中執行：

```python
from huggingface_hub import login
login()
```

## 執行程式

### � 互動式 Notebook 版本（推薦）

最佳體驗方式：使用 Jupyter Notebook 進行互動式探索

```bash
# 在 VS Code 中開啟
code llm_internals_interactive.ipynb

# 或使用 Jupyter Notebook
jupyter notebook llm_internals_interactive.ipynb
```

**Notebook 版本特色：**
- 🔬 **逐步探索** - 每個功能獨立的 cell，可以單獨運行
- 🛠️ **互動工具** - 內建多種探索函數，隨時修改參數
- 📊 **豐富視覺化** - 更好的圖表和分析結果
- 💡 **詳細說明** - 每個步驟都有清楚的解釋

### �🚀 GPU 加速版

如果你有 NVIDIA GPU 或 Apple Silicon (M1/M2/M3)：

```bash
# 先測試 GPU 是否可用
python test_gpu.py

# 執行 GPU 加速版
python llm_internals_tutorial_gpu.py
```

GPU 版本會自動偵測並使用你的顯卡，速度快 **3-10 倍**！

詳細的 GPU 安裝指南請看：[GPU_SETUP.md](GPU_SETUP.md)

### 💻 CPU 版本

如果沒有 GPU 或測試失敗：

```bash
python llm_internals_tutorial.py
```

程式會自動：
1. 下載 Llama 3.2 1B 模型（首次執行需要幾分鐘）
2. 分析模型結構和參數
3. 探索 token embeddings
4. 分析 hidden states
5. 視覺化 attention 機制
6. 生成多張視覺化圖片

## 檔案說明

### 📚 主要檔案
- `llm_internals_interactive.ipynb` - **互動式 Notebook 版本**（推薦）
- `llm_internals_tutorial_gpu.py` - GPU 加速版腳本
- `llm_internals_tutorial.py` - CPU 版本腳本
- `test_gpu.py` - GPU 測試工具
- `requirements.txt` - Python 相依套件清單

### 📄 說明文件
- `README.md` - 專案說明（本檔案）
- `QUICKSTART.md` - 快速開始指南
- `GPU_SETUP.md` - GPU 設定詳細教學
- `START_HERE.md` - 新手入門指南

### 🔧 安裝腳本
- `setup.bat` - Windows 自動安裝腳本
- `setup.sh` - Linux/Mac 自動安裝腳本

## 輸出檔案

執行完成後會產生以下圖片：

- `weight_matrix.png` / `weight_matrix_analysis.png` - 模型權重矩陣視覺化
- `apple_similarity_across_layers.png` - 多義詞在不同層的相似度變化
- `attention_heatmap.png` - 特定層的 attention 權重熱圖
- `all_attention_maps.png` - 所有層和 heads 的 attention 總覽

## 程式內容說明

這個程式分為十個部分：

1. **載入模型** - 從 Hugging Face 下載 Llama 模型
2. **檢查模型結構** - 查看模型有多少參數和層數
3. **視覺化權重矩陣** - 看看神經網路的權重長什麼樣子
4. **Token Embedding 分析** - 理解文字如何被轉換成向量
5. **尋找相似的 Tokens** - 找出語義相近的字詞
6. **分析 Hidden States** - 觀察每一層的輸出
7. **Contextualized Embeddings** - 看同一個字在不同句子中的表徵
8. **多義詞分析** - 比較 "apple"（水果 vs 公司）的表徵變化
9. **預測下一個 Token** - 了解每一層如何預測下一個字
10. **Attention 視覺化** - 看模型如何注意不同的字詞

## 常見問題

### Q: 記憶體不足怎麼辦？

A: 程式預設使用 Llama-3.2-1B 模型（較小）。如果還是不夠，可以：
- 關閉其他應用程式
- 註解掉第二個模型的載入部分
- 減少分析的句子數量

### Q: 下載模型很慢？

A: 模型檔案約 2-3GB，首次下載需要時間。下載後會快取在本地，之後執行就很快了。

### Q: 能用其他模型嗎？

A: 可以！只要修改程式中的模型名稱即可，例如：
- `meta-llama/Llama-3.2-3B-Instruct`（更大但更準確）
- `google/gemma-2-2b-it`
- 其他在 Hugging Face 上的語言模型

### Q: 在 CPU 上執行會很慢嗎？

A: CPU 可以執行，但會比 GPU 慢。建議：
- 第一次執行耐心等待
- 減少分析的文字長度
- 如果有 GPU，PyTorch 會自動使用

## 學習資源

- 原始課程：https://speech.ee.ntu.edu.tw/~hylee/genai/2024-spring.php
- Hugging Face Transformers 文件：https://huggingface.co/docs/transformers
- PyTorch 教學：https://pytorch.org/tutorials/

## 授權

本程式基於李宏毅教授的課程教材，僅供教育用途使用。

## 聯絡方式

如有問題，請參考原始課程資料或在 Hugging Face 論壇提問。
