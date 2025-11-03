# 📁 檔案結構說明

## 完整檔案列表

```
語言模型內部運作教學/
│
├── 📖 說明文件
│   ├── README.md                        ← 📋 完整說明文件（先看這個）
│   ├── QUICKSTART.md                    ← 🚀 三步驟快速開始（推薦新手）
│   └── GPU_SETUP.md                     ← ⚡ GPU 詳細設定指南
│
├── 🐍 主程式
│   ├── llm_internals_tutorial_gpu.py   ← ⚡ GPU 加速版（有顯卡用這個）
│   └── llm_internals_tutorial.py       ← 💻 CPU 版本（穩定版）
│
├── 🔧 工具程式
│   ├── test_gpu.py                      ← 🔍 GPU 偵測測試（建議先執行）
│   ├── setup.sh                         ← 🐧 Linux/Mac 自動安裝
│   └── setup.bat                        ← 🪟 Windows 自動安裝
│
└── 📦 設定檔
    └── requirements.txt                 ← 📦 Python 套件清單
```

## 🎯 使用流程圖

```
開始
  │
  ├─→ [新手] 看 QUICKSTART.md
  │     │
  │     ├─→ 執行 test_gpu.py
  │     │     │
  │     │     ├─→ [有 GPU] → llm_internals_tutorial_gpu.py ⚡
  │     │     └─→ [無 GPU] → llm_internals_tutorial.py 💻
  │     │
  │     └─→ [遇到問題] → 看 GPU_SETUP.md
  │
  └─→ [老手] 看 README.md → 選擇對應版本執行
```

## 📊 檔案大小與執行時間

### 檔案大小
- 主程式: ~15 KB（非常小！）
- 說明文件: ~10 KB
- 模型下載: ~2-3 GB（首次執行）

### 執行時間估計
| 環境 | 首次執行 | 後續執行 |
|------|---------|---------|
| GPU (RTX 3060) | 3-5 分鐘 | 1-2 分鐘 |
| Apple M2 | 4-6 分鐘 | 2-3 分鐘 |
| CPU (i7) | 8-12 分鐘 | 5-7 分鐘 |

*首次執行包含模型下載時間*

## 🎨 程式會產生的檔案

執行後會在當前目錄產生：

```
輸出檔案/
├── weight_matrix.png                    ← 權重矩陣視覺化
├── apple_similarity_across_layers.png   ← 多義詞分析圖
├── attention_heatmap.png                ← Attention 熱圖
└── all_attention_maps.png               ← 完整 Attention 總覽
```

## 💾 硬碟空間需求

| 項目 | 大小 |
|------|------|
| 程式本身 | < 1 MB |
| Python 套件 | ~2 GB |
| Llama-3.2-1B 模型 | ~2.5 GB |
| 輸出圖片 | ~5 MB |
| **總計** | **~5 GB** |

## 🔄 版本差異對照

### GPU 版本 vs CPU 版本

| 特性 | GPU 版本 | CPU 版本 |
|------|---------|---------|
| 檔案名 | `llm_internals_tutorial_gpu.py` | `llm_internals_tutorial.py` |
| 自動偵測 GPU | ✅ | ❌ |
| 記憶體優化 | ✅ (float16) | ❌ (float32) |
| 記憶體監控 | ✅ | ❌ |
| 速度 | ⚡⚡⚡ 快 | 💻 標準 |
| 相容性 | 需要 GPU | ✅ 都能跑 |
| 功能完整度 | 100% | 100% |

**重要**: 兩個版本功能完全相同，只是 GPU 版本更快！

## 📝 各文件的用途

### 📖 QUICKSTART.md（最重要！）
- **適合**: 初次使用者
- **內容**: 三步驟快速開始
- **特色**: 簡單明瞭，不囉嗦

### 📋 README.md
- **適合**: 想了解完整功能的使用者
- **內容**: 詳細的安裝、使用、問題排解
- **特色**: 完整但較長

### ⚡ GPU_SETUP.md
- **適合**: 想使用 GPU 加速的使用者
- **內容**: GPU 設定、疑難排解、效能比較
- **特色**: 技術細節較多

## 🎓 學習路徑建議

### 路徑 1：極速入門（10 分鐘）
```
1. 看 QUICKSTART.md 前半部
2. 執行 test_gpu.py
3. 執行對應的主程式
4. 完成！
```

### 路徑 2：完整學習（30 分鐘）
```
1. 看完整個 QUICKSTART.md
2. 執行 test_gpu.py
3. 看 GPU_SETUP.md（如果有 GPU）
4. 執行主程式並理解每個步驟
5. 查看產生的圖片
6. 嘗試修改程式碼
```

### 路徑 3：深度研究（2 小時）
```
1. 看完所有說明文件
2. 執行兩個版本比較差異
3. 修改程式測試不同參數
4. 嘗試不同的模型
5. 閱讀原始課程講義
```

## 🆘 遇到問題時的查找順序

```
遇到問題
  │
  ├─→ 是安裝問題？
  │     └─→ 看 README.md 的「安裝步驟」
  │
  ├─→ 是 GPU 問題？
  │     ├─→ 執行 test_gpu.py 診斷
  │     └─→ 看 GPU_SETUP.md 的「常見問題」
  │
  ├─→ 是執行錯誤？
  │     └─→ 看 README.md 的「常見問題」
  │
  └─→ 還是不行？
        └─→ 用 CPU 版本 llm_internals_tutorial.py
```

## 🎁 額外資源

### 程式內建的教學內容
程式分為 10 個部分，每部分都有詳細註解：
1. 載入模型
2. 檢查模型結構
3. 視覺化權重
4. Embedding 分析
5. 相似詞查找
6. Hidden States 分析
7. Contextualized Embeddings
8. 多義詞分析
9. 預測機制
10. Attention 視覺化

### 可以修改的參數
- 模型選擇（1B/3B/其他）
- 分析的文字內容
- 視覺化的層數和 head
- Top-K 相似詞數量

## 💡 使用技巧

### 技巧 1：節省時間
首次執行選擇網路較好的時間，下載模型會比較快

### 技巧 2：節省記憶體
如果記憶體不足，只執行你感興趣的部分（可以註解掉其他部分）

### 技巧 3：快速測試
修改程式後，可以用較短的文字測試，確認無誤後再用完整文字

### 技巧 4：比較實驗
同時保留 GPU 和 CPU 版本，可以比較執行時間差異

## 📞 取得協助

1. 🔍 **先自己診斷**: `python test_gpu.py`
2. 📖 **查看文件**: QUICKSTART.md → README.md → GPU_SETUP.md
3. 💻 **備用方案**: 改用另一個版本試試
4. 🌐 **網路搜尋**: 錯誤訊息 + "PyTorch" 或 "Transformers"
5. 💬 **尋求幫助**: GitHub Issues 或課程論壇

## ✨ 總結

- 🚀 **新手**: 直接看 `QUICKSTART.md`
- 💻 **保守**: 用 `llm_internals_tutorial.py`
- ⚡ **激進**: 用 `llm_internals_tutorial_gpu.py`
- 🔧 **遇到問題**: 看 `GPU_SETUP.md`
- 📖 **要完整資訊**: 看 `README.md`

**最重要的**: 任何版本都能完成教學目標！選擇最適合你的就好 😊
