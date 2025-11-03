# 🎯 立即開始使用

## ⚡ 超快速開始（3 步驟）

### 1️⃣ 測試你的電腦
```bash
python test_gpu.py
```

### 2️⃣ 執行對應的程式

**有 GPU（NVIDIA 或 Apple Silicon）:**
```bash
python llm_internals_tutorial_gpu.py
```

**沒有 GPU 或不確定:**
```bash
python llm_internals_tutorial.py
```

### 3️⃣ 查看結果
執行完成後會產生 4 張圖片：
- `weight_matrix.png` 
- `apple_similarity_across_layers.png`
- `attention_heatmap.png`
- `all_attention_maps.png`

---

## 📚 需要更多幫助？

- 🚀 **極簡指南**: [QUICKSTART.md](QUICKSTART.md)
- 📋 **完整說明**: [README.md](README.md)  
- ⚡ **GPU 設定**: [GPU_SETUP.md](GPU_SETUP.md)
- 📁 **檔案說明**: [FILE_STRUCTURE.md](FILE_STRUCTURE.md)

---

## ❓ 常見問題

### GPU 版本和 CPU 版本有什麼差別？
- **功能**: 完全相同
- **速度**: GPU 快 3-10 倍
- **使用**: GPU 版會自動偵測，沒 GPU 就用 CPU

### 我的電腦配備夠嗎？
- **最低**: 8GB RAM
- **建議**: 16GB RAM
- **有 GPU**: 更好（但不是必須）

### 首次執行要多久？
- **下載模型**: 5-10 分鐘（只需一次）
- **執行程式**: 
  - GPU: 1-2 分鐘
  - CPU: 5-7 分鐘

### 遇到錯誤怎麼辦？
1. 先執行 `python test_gpu.py` 診斷
2. 查看對應的說明文件
3. 嘗試另一個版本（GPU ↔ CPU）
4. 在 Issues 發問

---

## 🎓 這個程式能學到什麼？

你會探索大型語言模型的內部，包括：

1. **模型結構** - 看看神經網路有多少參數
2. **Token Embeddings** - 文字如何變成向量
3. **語義相似性** - 找出相近的詞彙
4. **Contextualized Embeddings** - 同一個字在不同句子中的表徵
5. **多義詞分析** - "apple" 水果 vs 公司的差異
6. **預測機制** - 每一層如何預測下一個字
7. **Attention 機制** - 模型如何關注不同的字詞

全部都有**視覺化圖表**！

---

## 💡 重要提醒

- ✅ 第一次執行會下載模型（~2.5 GB）
- ✅ 需要先登入 Hugging Face (`huggingface-cli login`)
- ✅ 需要同意 Llama 使用條款
- ✅ 兩個版本功能相同，選你方便的用
- ✅ 有問題就用 CPU 版本，一定能跑！

---

## 🚀 開始你的 AI 探索之旅！

```bash
# 確認環境
python test_gpu.py

# 開始學習
python llm_internals_tutorial_gpu.py
# 或
python llm_internals_tutorial.py
```

祝你學習愉快！ 🎉
