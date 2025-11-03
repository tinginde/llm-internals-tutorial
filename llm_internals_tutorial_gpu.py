"""
語言模型內部運作教學程式（GPU 加速版）
原始來源：李宏毅教授《生成式人工智慧及機器學習導論》第三講
本程式已轉換為可在本地環境執行，並支援 GPU 加速
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import numpy as np

# 設定中文顯示（如果需要）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("語言模型內部運作教學程式（GPU 加速版）")
print("=" * 80)

# ============================================================================
# GPU 檢測與設定
# ============================================================================
print("\n[GPU 檢測]")
print("-" * 80)

# 檢查 CUDA 是否可用
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"✓ 檢測到 GPU: {torch.cuda.get_device_name(0)}")
    print(f"  - CUDA 版本: {torch.version.cuda}")
    print(f"  - GPU 記憶體: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"  - 可用記憶體: {torch.cuda.mem_get_info()[0] / 1024**3:.2f} GB")
    
    # 設定記憶體管理策略
    torch.cuda.empty_cache()  # 清空快取
    
elif torch.backends.mps.is_available():
    # Apple Silicon (M1/M2/M3) 的 GPU
    device = torch.device("mps")
    print("✓ 檢測到 Apple Silicon GPU (MPS)")
    print("  - 將使用 Metal Performance Shaders 加速")
    
else:
    device = torch.device("cpu")
    print("⚠ 未檢測到 GPU，將使用 CPU")
    print("  - 提示：如果你有 NVIDIA GPU，請確認已安裝 CUDA 版本的 PyTorch")
    print("  - 安裝指令: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")

print(f"\n使用裝置: {device}")
print("-" * 80)

# ============================================================================
# 第一部分：載入模型
# ============================================================================
print("\n[步驟 1] 載入 Llama 模型...")
print("注意：首次執行會下載模型，可能需要幾分鐘時間")

try:
    # 載入 tokenizer
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
    
    # 載入模型並移到指定裝置
    print("正在載入模型到裝置...")
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct",
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,  # GPU 使用 float16 節省記憶體
        device_map="auto" if device.type == "cuda" else None,  # 自動分配到 GPU
        low_cpu_mem_usage=True  # 減少 CPU 記憶體使用
    )
    
    # 如果沒有自動分配，手動移到裝置
    if device.type != "cuda":
        model = model.to(device)
    
    print(f"✓ 模型載入完成！參數量: {model.num_parameters():,}")
    
    if device.type == "cuda":
        print(f"  - GPU 記憶體使用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"  - 模型精度: float16 (節省記憶體)")
    elif device.type == "mps":
        print(f"  - 使用 Apple Silicon GPU 加速")
    
except Exception as e:
    print(f"❌ 載入模型時發生錯誤: {e}")
    print("\n可能的解決方案:")
    print("1. 確認已登入 Hugging Face: huggingface-cli login")
    print("2. 確認已同意 Llama 使用條款: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct")
    print("3. 檢查網路連線")
    raise

# 如果你的電腦有足夠記憶體，可以取消註解下面這段來載入第二個模型
"""
print("\n[步驟 2] 載入 Gemma 模型...")
tokenizer2 = AutoTokenizer.from_pretrained("google/gemma-2-2b-it")
model2 = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b-it",
    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    device_map="auto" if device.type == "cuda" else None,
).to(device)
print(f"✓ 模型載入完成！參數量: {model2.num_parameters():,}")
"""

# ============================================================================
# 第二部分：檢查模型結構
# ============================================================================
print("\n" + "=" * 80)
print("第二部分：檢查模型結構")
print("=" * 80)

print(f"\n模型參數量: {model.num_parameters():,}")

print("\n模型參數結構（前 20 個）:")
for idx, (name, param) in enumerate(model.named_parameters()):
    if idx >= 20:
        print("... (省略更多參數)")
        break
    print(f"{name:80}  |  shape: {tuple(param.shape)}")

# ============================================================================
# 第三部分：檢視權重矩陣
# ============================================================================
print("\n" + "=" * 80)
print("第三部分：視覺化權重矩陣")
print("=" * 80)

# 將權重移到 CPU 進行視覺化
weight = model.state_dict()["model.layers.15.mlp.up_proj.weight"].cpu().numpy()
print(f"權重矩陣形狀: {weight.shape}")

# 視覺化權重矩陣的一部分
plt.figure(figsize=(8, 6))
plt.imshow(weight[:100, :100], cmap="RdBu")
plt.colorbar()
plt.title("權重矩陣視覺化 (前 100×100)")
plt.savefig('weight_matrix.png', dpi=150, bbox_inches='tight')
print("✓ 權重矩陣圖片已儲存為 'weight_matrix.png'")
plt.close()

# ============================================================================
# 第四部分：Embedding 分析
# ============================================================================
print("\n" + "=" * 80)
print("第四部分：Token Embedding 分析")
print("=" * 80)

# 取出 embedding table (移到 CPU)
input_embedding = model.state_dict()["model.embed_tokens.weight"].cpu().numpy()
print(f"Embedding 矩陣形狀: {input_embedding.shape}")
print(f"  - 詞彙表大小: {input_embedding.shape[0]:,} 個 tokens")
print(f"  - 向量維度: {input_embedding.shape[1]} 維")

# 查看特定 token 的 embedding
token_id = 2
token = tokenizer.decode(token_id)
embedding_vector = input_embedding[token_id]
print(f"\nToken ID {token_id} 對應的 Token: '{token}'")
print(f"Embedding 向量前 10 維: {embedding_vector[:10]}")

# ============================================================================
# 第五部分：找最相似的 tokens
# ============================================================================
print("\n" + "=" * 80)
print("第五部分：尋找最相似的 Tokens")
print("=" * 80)

def find_similar_tokens(token_text, top_k=20):
    """找出與給定 token 最相似的其他 tokens"""
    # 轉換成 token ID
    token_ids = tokenizer.encode(token_text)
    if len(token_ids) > 2:  # 如果被切成多個 token
        token_id = token_ids[1]
    else:
        token_id = token_ids[0] if len(token_ids) == 1 else token_ids[1]
    
    # 取得 embedding
    embedding = [input_embedding[token_id]]
    
    # 計算餘弦相似度
    sims = cosine_similarity(embedding, input_embedding)[0]
    
    # 排序並取最相近的
    nearest = sims.argsort()[::-1][1:top_k+1]  # 排除自己本身
    
    print(f'\n和 "{token_text}" 最相近的 {top_k} 個 token：')
    for idx in nearest:
        print(f'  {tokenizer.decode(idx):15s} (相似度: {sims[idx]:.4f})')

# 測試幾個不同的字
test_tokens = ["apple", "Apple", "king", "queen"]
for token in test_tokens:
    try:
        find_similar_tokens(token, top_k=10)
    except:
        print(f"無法處理 token: {token}")

# ============================================================================
# 第六部分：分析 Hidden States
# ============================================================================
print("\n" + "=" * 80)
print("第六部分：分析 Hidden States (各層表徵)")
print("=" * 80)

def analyze_hidden_states(text):
    """分析文字在模型各層的表徵"""
    inputs = tokenizer.encode(text, return_tensors="pt").to(device)  # 移到 GPU
    print(f"\n分析文字: '{text}'")
    print(f"Token IDs: {inputs.tolist()}")
    
    with torch.no_grad():  # 不計算梯度，節省記憶體
        outputs = model(inputs, output_hidden_states=True)
    
    hidden_states = outputs.hidden_states
    
    print(f"總共有 {len(hidden_states)} 層輸出（包含 embedding 層）")
    print(f"每層輸出形狀: {hidden_states[0].shape}")
    print(f"  - [batch_size, sequence_length, hidden_size]")
    
    return hidden_states

# 分析一個簡單的句子
text = "How are you?"
hidden_states = analyze_hidden_states(text)

# 清理 GPU 記憶體
if device.type == "cuda":
    torch.cuda.empty_cache()
    print(f"\nGPU 記憶體使用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

# ============================================================================
# 第七部分：Contextualized Embeddings
# ============================================================================
print("\n" + "=" * 80)
print("第七部分：Contextualized Token Embeddings")
print("=" * 80)

def get_token_embeddings_at_layer(text, layer_num):
    """取得文字在特定層的 token embeddings"""
    inputs = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(device)
    
    with torch.no_grad():
        outputs = model(inputs, output_hidden_states=True)
    
    hidden_states = outputs.hidden_states
    hidden_states_layer = hidden_states[layer_num].cpu()  # 移回 CPU
    
    tokens = tokenizer.tokenize(text)
    
    print(f"\n文字: '{text}' (第 {layer_num} 層)")
    for t, token in enumerate(tokens):
        vec = hidden_states_layer[0][t].numpy()
        print(f"  Token: {token:15s} | Embedding 前5維: {vec[:5]}")

# 比較不同句子中相同字的 embedding
layer_num = 10
sentences = [
    "How about you?",
    "How are you?",
    "Nice to meet you."
]

for sent in sentences:
    try:
        get_token_embeddings_at_layer(sent, layer_num)
    except Exception as e:
        print(f"處理句子時發生錯誤: {e}")

# ============================================================================
# 第八部分：分析 "apple" 在不同語境的表徵
# ============================================================================
print("\n" + "=" * 80)
print("第八部分：多義詞分析 - 'apple' 在不同語境的表徵變化")
print("=" * 80)

sentence1 = "I ate an apple for breakfast."
sentence2 = "The company that brought us the iPad and AirPods is apple."

# 找出 apple 在句子中的位置
inputs1 = tokenizer.encode(sentence1, return_tensors="pt").to(device)
inputs2 = tokenizer.encode(sentence2, return_tensors="pt").to(device)

print(f"句子1: {sentence1}")
print(f"Token IDs: {inputs1.tolist()}")
print(f"\n句子2: {sentence2}")
print(f"Token IDs: {inputs2.tolist()}")

# 取得 hidden states
with torch.no_grad():
    outputs1 = model(inputs1, output_hidden_states=True)
    outputs2 = model(inputs2, output_hidden_states=True)

hidden_states1 = outputs1.hidden_states
hidden_states2 = outputs2.hidden_states

# apple 在兩個句子中的位置
idx1 = 4
idx2 = 13

# 計算每一層的相似度
distances = []
for l in range(len(hidden_states1)):
    vec1 = hidden_states1[l][0][idx1].cpu().detach().numpy()
    vec2 = hidden_states2[l][0][idx2].cpu().detach().numpy()
    cos_sim = cosine_similarity([vec1], [vec2])[0][0]
    distances.append(cos_sim)

# 繪製相似度變化圖
layers = list(range(len(distances)))
plt.figure(figsize=(10, 6))
plt.plot(layers, distances, marker='o', linewidth=2, markersize=8)
plt.xticks(layers)
plt.xlabel("Layer Number", fontsize=12)
plt.ylabel("Cosine Similarity", fontsize=12)
plt.title("'apple' 在不同語境下的相似度變化", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('apple_similarity_across_layers.png', dpi=150, bbox_inches='tight')
print("\n✓ 相似度變化圖已儲存為 'apple_similarity_across_layers.png'")
plt.close()

# 清理記憶體
if device.type == "cuda":
    torch.cuda.empty_cache()

# ============================================================================
# 第九部分：預測下一個 token
# ============================================================================
print("\n" + "=" * 80)
print("第九部分：各層預測的下一個 Token")
print("=" * 80)

def predict_next_token_per_layer(text):
    """顯示每一層預測的下一個 token"""
    input_ids = tokenizer.encode(text, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    
    hidden_states = outputs.hidden_states
    
    print(f"\n輸入文字: '{text}'")
    print(f"各層預測的下一個 token:")
    
    for l in range(len(hidden_states)):
        logits = model.lm_head(hidden_states[l])
        last_token_logits = logits[0, -1]
        next_token_id = torch.argmax(last_token_logits)
        predicted_token = tokenizer.decode(next_token_id)
        print(f"  Layer {l:2d} → '{predicted_token}'")

# 測試幾個不同的輸入
test_texts = [
    "The weather is",
    "I love eating",
    "The capital of France is"
]

for text in test_texts:
    try:
        predict_next_token_per_layer(text)
    except Exception as e:
        print(f"預測時發生錯誤: {e}")

# 清理記憶體
if device.type == "cuda":
    torch.cuda.empty_cache()

# ============================================================================
# 第十部分：Attention 視覺化
# ============================================================================
print("\n" + "=" * 80)
print("第十部分：Attention 機制視覺化")
print("=" * 80)

text = "The apple is green. What color is the apple?"
tokens = tokenizer.tokenize(text, add_special_tokens=True)
inputs = tokenizer.encode(text, return_tensors="pt").to(device)

# 設定使用 eager mode 以取得 attention weights
model.config._attn_implementation = "eager"

with torch.no_grad():
    outputs = model(inputs, output_attentions=True)

attentions = outputs.attentions
print(f"\n文字: '{text}'")
print(f"Tokens: {tokens}")
print(f"總共有 {len(attentions)} 層")
print(f"每層 attention shape: {attentions[0].shape}")
print(f"  [batch_size, num_heads, seq_len, seq_len]")

# 視覺化特定層和 head 的 attention
layer_idx = 5
head_idx = 3

attn_matrix = attentions[layer_idx][0][head_idx].cpu().detach().numpy()

plt.figure(figsize=(12, 10))
plt.imshow(attn_matrix, cmap="viridis")
plt.xticks(range(len(tokens)), tokens, rotation=90)
plt.yticks(range(len(tokens)), tokens)
plt.title(f"Layer {layer_idx+1}, Head {head_idx+1} Attention Weights", fontsize=14)
plt.colorbar()
plt.tight_layout()
plt.savefig('attention_heatmap.png', dpi=150, bbox_inches='tight')
print(f"\n✓ Attention 熱圖已儲存為 'attention_heatmap.png'")
plt.close()

# 視覺化所有層和 heads 的 attention（縮圖版）
num_layers = len(attentions)
num_heads = attentions[0].shape[1]

fig, axes = plt.subplots(num_layers, num_heads, figsize=(num_heads*1.5, num_layers*1.5))

if num_layers == 1 and num_heads == 1:
    axes = [[axes]]
elif num_layers == 1:
    axes = [axes]
elif num_heads == 1:
    axes = [[ax] for ax in axes]

for layer_idx in range(num_layers):
    for head_idx in range(num_heads):
        ax = axes[layer_idx][head_idx]
        attn_matrix = attentions[layer_idx][0, head_idx].cpu().detach().numpy()
        ax.imshow(attn_matrix, cmap="viridis")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"L{layer_idx+1}\nH{head_idx+1}", fontsize=6)

plt.suptitle("All Attention Maps (Layer × Head)", fontsize=14)
plt.tight_layout()
plt.savefig('all_attention_maps.png', dpi=150, bbox_inches='tight')
print("✓ 所有 Attention maps 已儲存為 'all_attention_maps.png'")
plt.close()

# ============================================================================
# 總結與清理
# ============================================================================
if device.type == "cuda":
    print(f"\n最終 GPU 記憶體使用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"最大 GPU 記憶體使用: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    torch.cuda.empty_cache()

print("\n" + "=" * 80)
print("程式執行完成！")
print("=" * 80)
print("\n已生成以下檔案:")
print("  1. weight_matrix.png - 權重矩陣視覺化")
print("  2. apple_similarity_across_layers.png - 多義詞相似度分析")
print("  3. attention_heatmap.png - Attention 權重熱圖")
print("  4. all_attention_maps.png - 所有層的 Attention maps")
print("\n透過這個程式，你已經探索了:")
print("  ✓ 模型的參數結構")
print("  ✓ Token embeddings 和語義相似性")
print("  ✓ Contextualized embeddings 如何隨層數變化")
print("  ✓ 多義詞在不同語境下的表徵")
print("  ✓ 每一層如何預測下一個 token")
print("  ✓ Attention 機制如何關注不同的 tokens")

if device.type == "cuda":
    print("\n✓ 使用 GPU 加速完成，執行速度更快！")
elif device.type == "mps":
    print("\n✓ 使用 Apple Silicon GPU 加速完成！")
else:
    print("\n提示：如果你有 NVIDIA GPU，安裝 CUDA 版 PyTorch 可以大幅加速")
    
print("\n" + "=" * 80)
