# Transformer モデル実装

llama2-rs の Transformer は Llama 2 アーキテクチャの実装。
Burn フレームワークの `Module` derive マクロを使用し、自動微分に対応する。

## 全体構造

```mermaid
flowchart TD
    A["入力トークン"] --> B["tok_embeddings\nnn::Embedding (vocab_size, dim)"]
    B --> C

    subgraph C["TransformerBlock x n_layers"]
        direction TB
        D["attention_norm (RMSNorm)"] --> E["Attention (wq, wk, wv, wo + RoPE)"]
        E --> F["+ residual"]
        F --> G["ffn_norm (RMSNorm)"]
        G --> H["FeedForward (SwiGLU: w1, w2, w3)"]
        H --> I["+ residual"]
    end

    C --> J["norm (最終 RMSNorm)"]
    J --> K["output\nnn::Linear (dim, vocab_size)"]
    K --> L["logits"]
```

## Attention (`model/attention.rs`)

### 構造

```rust
pub struct Attention<B: Backend> {
    pub wq: nn::Linear<B>,   // (dim, dim)         — query projection
    pub wk: nn::Linear<B>,   // (dim, kv_dim)      — key projection
    pub wv: nn::Linear<B>,   // (dim, kv_dim)      — value projection
    pub wo: nn::Linear<B>,   // (dim, dim)         — output projection
    pub n_heads: usize,       // query head 数
    pub n_kv_heads: usize,    // KV head 数 (GQA 用)
    pub head_dim: usize,      // dim / n_heads
}
```

### Grouped-Query Attention (GQA)

`n_kv_heads < n_heads` のとき、複数の query head が同じ KV head を共有する。
`repeat_kv()` で KV テンソルを query head 数に展開:

```
KV: (batch, n_kv_heads, seq, hd)
  → reshape: (batch, n_kv_heads, 1, seq, hd)
  → repeat:  (batch, n_kv_heads, rep, seq, hd)  where rep = n_heads / n_kv_heads
  → reshape: (batch, n_heads, seq, hd)
```

### KV Cache

推論時は過去の K, V を `KvCache` に蓄積。毎ステップ `Tensor::cat` で新しいトークンを追記:

```rust
let k_all = match k_cache.take() {
    Some(prev) => Tensor::cat(vec![prev, k_new], 2),  // seq 次元に追記
    None => k_new,
};
```

### 推論時の forward (`forward_inf`)

1. Q, K, V を projection
2. Q, K に RoPE 適用
3. KV cache を更新
4. GQA 展開
5. Attention: `softmax(Q @ K^T / √hd) @ V`
6. Output projection

## RoPE (`model/rope.rs`)

### Rotary Positional Encoding

位置情報をベクトルの回転として埋め込む。各 head の隣接する2要素をペアとし、
位置 `pos` と次元インデックスから決まる角度で回転する。

### 周波数テーブルの事前計算

```
freq[i] = 1 / 10000^(2i / head_size)
val = pos × freq[i]
cos_table[pos][i] = cos(val)
sin_table[pos][i] = sin(val)
```

`precompute_freqs()` で `(seq_len, head_size/2)` の cos/sin テーブルを生成。

### 回転の適用

複素数回転 `(a + bi)(cos θ + i sin θ)` を実数演算で実現:

```
out_real = x_real × cos - x_imag × sin
out_imag = x_real × sin + x_imag × cos
```

- `apply_rope()`: 推論用。1 トークン、shape `(1, n_heads*head_size)`
- `apply_rope_batch()`: 学習用。バッチ全体、shape `(batch, heads, seq, hd)`

## FeedForward — SwiGLU (`model/ffn.rs`)

SwiGLU は Llama 2 の FFN 活性化関数:

```
output = w2(SiLU(w1(x)) × w3(x))
```

- `w1`: gate projection (dim → hidden_dim)
- `w3`: up projection (dim → hidden_dim)
- `w2`: down projection (hidden_dim → dim)
- SiLU = `x × σ(x)` (Sigmoid Linear Unit)

### hidden_dim の計算

```rust
pub fn compute_hidden_dim(dim: usize, multiple_of: usize) -> usize {
    let hd = 4 * dim;
    let hd = 2 * hd / 3;
    ((hd + multiple_of - 1) / multiple_of) * multiple_of
}
```

`2/3 × 4 × dim` を `multiple_of` の倍数に切り上げ。

## RMSNorm

Root Mean Square Layer Normalization。LayerNorm と異なり平均の中心化を行わない:

```
output[i] = weight[i] × (x[i] / √(mean(x²) + ε))
```

Burn 標準の `nn::RmsNorm` を使用。Pre-norm アーキテクチャ:
各 TransformerBlock で attention / FFN の **前** に正規化を適用。

## forward_train vs forward_inference

| | forward_train | forward_inference |
|---|---|---|
| 入力 | `(batch, seq)` トークン列 | 1 トークン (`u32`) |
| Attention | Causal mask (上三角 -∞) | KV cache で逐次処理 |
| RoPE | `apply_rope_batch` (全位置) | `apply_rope` (1 位置) |
| 出力 | `(batch, seq, vocab_size)` | `(1, vocab_size)` |
| 用途 | 学習 (cross-entropy loss) | 自己回帰生成 |
