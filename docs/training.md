# 学習パイプライン

## 全体フロー

```mermaid
flowchart TD
    A[学習データ .bin シャード] --> B[DataLoader バッチ生成]
    B --> C{学習ループ}
    C --> D["lr = cosine_schedule(iter)"]
    D --> E{eval_interval?}
    E -->|Yes| F["val_loss = evaluate()"]
    F --> G{val_loss < best?}
    G -->|Yes| H[save checkpoint]
    H --> I[勾配累積ループ]
    G -->|No| I
    E -->|No| I
    I --> J["forward_train → cross_entropy"]
    J --> K["backward → optimizer.step"]
    K --> C
    C -->|完了| L[model.bin checkpoint]
```

## DataLoader (`data.rs`)

### シャード形式

pretokenized バイナリファイル。u16 little-endian のトークン ID 列。

```
[token_0: u16][token_1: u16][token_2: u16]...
```

### シャード検出

`data_dir` 内の `.bin` ファイルからファイル名に `train` / `val` を含むものを検出:

```rust
shards = read_dir(data_dir)
    .filter(|p| p.extension() == "bin" && p.contains(split))
```

### バッチ生成

連続するトークン列から (x, y) ペアを生成:

```
データ: [t0, t1, t2, t3, t4, ...]
x = [t0, t1, t2, t3]   (seq_len = 4)
y = [t1, t2, t3, t4]   (1 トークン先にシフト)
```

シャード末尾に達すると次のシャードに自動切替。全シャードを巡回するとシャッフル。

## Burn 版学習 (`train.rs`)

### Cosine LR スケジュール

```
if iter < warmup:
    lr = max_lr × iter / warmup
else:
    ratio = (iter - warmup) / (max_iters - warmup)
    lr = 0.5 × (1 + cos(π × ratio)) × max_lr
```

線形 warmup → cosine 減衰。

### 勾配累積

`grad_accum_steps` 回のマイクロバッチで勾配を蓄積:

```rust
for _micro in 0..args.grad_accum_steps {
    let loss = forward_and_loss();
    let scaled = loss / grad_accum_steps;
    let grads = scaled.backward();
    model = optimizer.step(lr, model, grads);
}
```

### 評価と保存

`eval_interval` ごとに validation loss を計算。
best loss を更新したら `{out_dir}/model.bin` に保存。

## Pure Rust 版学習 (`train_cpu.rs`)

※未実装。`infer_cpu.rs` の forward パスに backward を追加する方針。

### 必要な勾配計算

| 演算 | forward | backward |
|------|---------|----------|
| Embedding | `x[token * dim..(token+1) * dim]` | `d_embedding[token] += d_output` |
| RMSNorm | `y = w × (x / √(mean(x²) + ε))` | chain rule で `d_w`, `d_x` |
| MatMul | `y = Wx` | `d_W = d_y ⊗ x`, `d_x = W^T × d_y` |
| RoPE | 回転変換 | 逆回転 (cos, -sin) |
| SiLU | `x × σ(x)` | `σ(x) + x × σ(x) × (1 - σ(x))` |
| Softmax | `exp(x) / Σexp(x)` | `y × (d_y - Σ(y × d_y))` |
| CrossEntropy | `-log(softmax(logits)[target])` | `softmax - one_hot` |

## オプティマイザ

### AdamW

Burn 標準の `AdamWConfig`。設定値:

| パラメータ | 値 |
|-----------|-----|
| β1 | 0.9 |
| β2 | 0.95 |
| weight_decay | 0.1 |

### Muon (`optim/muon.rs`)

MomentUm Orthogonalized by Newton-schulz。

#### アルゴリズム

2D パラメータ (重み行列):
```
1. Momentum 更新:    m = μ × m + grad
2. Nesterov 先読み:  u = μ × m + grad
3. Newton-Schulz 直交化: u_orth = NS(u)
4. 重み更新:         w = w - lr × u_orth
```

1D パラメータ (norm weight 等):
```
Simple momentum SGD: m = μ × m + grad, w = w - lr × m
```

#### Newton-Schulz 直交化

入力行列の最近接直交行列を近似する反復法:

```
X = u / ||u||_F                        (Frobenius ノルムで正規化)
for _ in 0..ns_steps:
    X = 1.5 × X - 0.5 × X × X^T × X  (直交性を改善)
```

rows < cols の場合は転置してから適用し、結果を転置して戻す。

#### パラメータ

| パラメータ | デフォルト | 説明 |
|-----------|-----------|------|
| μ (mu) | 0.95 | momentum 係数 |
| ns_steps | 5 | Newton-Schulz 反復回数 |
