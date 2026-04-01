# 推論パイプライン

## 全体フロー

```mermaid
flowchart TD
    A[checkpoint .bin] --> C[モデル読み込み]
    B[tokenizer .bin] --> D[トークナイザ構築]
    C --> E[プロンプト encode]
    D --> E
    E --> F{生成ループ}
    F --> G["forward(token)"]
    G --> H["sample(logits)"]
    H --> I["decode(token)"]
    I --> J[print]
    J --> F
```

## Pure Rust 版 (`infer_cpu.rs`)

llama2.c の `run.c` を直接 Rust に移植した実装。外部フレームワーク不使用。

### ゼロコピー重み読み込み

```rust
let mmap = unsafe { Mmap::map(&file) };     // ファイル全体を mmap
let (config, shared) = Config::from_bytes(&mmap);  // 先頭 28 byte からヘッダ解析
let weight_data = bytes_to_f32s(&mmap[28..]);      // 残りを &[f32] として参照
let weights = Weights::from_data(weight_data, &config, shared);
```

`Weights` 構造体は mmap 上の `&[f32]` スライスへの借用。コピーは発生しない:

```rust
struct Weights<'a> {
    token_embedding_table: &'a [f32],  // mmap の一部を直接参照
    wq: &'a [f32],
    // ...
}
```

`split_at()` で各重みの境界を切り出す。

### 並列行列積

`rayon` の `par_iter_mut` で出力ベクトルの各要素を並列計算:

```rust
fn matmul(xout: &mut [f32], x: &[f32], w: &[f32], n: usize, d: usize) {
    xout[..d].par_iter_mut().enumerate().for_each(|(i, out)| {
        *out = w[i * n..(i + 1) * n].iter()
            .zip(x[..n].iter())
            .map(|(a, b)| a * b).sum();
    });
}
```

### RunState

推論中の中間テンソルをすべて事前確保した `Vec<f32>`:

```rust
struct RunState {
    x: Vec<f32>,          // (dim,)     — 現在の hidden state
    xb: Vec<f32>,         // (dim,)     — attention 出力 / FFN 入力
    q: Vec<f32>,          // (dim,)     — query
    k: Vec<f32>,          // (kv_dim,)  — key
    key_cache: Vec<f32>,  // (n_layers × seq_len × kv_dim) — 全層の KV cache
    // ...
}
```

### Generate モード

1. プロンプトを BPE encode
2. ループ: `forward(token, pos)` → sample → decode → print
3. EOS (token 1) で停止

### Chat モード

Llama 2 chat テンプレートを使用:

```
[INST] <<SYS>>
{system_prompt}
<</SYS>>

{user_prompt} [/INST]
```

- EOS (token 2) で user/assistant ターンを切り替え
- stdin から対話的にユーザー入力を受け取り

## Burn 版 (`infer.rs`)

Burn フレームワークにより、デバイス (CPU/GPU) を切り替え可能な推論実装。

### チェックポイント読み込み (`checkpoint.rs`)

```
mmap → bytes_to_f32s → split_at で各重みを切り出し
    → tensor2(data, out_dim, in_dim) で Tensor 化
    → .transpose() で Burn の (in, out) 形式に変換
    → nn::Linear { weight: Param::initialized(...), bias: None }
```

**重要**: .bin 形式は PyTorch 慣例の `(out, in)` で格納。
Burn は `(in, out)` なので、`linear()` ヘルパーで transpose する。

### 推論ループ

```rust
let logits = model.forward_inference(token, pos, &mut cache);  // (1, vocab)
let logits_1d: Tensor<B, 1> = logits.squeeze();
let next = sampler.sample(logits_1d);  // u32
```

デバイス選択:

```rust
match args.device.as_str() {
    "cpu"  => run_generate::<NdArray>(&NdArrayDevice::Cpu, &args),
    "gpu"  => run_generate::<Wgpu>(&WgpuDevice::default(), &args),    // --features wgpu
    "cuda" => run_generate::<Cuda>(&Default::default(), &args),         // --features cuda
}
```

## トークナイザ (`tokenizer.rs`)

### tokenizer.bin 形式

```
[max_token_length: i32]
for each token (0..vocab_size):
    [score: f32]
    [len: i32]
    [bytes: u8 × len]
```

### BPE エンコード

1. BOS トークン (1) を追加
2. テキストが空でなければスペーストークンを追加
3. 各文字を vocab から検索。見つからなければ UTF-8 バイト + 3 にフォールバック
4. **Greedy merge**: 隣接トークンペアのうち最高スコアの組を反復的に結合

```
["O", "n", "c", "e"] → ["On", "c", "e"] → ["Once"] → ...
```

### デコード

- トークン ID → vocab 文字列
- BOS (token 1) 直後のスペースを除去
- `<0xHH>` hex escape → 生バイトに変換

## サンプラー (`sampler.rs`)

### Greedy (temperature = 0)

logits の argmax を返す。決定的。

### Categorical (temperature > 0, topp 無効)

```
logits /= temperature
probs = softmax(logits)
coin = random_f32()
累積分布 > coin となる最初のトークンを選択
```

### Top-p (Nucleus) サンプリング

```
cutoff = (1 - topp) / (vocab_size - 1)
cutoff 以上の確率のトークンだけを残す
確率降順にソート
累積確率 > topp で打ち切り
打ち切られた範囲内でサンプリング
```

### RNG

xorshift ベースの擬似乱数生成器。再現性のためシード指定可能。
