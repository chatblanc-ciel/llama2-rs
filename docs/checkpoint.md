# チェックポイント詳細

## 形式

llama2.c v0 形式。28 バイトヘッダ + f32 重みデータ。
llama2.c (C) および llama2-rs (Rust) 間で相互運用可能。

## ヘッダ

```
Offset  型     フィールド
─────────────────────────────
0       i32    dim
4       i32    hidden_dim
8       i32    n_layers
12      i32    n_heads
16      i32    n_kv_heads
20      i32    vocab_size (正: shared weights, 負: separate)
24      i32    seq_len
```

すべて little-endian。`vocab_size` の符号で shared weights を判定:
- 正: embedding と output projection が同じ重みを共有
- 負: 別々の重みを持つ (絶対値が実際の vocab_size)

## 重みの格納順序

```
1. token_embedding_table   (vocab_size × dim)
2. rms_att_weight          (n_layers × dim)           ← 各層の attention norm
3. wq                      (n_layers × dim × dim)
4. wk                      (n_layers × dim × kv_dim)
5. wv                      (n_layers × dim × kv_dim)
6. wo                      (n_layers × dim × dim)
7. rms_ffn_weight          (n_layers × dim)           ← 各層の FFN norm
8. w1                      (n_layers × dim × hidden_dim)
9. w2                      (n_layers × hidden_dim × dim)
10. w3                     (n_layers × dim × hidden_dim)
11. rms_final_weight       (dim)
12. freq_cis_real          (seq_len × head_size/2)    ← パディング (未使用)
13. freq_cis_imag          (seq_len × head_size/2)    ← パディング (未使用)
14. wcls                   (vocab_size × dim)          ← shared でない場合のみ
```

**注意**: 同種パラメータは全層分がまとめて格納される (層ごとではない)。
例: `wq[layer0], wq[layer1], ..., wq[layerN], wk[layer0], wk[layer1], ...`

freq_cis (12, 13) は C 版リーダーとの互換性のために存在するパディング。
Rust 版では RoPE テーブルを `precompute_freqs()` で再計算するため使用しない。

## Load (`checkpoint.rs::load_checkpoint`)

### 手順

```
1. File::open → mmap (ゼロコピー)
2. ModelConfig::from_bytes(&mmap) → ヘッダ解析
3. bytes_to_f32s(&mmap[28..]) → &[f32] として重みデータを参照
4. split_at() で各重みブロックの境界を切り出し
5. 各重みを Burn の Module に変換:
```

### Weight → Burn Linear 変換

```rust
fn linear<B: Backend>(data: &[f32], out_dim: usize, in_dim: usize, dev: &B::Device) -> nn::Linear<B> {
    // .bin: (out, in) → Burn: (in, out) なので transpose
    let tensor = tensor2(data, out_dim, in_dim, dev).transpose();
    nn::Linear {
        weight: Param::initialized(ParamId::new(), tensor),
        bias: None,
    }
}
```

**重要**: .bin 形式は PyTorch 慣例の `(out_features, in_features)` で格納。
Burn の `nn::Linear` は `(in_features, out_features)` なので、load 時に transpose する。

### 他のモジュール

- `nn::Embedding`: transpose 不要。`(vocab_size, dim)` のまま。
- `nn::RmsNorm`: 1D テンソル `(dim,)` を `gamma` パラメータに設定。

## Save (`checkpoint.rs::save_checkpoint`)

### 手順

```
1. ヘッダ (7 × i32) を書き出し
2. 各重みを格納順序に従って書き出し:
   - Embedding: transpose なし
   - Linear: .transpose() してから書き出し (Burn → .bin 変換)
   - RmsNorm: 1D テンソルをそのまま
3. freq_cis パディング (ゼロ埋め)
4. wcls (shared でない場合のみ)
```

### Burn Tensor → f32 バイト列

```rust
let data: Vec<f32> = tensor.to_data().to_vec().unwrap();
for v in &data {
    file.write_all(&v.to_le_bytes())?;
}
```
