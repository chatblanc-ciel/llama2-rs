# アーキテクチャ

## 元 llama2.c との対応

| 機能 | llama2.c | llama2-rs |
|------|----------|----------|
| 推論 (Pure Rust) | `run.c` | `infer_cpu.rs` — mmap + rayon |
| 推論 (Framework) | — | `infer.rs` — Burn (NdArray/WGPU/CUDA) |
| 学習 (Framework) | `train.py` (PyTorch) | `train.rs` — Burn (AdamW/Muon) |
| 学習 (Pure Rust) | — | `train_cpu.rs` — 手動 backward |

## バイナリ一覧

| バイナリ | 説明 | バックエンド |
|---------|------|------------|
| `infer` | Burn 推論 (generate/chat) | NdArray, WGPU, CUDA |
| `infer-cpu` | Pure Rust 推論 (generate/chat) | CPU (mmap + rayon) |
| `train` | Burn 学習 (AdamW/Muon) | NdArray, WGPU, CUDA |
| `train-cpu` | Pure Rust 学習 | CPU |
| `gen-test-data` | テストデータ生成 | — |

## データフロー

```mermaid
flowchart TD
    A["学習データ .bin (u16)"] --> B["train / train-cpu"]
    B --> C["model.bin (checkpoint)"]
    C --> D["infer / infer-cpu"]
    E["tokenizer.bin (BPE vocab)"] --> D
    D --> F["テキスト出力"]
```

## モジュール構成 (src/)

```
lib.rs
├── config.rs           ModelConfig (ヘッダ解析, hidden_dim 計算)
├── model/
│   ├── mod.rs          Transformer, TransformerBlock, KvCache
│   ├── attention.rs    Attention (Multi-Head / Grouped-Query)
│   ├── ffn.rs          FeedForward (SwiGLU)
│   └── rope.rs         RoPE (precompute_freqs, apply_rope, repeat_kv)
├── optim/
│   ├── mod.rs          re-export
│   └── muon.rs         MuonOptimizer (Newton-Schulz 直交化)
├── checkpoint.rs       .bin チェックポイント load/save
├── tokenizer.rs        BPE トークナイザ
├── sampler.rs          temperature / top-p サンプリング
└── data.rs             DataLoader (pretokenized u16 シャード)
```

## チェックポイント形式

llama2.c v0 形式。28 バイトヘッダ + f32 重みデータ。
詳細は [checkpoint.md](checkpoint.md) を参照。

## 学習データ形式

pretokenized バイナリシャード。u16 little-endian のトークン ID 列。

- ファイル名に `train` または `val` を含む `.bin` ファイル
- DataLoader がディレクトリ内から自動検出
- 最低トークン数: `batch_size × (seq_len + 1)`
