# llama2-rs

[llama2.c](https://github.com/karpathy/llama2.c) の Rust 再実装。推論と学習の両方をサポート。

## 特徴

- **Pure Rust 推論** (`infer-cpu`) -- mmap によるゼロコピー重み読み込み、rayon による並列行列積
- **Burn フレームワーク推論** (`infer`) -- CPU / GPU (WGPU) / CUDA バックエンド対応
- **Burn フレームワーク学習** (`train`) -- AdamW + cosine LR スケジュール、勾配累積、評価ループ
- **Pure Rust 学習** (`train-cpu`) -- 手動 backward
- **Muon オプティマイザ** -- Newton-Schulz 直交化によるモーメンタム最適化
- **テストデータ生成** (`gen-test-data`) -- E2E テスト用ダミーデータ生成
- llama2.c と同じ `.bin` チェックポイント形式を使用（相互運用可能）

## アーキテクチャ概要

```mermaid
flowchart TD
    A["学習データ .bin (u16)"] --> B["train / train-cpu"]
    B --> C["model.bin (checkpoint)"]
    C --> D["infer / infer-cpu"]
    E["assets/tokenizer.bin (BPE vocab)"] --> D
    D --> F["テキスト出力"]
```

## バイナリ一覧

| バイナリ | 説明 | バックエンド |
|---------|------|------------|
| `infer` | Burn 推論 (generate/chat) | NdArray, WGPU, CUDA |
| `infer-cpu` | Pure Rust 推論 (generate/chat) | CPU (mmap + rayon) |
| `train` | Burn 学習 (AdamW/Muon) | NdArray, WGPU, CUDA |
| `train-cpu` | Pure Rust 学習 | CPU |
| `gen-test-data` | テストデータ生成 | -- |

## モジュール構成 (src/)

```mermaid
flowchart LR
    subgraph lib["lib.rs"]
        config["config.rs\nModelConfig"]
        subgraph model["model/"]
            mod_rs["mod.rs\nTransformer, TransformerBlock, KvCache"]
            attention["attention.rs\nAttention (MHA / GQA)"]
            ffn["ffn.rs\nFeedForward (SwiGLU)"]
            rope["rope.rs\nRoPE"]
        end
        subgraph optim["optim/"]
            optim_mod["mod.rs"]
            muon["muon.rs\nMuonOptimizer"]
        end
        checkpoint["checkpoint.rs\nload / save"]
        tokenizer["tokenizer.rs\nBPE"]
        sampler["sampler.rs\ntemperature / top-p"]
        data["data.rs\nDataLoader"]
    end
```

## ビルド

```bash
# CPU バックエンド（デフォルト）
cargo build --release

# GPU (WGPU) バックエンド
cargo build --release --features wgpu

# CUDA バックエンド
# 事前に CUDA_PATH の設定が必要:
export CUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1"
cargo build --release --features cuda
```

## 使い方

> **注意**: デフォルトの tokenizer パスは `tokenizer.bin` だが、本リポジトリでは `assets/tokenizer.bin` に配置されている。
> コマンド実行時は `-z assets/tokenizer.bin` を指定すること。

### 推論（Burn）

```bash
cargo run --release --bin infer -- assets/stories15M.bin \
  -z assets/tokenizer.bin -i "Once upon a time" -n 256
```

| オプション | 説明 | デフォルト |
|---|---|---|
| `-t` | temperature (0=greedy) | 1.0 |
| `-p` | top-p sampling | 0.9 |
| `-s` | 乱数シード (0=時刻) | 0 |
| `-n` | 生成ステップ数 | 256 |
| `-i` | 入力プロンプト | なし |
| `-z` | tokenizer ファイル | tokenizer.bin |
| `-d` | デバイス (cpu/gpu/cuda) | cpu |

GPU / CUDA バックエンドで推論する場合:

```bash
# WGPU
cargo run --release --features wgpu --bin infer -- assets/stories15M.bin \
  -z assets/tokenizer.bin -i "Once upon a time" -n 256 -d gpu

# CUDA (事前に export CUDA_PATH=... が必要)
cargo run --release --features cuda --bin infer -- assets/stories15M.bin \
  -z assets/tokenizer.bin -i "Once upon a time" -n 256 -d cuda
```

### 推論（Pure Rust / CPU）

```bash
cargo run --release --bin infer-cpu -- assets/stories15M.bin \
  -z assets/tokenizer.bin -i "Once upon a time"
```

generate / chat モード対応:

```bash
cargo run --release --bin infer-cpu -- assets/stories15M.bin \
  -z assets/tokenizer.bin -m chat
```

### 学習

```bash
cargo run --release --bin train -- \
  --data-dir data --out-dir out \
  --dim 288 --n-layers 6 --n-heads 6 \
  --vocab-size 32000 --seq-len 256 \
  --batch-size 32 --max-iters 100000
```

学習データは llama2.c の `tinystories` 形式（pretokenized `.bin` シャード）を使用。

### テストデータ生成

E2E テスト用のダミー学習データを生成する:

```bash
cargo run --release --bin gen-test-data -- --data-dir data --num-tokens 2048
```

## CUDA バックエンドの設定

CUDA バックエンド (`--features cuda`) を使用する場合、ビルド・実行前に `CUDA_PATH` 環境変数の設定が必要:

```bash
export CUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1"
```

パスは環境にインストールされている CUDA Toolkit のバージョンに合わせて変更すること。

## 外部アセット

`assets/` ディレクトリに含まれるファイルの出典は `assets/SOURCE` を参照。

- `assets/tokenizer.bin` -- BPE トークナイザ (vocab_size=32000)
- `assets/stories15M.bin` -- 15M パラメータの事前学習モデル

## チェックポイント形式

llama2.c v0 形式: 28 バイトヘッダ（dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len）+ f32 重みデータ。
詳細は [docs/checkpoint.md](docs/checkpoint.md) を参照。

## ライセンス

MIT -- 元プロジェクト [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy に基づく。
