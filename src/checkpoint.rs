use burn::module::{Param, ParamId};
use burn::nn;
use burn::prelude::*;
use memmap2::Mmap;
use std::fs::File;

use crate::config::ModelConfig;
use crate::model::{Attention, FeedForward, Transformer, TransformerBlock, precompute_freqs};

fn bytes_to_f32s(b: &[u8]) -> &[f32] {
    assert!(b.len() % 4 == 0 && b.as_ptr() as usize % 4 == 0);
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
}

fn tensor1<B: Backend>(data: &[f32], d0: usize, dev: &B::Device) -> Tensor<B, 1> {
    Tensor::from_floats(TensorData::new(data.to_vec(), [d0]), dev)
}

fn tensor2<B: Backend>(data: &[f32], d0: usize, d1: usize, dev: &B::Device) -> Tensor<B, 2> {
    Tensor::from_floats(TensorData::new(data.to_vec(), [d0, d1]), dev)
}

fn linear<B: Backend>(
    data: &[f32],
    out_dim: usize,
    in_dim: usize,
    dev: &B::Device,
) -> nn::Linear<B> {
    // .bin stores weight as (out, in) [PyTorch convention]
    // burn stores weight as (in, out), so transpose
    let tensor = tensor2(data, out_dim, in_dim, dev).transpose();
    nn::Linear {
        weight: Param::initialized(ParamId::new(), tensor),
        bias: None,
    }
}

fn embedding<B: Backend>(
    data: &[f32],
    vocab: usize,
    dim: usize,
    dev: &B::Device,
) -> nn::Embedding<B> {
    nn::Embedding {
        weight: Param::initialized(ParamId::new(), tensor2(data, vocab, dim, dev)),
    }
}

fn rms_norm<B: Backend>(data: &[f32], dim: usize, dev: &B::Device) -> nn::RmsNorm<B> {
    nn::RmsNorm {
        gamma: Param::initialized(ParamId::new(), tensor1(data, dim, dev)),
        epsilon: 1e-5,
    }
}

/// Load a Transformer from a version-0 .bin checkpoint.
pub fn load_checkpoint<B: Backend>(
    path: &str,
    device: &B::Device,
) -> anyhow::Result<(ModelConfig, Transformer<B>)> {
    let file = File::open(path).map_err(|e| anyhow::anyhow!("couldn't open checkpoint: {e}"))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let (config, shared) = ModelConfig::from_bytes(&mmap);

    let data = bytes_to_f32s(&mmap[28..]);
    let dim = config.dim;
    let kv = config.kv_dim();
    let hd = config.hidden_dim;
    let hs = config.head_size();
    let nl = config.n_layers;
    let vs = config.vocab_size;

    // Split weights in .bin order
    let (emb, r) = data.split_at(vs * dim);
    let (rms_att, r) = r.split_at(nl * dim);
    let (wq, r) = r.split_at(nl * dim * dim);
    let (wk, r) = r.split_at(nl * dim * kv);
    let (wv, r) = r.split_at(nl * dim * kv);
    let (wo, r) = r.split_at(nl * dim * dim);
    let (rms_ffn, r) = r.split_at(nl * dim);
    let (w1, r) = r.split_at(nl * dim * hd);
    let (w2, r) = r.split_at(nl * hd * dim);
    let (w3, r) = r.split_at(nl * dim * hd);
    let (rms_final, r) = r.split_at(dim);
    let r = &r[config.seq_len * hs..]; // skip freq_cis
    let wcls = if shared { emb } else { &r[..vs * dim] };

    let layers = (0..nl)
        .map(|l| TransformerBlock {
            attention_norm: rms_norm(&rms_att[l * dim..(l + 1) * dim], dim, device),
            attention: Attention {
                wq: linear(&wq[l * dim * dim..(l + 1) * dim * dim], dim, dim, device),
                wk: linear(&wk[l * dim * kv..(l + 1) * dim * kv], kv, dim, device),
                wv: linear(&wv[l * dim * kv..(l + 1) * dim * kv], kv, dim, device),
                wo: linear(&wo[l * dim * dim..(l + 1) * dim * dim], dim, dim, device),
                n_heads: config.n_heads,
                n_kv_heads: config.n_kv_heads,
                head_dim: hs,
            },
            ffn_norm: rms_norm(&rms_ffn[l * dim..(l + 1) * dim], dim, device),
            feed_forward: FeedForward {
                w1: linear(&w1[l * dim * hd..(l + 1) * dim * hd], hd, dim, device),
                w2: linear(&w2[l * hd * dim..(l + 1) * hd * dim], dim, hd, device),
                w3: linear(&w3[l * dim * hd..(l + 1) * dim * hd], hd, dim, device),
            },
        })
        .collect();

    let (freqs_cos, freqs_sin) = precompute_freqs::<B>(config.seq_len, hs, device);

    let transformer = Transformer {
        tok_embeddings: embedding(emb, vs, dim, device),
        layers,
        norm: rms_norm(rms_final, dim, device),
        output: linear(wcls, vs, dim, device),
        freqs_cos,
        freqs_sin,
        dim,
        n_heads: config.n_heads,
        n_kv_heads: config.n_kv_heads,
        vocab_size: vs,
        seq_len: config.seq_len,
    };

    Ok((config, transformer))
}

/// Export a Transformer to version-0 .bin format.
pub fn save_checkpoint<B: Backend>(
    model: &Transformer<B>,
    config: &ModelConfig,
    path: &str,
    shared_weights: bool,
) -> anyhow::Result<()> {
    use std::io::Write;

    let mut file = std::fs::File::create(path)?;
    let _dim = config.dim;
    let _kv = config.kv_dim();
    let _hd = config.hidden_dim;
    let hs = config.head_size();
    let vs = if shared_weights {
        config.vocab_size as i32
    } else {
        -(config.vocab_size as i32)
    };

    // Header: 7 x i32
    for &v in &[
        config.dim as i32,
        config.hidden_dim as i32,
        config.n_layers as i32,
        config.n_heads as i32,
        config.n_kv_heads as i32,
        vs,
        config.seq_len as i32,
    ] {
        file.write_all(&v.to_le_bytes())?;
    }

    let write_tensor =
        |f: &mut std::fs::File, t: &Tensor<B, 2>, transpose: bool| -> anyhow::Result<()> {
            let t = if transpose {
                t.clone().transpose()
            } else {
                t.clone()
            };
            let data: Vec<f32> = t.to_data().to_vec().unwrap();
            for v in &data {
                f.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        };
    let write_tensor1 = |f: &mut std::fs::File, t: &Tensor<B, 1>| -> anyhow::Result<()> {
        let data: Vec<f32> = t.to_data().to_vec().unwrap();
        for v in &data {
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    };

    // token_embedding_table (Embedding: no transpose, stored as (vocab, dim))
    write_tensor(&mut file, &model.tok_embeddings.weight.val(), false)?;
    // rms_att_weight per layer
    for layer in &model.layers {
        write_tensor1(&mut file, &layer.attention_norm.gamma.val())?;
    }
    // wq, wk, wv, wo per layer (Linear: burn (in,out) → .bin (out,in), so transpose)
    for layer in &model.layers {
        write_tensor(&mut file, &layer.attention.wq.weight.val(), true)?;
    }
    for layer in &model.layers {
        write_tensor(&mut file, &layer.attention.wk.weight.val(), true)?;
    }
    for layer in &model.layers {
        write_tensor(&mut file, &layer.attention.wv.weight.val(), true)?;
    }
    for layer in &model.layers {
        write_tensor(&mut file, &layer.attention.wo.weight.val(), true)?;
    }
    // rms_ffn_weight per layer
    for layer in &model.layers {
        write_tensor1(&mut file, &layer.ffn_norm.gamma.val())?;
    }
    // w1, w2, w3 per layer
    for layer in &model.layers {
        write_tensor(&mut file, &layer.feed_forward.w1.weight.val(), true)?;
    }
    for layer in &model.layers {
        write_tensor(&mut file, &layer.feed_forward.w2.weight.val(), true)?;
    }
    for layer in &model.layers {
        write_tensor(&mut file, &layer.feed_forward.w3.weight.val(), true)?;
    }
    // rms_final_weight
    write_tensor1(&mut file, &model.norm.gamma.val())?;
    // freq_cis padding (C reader expects to skip over these)
    let freq_size = config.seq_len * hs / 2;
    let zeros = vec![0.0f32; freq_size];
    for _ in 0..2 {
        for v in &zeros {
            file.write_all(&v.to_le_bytes())?;
        }
    }
    // wcls (only if not shared)
    if !shared_weights {
        write_tensor(&mut file, &model.output.weight.val(), true)?;
    }

    Ok(())
}
