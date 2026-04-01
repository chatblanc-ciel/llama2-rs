use burn::prelude::*;

/// Precompute RoPE frequency tables for all positions.
/// Returns (cos, sin) tensors of shape (seq_len, head_size/2).
pub fn precompute_freqs<B: Backend>(
    seq_len: usize,
    head_size: usize,
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    let half = head_size / 2;
    let mut cos_data = vec![0.0f32; seq_len * half];
    let mut sin_data = vec![0.0f32; seq_len * half];
    for pos in 0..seq_len {
        for i in 0..half {
            let freq = 1.0 / 10000.0f32.powf(2.0 * i as f32 / head_size as f32);
            let val = pos as f32 * freq;
            cos_data[pos * half + i] = val.cos();
            sin_data[pos * half + i] = val.sin();
        }
    }
    let cos = Tensor::from_floats(TensorData::new(cos_data, [seq_len, half]), device);
    let sin = Tensor::from_floats(TensorData::new(sin_data, [seq_len, half]), device);
    (cos, sin)
}

/// Apply RoPE to a single-token tensor: x shape (1, n_heads*head_size).
pub fn apply_rope<B: Backend>(
    x: Tensor<B, 2>,
    cos: Tensor<B, 2>,
    sin: Tensor<B, 2>,
    n_heads: usize,
    head_size: usize,
) -> Tensor<B, 2> {
    let half = head_size / 2;
    let total = n_heads * head_size;

    let x = x.reshape([n_heads, half, 2]);
    let x_r: Tensor<B, 2> = x.clone().slice([0..n_heads, 0..half, 0..1]).squeeze();
    let x_i: Tensor<B, 2> = x.slice([0..n_heads, 0..half, 1..2]).squeeze();

    let cos = cos.reshape([1, half]).repeat_dim(0, n_heads);
    let sin = sin.reshape([1, half]).repeat_dim(0, n_heads);

    let out_r = x_r.clone() * cos.clone() - x_i.clone() * sin.clone();
    let out_i = x_r * sin + x_i * cos;

    let out: Tensor<B, 3> = Tensor::stack(vec![out_r, out_i], 2);
    out.reshape([1, total])
}

/// Apply RoPE for batched attention: x shape (batch, heads, seq, hd).
pub fn apply_rope_batch<B: Backend>(
    x: Tensor<B, 4>,
    cos: Tensor<B, 2>, // (seq, half)
    sin: Tensor<B, 2>,
) -> Tensor<B, 4> {
    let [batch, heads, seq, hd] = x.dims();
    let half = hd / 2;

    let x = x.reshape([batch, heads, seq, half, 2]);
    let x_r: Tensor<B, 4> = x
        .clone()
        .slice([0..batch, 0..heads, 0..seq, 0..half, 0..1])
        .squeeze();
    let x_i: Tensor<B, 4> = x
        .slice([0..batch, 0..heads, 0..seq, 0..half, 1..2])
        .squeeze();

    let cos = cos.reshape([1, 1, seq, half]);
    let sin = sin.reshape([1, 1, seq, half]);

    let out_r = x_r.clone() * cos.clone() - x_i.clone() * sin.clone();
    let out_i = x_r * sin + x_i * cos;

    let out: Tensor<B, 5> = Tensor::stack(vec![out_r, out_i], 4);
    out.reshape([batch, heads, seq, hd])
}

/// Repeat KV heads to match query heads for grouped-query attention.
pub fn repeat_kv<B: Backend>(x: Tensor<B, 4>, n_heads: usize, n_kv_heads: usize) -> Tensor<B, 4> {
    if n_heads == n_kv_heads {
        return x;
    }
    let rep = n_heads / n_kv_heads;
    let [b, _nkv, seq, hd] = x.dims();
    let x = x.reshape([b, n_kv_heads, 1, seq, hd]);
    let x = x.repeat_dim(2, rep);
    x.reshape([b, n_heads, seq, hd])
}
