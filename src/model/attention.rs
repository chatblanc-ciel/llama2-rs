use burn::nn;
use burn::prelude::*;

use super::rope::{apply_rope, repeat_kv};

#[derive(Module, Debug)]
pub struct Attention<B: Backend> {
    pub wq: nn::Linear<B>,
    pub wk: nn::Linear<B>,
    pub wv: nn::Linear<B>,
    pub wo: nn::Linear<B>,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl<B: Backend> Attention<B> {
    pub fn new(dim: usize, n_heads: usize, n_kv_heads: usize, device: &B::Device) -> Self {
        let head_dim = dim / n_heads;
        let kv_dim = head_dim * n_kv_heads;
        Self {
            wq: nn::LinearConfig::new(dim, dim)
                .with_bias(false)
                .init(device),
            wk: nn::LinearConfig::new(dim, kv_dim)
                .with_bias(false)
                .init(device),
            wv: nn::LinearConfig::new(dim, kv_dim)
                .with_bias(false)
                .init(device),
            wo: nn::LinearConfig::new(dim, dim)
                .with_bias(false)
                .init(device),
            n_heads,
            n_kv_heads,
            head_dim,
        }
    }

    /// Forward for single-token inference with KV cache.
    /// x: (1, dim), returns (1, dim)
    pub fn forward_inf(
        &self,
        x: Tensor<B, 2>,
        pos: usize,
        freqs_cos: Tensor<B, 2>,
        freqs_sin: Tensor<B, 2>,
        k_cache: &mut Option<Tensor<B, 4>>,
        v_cache: &mut Option<Tensor<B, 4>>,
    ) -> Tensor<B, 2> {
        let hd = self.head_dim;
        let nh = self.n_heads;
        let nkv = self.n_kv_heads;

        let q = self.wq.forward(x.clone());
        let k = self.wk.forward(x.clone());
        let v = self.wv.forward(x);

        let q = apply_rope(q, freqs_cos.clone(), freqs_sin.clone(), nh, hd);
        let k = apply_rope(k, freqs_cos, freqs_sin, nkv, hd);

        let q = q.reshape([1, nh, 1, hd]);
        let k_new = k.reshape([1, nkv, 1, hd]);
        let v_new = v.reshape([1, nkv, 1, hd]);

        let k_all = match k_cache.take() {
            Some(prev) => Tensor::cat(vec![prev, k_new], 2),
            None => k_new,
        };
        let v_all = match v_cache.take() {
            Some(prev) => Tensor::cat(vec![prev, v_new], 2),
            None => v_new,
        };
        *k_cache = Some(k_all.clone());
        *v_cache = Some(v_all.clone());

        let _seq_len = pos + 1;

        let k_all = repeat_kv(k_all, nh, nkv);
        let v_all = repeat_kv(v_all, nh, nkv);

        let scale = (hd as f32).sqrt();
        let scores = q.matmul(k_all.transpose()) / scale;
        let weights = burn::tensor::activation::softmax(scores, 3);
        let out = weights.matmul(v_all);

        let out = out.reshape([1, nh * hd]);
        self.wo.forward(out)
    }
}
