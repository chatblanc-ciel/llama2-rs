pub mod attention;
pub mod ffn;
pub mod rope;

use burn::nn;
use burn::prelude::*;

use crate::config::ModelConfig;
pub use attention::Attention;
pub use ffn::FeedForward;
pub use rope::{apply_rope, apply_rope_batch, precompute_freqs, repeat_kv};

// --- TransformerBlock ---

#[derive(Module, Debug)]
pub struct TransformerBlock<B: Backend> {
    pub attention: Attention<B>,
    pub feed_forward: FeedForward<B>,
    pub attention_norm: nn::RmsNorm<B>,
    pub ffn_norm: nn::RmsNorm<B>,
}

impl<B: Backend> TransformerBlock<B> {
    pub fn new(
        dim: usize,
        hidden_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        device: &B::Device,
    ) -> Self {
        Self {
            attention: Attention::new(dim, n_heads, n_kv_heads, device),
            feed_forward: FeedForward::new(dim, hidden_dim, device),
            attention_norm: nn::RmsNormConfig::new(dim).init(device),
            ffn_norm: nn::RmsNormConfig::new(dim).init(device),
        }
    }
}

// --- Transformer ---

#[derive(Module, Debug)]
pub struct Transformer<B: Backend> {
    pub tok_embeddings: nn::Embedding<B>,
    pub layers: Vec<TransformerBlock<B>>,
    pub norm: nn::RmsNorm<B>,
    pub output: nn::Linear<B>,
    pub freqs_cos: Tensor<B, 2>,
    pub freqs_sin: Tensor<B, 2>,
    pub dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
}

/// KV cache for autoregressive inference (not part of the Module)
pub struct KvCache<B: Backend> {
    pub keys: Vec<Option<Tensor<B, 4>>>,
    pub values: Vec<Option<Tensor<B, 4>>>,
}

impl<B: Backend> KvCache<B> {
    pub fn new(n_layers: usize) -> Self {
        Self {
            keys: (0..n_layers).map(|_| None).collect(),
            values: (0..n_layers).map(|_| None).collect(),
        }
    }

    pub fn clear(&mut self) {
        for k in &mut self.keys {
            *k = None;
        }
        for v in &mut self.values {
            *v = None;
        }
    }
}

impl<B: Backend> Transformer<B> {
    pub fn new_random(config: &ModelConfig, device: &B::Device) -> Self {
        let layers = (0..config.n_layers)
            .map(|_| {
                TransformerBlock::new(
                    config.dim,
                    config.hidden_dim,
                    config.n_heads,
                    config.n_kv_heads,
                    device,
                )
            })
            .collect();
        let (freqs_cos, freqs_sin) =
            precompute_freqs::<B>(config.seq_len, config.head_size(), device);
        Self {
            tok_embeddings: nn::EmbeddingConfig::new(config.vocab_size, config.dim).init(device),
            layers,
            norm: nn::RmsNormConfig::new(config.dim).init(device),
            output: nn::LinearConfig::new(config.dim, config.vocab_size)
                .with_bias(false)
                .init(device),
            freqs_cos,
            freqs_sin,
            dim: config.dim,
            n_heads: config.n_heads,
            n_kv_heads: config.n_kv_heads,
            vocab_size: config.vocab_size,
            seq_len: config.seq_len,
        }
    }

    /// Training forward: full sequence. Returns logits (batch, seq_len, vocab_size).
    pub fn forward_train(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [batch, seq] = tokens.dims();
        let dim = self.dim;
        let nh = self.n_heads;
        let nkv = self.n_kv_heads;
        let hd = dim / nh;
        let half = hd / 2;

        let mut h = self.tok_embeddings.forward(tokens);

        let fc = self.freqs_cos.clone().slice([0..seq, 0..half]);
        let fs = self.freqs_sin.clone().slice([0..seq, 0..half]);

        let device = &h.device();
        // Causal mask: -inf in upper strict triangle, 0 elsewhere.
        // Note: ones().triu(1) * NEG_INFINITY produces NaN in the lower triangle
        // because 0.0 * -inf = NaN in IEEE 754. Instead, fill with -inf first,
        // then triu(1) zeros out the lower triangle + diagonal by replacement.
        let mask = (Tensor::<B, 2>::zeros([seq, seq], device) - f32::INFINITY).triu(1);
        let mask = mask.reshape([1, 1, seq, seq]);

        for layer in &self.layers {
            let xn = layer.attention_norm.forward(h.clone());

            let q = layer.attention.wq.forward(xn.clone());
            let k = layer.attention.wk.forward(xn.clone());
            let v = layer.attention.wv.forward(xn);

            let q = q.reshape([batch, seq, nh, hd]).swap_dims(1, 2);
            let k = k.reshape([batch, seq, nkv, hd]).swap_dims(1, 2);
            let v = v.reshape([batch, seq, nkv, hd]).swap_dims(1, 2);

            let q = apply_rope_batch(q, fc.clone(), fs.clone());
            let k = apply_rope_batch(k, fc.clone(), fs.clone());

            let k = repeat_kv(k, nh, nkv);
            let v = repeat_kv(v, nh, nkv);

            let scale = (hd as f32).sqrt();
            let scores = q.matmul(k.transpose()) / scale;
            let scores = scores + mask.clone();
            let weights = burn::tensor::activation::softmax(scores, 3);
            let att_out = weights.matmul(v);

            let att_out = att_out.swap_dims(1, 2).reshape([batch, seq, dim]);
            let att_out = layer.attention.wo.forward(att_out);
            h = h + att_out;

            let xn = layer.ffn_norm.forward(h.clone());
            let gate = burn::tensor::activation::silu(layer.feed_forward.w1.forward(xn.clone()));
            let up = layer.feed_forward.w3.forward(xn);
            let ffn_out = layer.feed_forward.w2.forward(gate * up);
            h = h + ffn_out;
        }

        let h = self.norm.forward(h);
        self.output.forward(h)
    }

    /// Single-token forward for inference. Returns logits (1, vocab_size).
    pub fn forward_inference(
        &self,
        token: u32,
        pos: usize,
        cache: &mut KvCache<B>,
    ) -> Tensor<B, 2> {
        let device = &self.freqs_cos.device();
        let hd = self.dim / self.n_heads;
        let half = hd / 2;

        let token_tensor =
            Tensor::<B, 2, Int>::from_ints(TensorData::new(vec![token as i64], [1, 1]), device);
        let h3 = self.tok_embeddings.forward(token_tensor);
        let mut h: Tensor<B, 2> = h3.reshape([1, self.dim]);

        let fc = self.freqs_cos.clone().slice([pos..pos + 1, 0..half]);
        let fs = self.freqs_sin.clone().slice([pos..pos + 1, 0..half]);

        for (l, layer) in self.layers.iter().enumerate() {
            let xn = layer.attention_norm.forward(h.clone());
            let att_out = layer.attention.forward_inf(
                xn,
                pos,
                fc.clone(),
                fs.clone(),
                &mut cache.keys[l],
                &mut cache.values[l],
            );
            h = h + att_out;

            let xn = layer.ffn_norm.forward(h.clone());
            let ffn_out = layer.feed_forward.forward(xn);
            h = h + ffn_out;
        }

        let h = self.norm.forward(h);
        self.output.forward(h)
    }
}
