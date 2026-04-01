use burn::nn;
use burn::prelude::*;

/// FeedForward network with SwiGLU activation.
#[derive(Module, Debug)]
pub struct FeedForward<B: Backend> {
    pub w1: nn::Linear<B>,
    pub w2: nn::Linear<B>,
    pub w3: nn::Linear<B>,
}

impl<B: Backend> FeedForward<B> {
    pub fn new(dim: usize, hidden_dim: usize, device: &B::Device) -> Self {
        Self {
            w1: nn::LinearConfig::new(dim, hidden_dim)
                .with_bias(false)
                .init(device),
            w2: nn::LinearConfig::new(hidden_dim, dim)
                .with_bias(false)
                .init(device),
            w3: nn::LinearConfig::new(dim, hidden_dim)
                .with_bias(false)
                .init(device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let gate = burn::tensor::activation::silu(self.w1.forward(x.clone()));
        let up = self.w3.forward(x);
        self.w2.forward(gate * up)
    }
}
