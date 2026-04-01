#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
}

impl ModelConfig {
    /// Parse the 28-byte header from a .bin checkpoint.
    /// Returns (config, shared_weights).
    pub fn from_bytes(b: &[u8]) -> (Self, bool) {
        let i = |off: usize| i32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        let vs = i(20);
        (
            Self {
                dim: i(0) as usize,
                hidden_dim: i(4) as usize,
                n_layers: i(8) as usize,
                n_heads: i(12) as usize,
                n_kv_heads: i(16) as usize,
                vocab_size: vs.unsigned_abs() as usize,
                seq_len: i(24) as usize,
            },
            vs > 0,
        )
    }

    pub fn kv_dim(&self) -> usize {
        self.dim * self.n_kv_heads / self.n_heads
    }

    pub fn head_size(&self) -> usize {
        self.dim / self.n_heads
    }

    /// Compute hidden_dim from dim using the model.py convention:
    /// hidden_dim = round_up(2/3 * 4 * dim, multiple_of)
    pub fn compute_hidden_dim(dim: usize, multiple_of: usize) -> usize {
        let hd = 4 * dim;
        let hd = 2 * hd / 3;
        ((hd + multiple_of - 1) / multiple_of) * multiple_of
    }
}
