use burn::module::ParamId;
use burn::prelude::*;

/// Muon optimizer state for a single parameter.
struct MuonState<B: Backend> {
    momentum: Tensor<B, 2>,
}

/// Muon optimizer: MomentUm Orthogonalized by Newton-schulz.
/// For 2D weight matrices, applies Nesterov momentum + Newton-Schulz orthogonalization.
/// For 1D parameters (norms, biases), falls back to simple momentum SGD.
pub struct MuonOptimizer<B: Backend> {
    states_2d: std::collections::HashMap<ParamId, MuonState<B>>,
    states_1d: std::collections::HashMap<ParamId, Tensor<B, 1>>,
    pub mu: f32,         // momentum coefficient (default 0.95)
    pub ns_steps: usize, // Newton-Schulz iterations (default 5)
}

impl<B: Backend> MuonOptimizer<B> {
    pub fn new(mu: f32, ns_steps: usize) -> Self {
        Self {
            states_2d: std::collections::HashMap::new(),
            states_1d: std::collections::HashMap::new(),
            mu,
            ns_steps,
        }
    }

    /// Apply Muon update to a 2D parameter (weight matrix).
    /// Returns updated weight tensor.
    pub fn step_2d(
        &mut self,
        param_id: ParamId,
        weight: Tensor<B, 2>,
        grad: Tensor<B, 2>,
        lr: f32,
    ) -> Tensor<B, 2> {
        let mu = self.mu;

        // Update momentum: m = mu * m + grad
        let m = match self.states_2d.remove(&param_id) {
            Some(state) => state.momentum * mu + grad.clone(),
            None => grad.clone(),
        };

        // Nesterov lookahead: u = mu * m + grad
        let u = m.clone() * mu + grad;

        // Newton-Schulz orthogonalization
        let u_orth = newton_schulz(u, self.ns_steps);

        self.states_2d.insert(param_id, MuonState { momentum: m });

        // Update: w = w - lr * u_orth
        weight - u_orth * lr
    }

    /// Apply simple momentum SGD to a 1D parameter (norm weights etc).
    pub fn step_1d(
        &mut self,
        param_id: ParamId,
        weight: Tensor<B, 1>,
        grad: Tensor<B, 1>,
        lr: f32,
    ) -> Tensor<B, 1> {
        let mu = self.mu;
        let m = match self.states_1d.remove(&param_id) {
            Some(prev) => prev * mu + grad,
            None => grad,
        };
        self.states_1d.insert(param_id, m.clone());
        weight - m * lr
    }
}

/// Newton-Schulz orthogonalization.
/// Approximates the nearest orthogonal matrix to the input.
///
/// Algorithm:
///   X = u / ||u||_F
///   for _ in 0..steps:
///     X = 1.5 * X - 0.5 * X @ X^T @ X
fn newton_schulz<B: Backend>(u: Tensor<B, 2>, steps: usize) -> Tensor<B, 2> {
    let [rows, cols] = u.dims();
    let (u, transposed) = if rows < cols {
        (u.transpose(), true)
    } else {
        (u, false)
    };

    // Normalize by Frobenius norm
    let norm_val: f32 = u.clone().powf_scalar(2.0).sum().into_scalar().elem();
    let mut x = u / norm_val.sqrt();

    // Newton-Schulz iterations
    for _ in 0..steps {
        let xxt = x.clone().matmul(x.clone().transpose());
        let xxtx = xxt.matmul(x.clone());
        x = x * 1.5 - xxtx * 0.5;
    }

    if transposed { x.transpose() } else { x }
}
