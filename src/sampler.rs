use burn::prelude::*;

pub struct Sampler {
    pub temperature: f32,
    pub topp: f32,
    rng: u64,
    prob_buf: Vec<(f32, usize)>,
}

impl Sampler {
    pub fn new(vocab_size: usize, temperature: f32, topp: f32, rng_seed: u64) -> Self {
        Self {
            temperature,
            topp,
            rng: rng_seed,
            prob_buf: vec![(0.0, 0); vocab_size],
        }
    }

    fn random_f32(&mut self) -> f32 {
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        let r = (self.rng.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32;
        (r >> 8) as f32 / 16777216.0
    }

    /// Sample from a logits tensor of shape (vocab_size,).
    /// The tensor is moved to CPU, converted to f32 Vec, and sampled.
    pub fn sample<B: Backend>(&mut self, logits: Tensor<B, 1>) -> u32 {
        let mut probs: Vec<f32> = logits.to_data().to_vec().unwrap();
        let n = probs.len();

        if self.temperature == 0.0 {
            return probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0 as u32;
        }

        // apply temperature
        probs.iter_mut().for_each(|v| *v /= self.temperature);

        // softmax
        let max = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        probs.iter_mut().for_each(|v| *v = (*v - max).exp());
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|v| *v /= sum);

        let coin = self.random_f32();

        if self.topp <= 0.0 || self.topp >= 1.0 {
            let mut cdf = 0.0;
            for (i, &p) in probs.iter().enumerate() {
                cdf += p;
                if coin < cdf {
                    return i as u32;
                }
            }
            return (n - 1) as u32;
        }

        // top-p sampling
        let cutoff = (1.0 - self.topp) / (n as f32 - 1.0);
        let mut n0 = 0;
        for (i, &p) in probs.iter().enumerate() {
            if p >= cutoff {
                self.prob_buf[n0] = (p, i);
                n0 += 1;
            }
        }
        self.prob_buf[..n0].sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut cum = 0.0f32;
        let mut last = n0 - 1;
        for i in 0..n0 {
            cum += self.prob_buf[i].0;
            if cum > self.topp {
                last = i;
                break;
            }
        }
        let r = coin * cum;
        let mut cdf = 0.0f32;
        for i in 0..=last {
            cdf += self.prob_buf[i].0;
            if r < cdf {
                return self.prob_buf[i].1 as u32;
            }
        }
        self.prob_buf[last].1 as u32
    }
}
