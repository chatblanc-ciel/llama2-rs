// Llama 2 inference in Rust
// Uses memmap2 (zero-copy weights), rayon (parallel matmul), clap (CLI)

use clap::Parser;
use memmap2::Mmap;
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{self, Write};
use std::time::Instant;

// --- helpers ---

fn read_i32(d: &[u8], p: &mut usize) -> i32 {
    let v = i32::from_le_bytes(d[*p..*p + 4].try_into().unwrap());
    *p += 4;
    v
}
fn read_f32(d: &[u8], p: &mut usize) -> f32 {
    let v = f32::from_le_bytes(d[*p..*p + 4].try_into().unwrap());
    *p += 4;
    v
}
fn bytes_to_f32s(b: &[u8]) -> &[f32] {
    assert!(b.len() % 4 == 0 && b.as_ptr() as usize % 4 == 0);
    // SAFETY: alignment checked, f32 has no invalid bit patterns
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
}

// --- transformer model ---

struct Config {
    dim: usize,
    hidden_dim: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    vocab_size: usize,
    seq_len: usize,
}

impl Config {
    fn from_bytes(b: &[u8]) -> (Self, bool) {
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
    fn kv_dim(&self) -> usize {
        self.dim * self.n_kv_heads / self.n_heads
    }
    fn head_size(&self) -> usize {
        self.dim / self.n_heads
    }
}

/// Zero-copy weight slices borrowed from mmap
struct Weights<'a> {
    token_embedding_table: &'a [f32],
    rms_att_weight: &'a [f32],
    wq: &'a [f32],
    wk: &'a [f32],
    wv: &'a [f32],
    wo: &'a [f32],
    rms_ffn_weight: &'a [f32],
    w1: &'a [f32],
    w2: &'a [f32],
    w3: &'a [f32],
    rms_final_weight: &'a [f32],
    wcls: &'a [f32],
}

impl<'a> Weights<'a> {
    fn from_data(data: &'a [f32], c: &Config, shared: bool) -> Self {
        let (dim, kv, hd, hs, nl, vs) = (
            c.dim,
            c.kv_dim(),
            c.hidden_dim,
            c.head_size(),
            c.n_layers,
            c.vocab_size,
        );
        let (token_embedding_table, r) = data.split_at(vs * dim);
        let (rms_att_weight, r) = r.split_at(nl * dim);
        let (wq, r) = r.split_at(nl * dim * dim);
        let (wk, r) = r.split_at(nl * dim * kv);
        let (wv, r) = r.split_at(nl * dim * kv);
        let (wo, r) = r.split_at(nl * dim * dim);
        let (rms_ffn_weight, r) = r.split_at(nl * dim);
        let (w1, r) = r.split_at(nl * dim * hd);
        let (w2, r) = r.split_at(nl * hd * dim);
        let (w3, r) = r.split_at(nl * dim * hd);
        let (rms_final_weight, r) = r.split_at(dim);
        let r = &r[c.seq_len * hs..]; // skip freq_cis_real + freq_cis_imag
        let wcls = if shared {
            token_embedding_table
        } else {
            &r[..vs * dim]
        };
        Self {
            token_embedding_table,
            rms_att_weight,
            wq,
            wk,
            wv,
            wo,
            rms_ffn_weight,
            w1,
            w2,
            w3,
            rms_final_weight,
            wcls,
        }
    }
}

struct RunState {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    logits: Vec<f32>,
    key_cache: Vec<f32>,
    value_cache: Vec<f32>,
}

impl RunState {
    fn new(c: &Config) -> Self {
        let kv = c.kv_dim();
        Self {
            x: vec![0.0; c.dim],
            xb: vec![0.0; c.dim],
            xb2: vec![0.0; c.dim],
            hb: vec![0.0; c.hidden_dim],
            hb2: vec![0.0; c.hidden_dim],
            q: vec![0.0; c.dim],
            k: vec![0.0; kv],
            v: vec![0.0; kv],
            att: vec![0.0; c.n_heads * c.seq_len],
            logits: vec![0.0; c.vocab_size],
            key_cache: vec![0.0; c.n_layers * c.seq_len * kv],
            value_cache: vec![0.0; c.n_layers * c.seq_len * kv],
        }
    }
}

struct Transformer<'a> {
    config: Config,
    weights: Weights<'a>,
    state: RunState,
}

// --- neural net blocks ---

fn rmsnorm(o: &mut [f32], x: &[f32], w: &[f32]) {
    let ss = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-5).sqrt();
    o.iter_mut()
        .zip(x.iter().zip(w.iter()))
        .for_each(|(o, (x, w))| *o = w * (ss * x));
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|v| *v = (*v - max).exp());
    let sum: f32 = x.iter().sum();
    x.iter_mut().for_each(|v| *v /= sum);
}

fn matmul(xout: &mut [f32], x: &[f32], w: &[f32], n: usize, d: usize) {
    xout[..d].par_iter_mut().enumerate().for_each(|(i, out)| {
        *out = w[i * n..(i + 1) * n]
            .iter()
            .zip(x[..n].iter())
            .map(|(a, b)| a * b)
            .sum();
    });
}

// --- forward pass ---

impl<'a> Transformer<'a> {
    fn forward(&mut self, token: usize, pos: usize) {
        let dim = self.config.dim;
        let kv_dim = self.config.kv_dim();
        let kv_mul = self.config.n_heads / self.config.n_kv_heads;
        let hidden_dim = self.config.hidden_dim;
        let head_size = self.config.head_size();
        let seq_len = self.config.seq_len;
        let n_heads = self.config.n_heads;
        let n_layers = self.config.n_layers;
        let vocab_size = self.config.vocab_size;

        // token embedding
        self.state
            .x
            .copy_from_slice(&self.weights.token_embedding_table[token * dim..(token + 1) * dim]);

        for l in 0..n_layers {
            // extract per-layer weight slices (these are Copy &'a [f32])
            let rms_att_w = &self.weights.rms_att_weight[l * dim..(l + 1) * dim];
            let wq = &self.weights.wq[l * dim * dim..(l + 1) * dim * dim];
            let wk = &self.weights.wk[l * dim * kv_dim..(l + 1) * dim * kv_dim];
            let wv = &self.weights.wv[l * dim * kv_dim..(l + 1) * dim * kv_dim];
            let wo = &self.weights.wo[l * dim * dim..(l + 1) * dim * dim];
            let rms_ffn_w = &self.weights.rms_ffn_weight[l * dim..(l + 1) * dim];
            let w1 = &self.weights.w1[l * dim * hidden_dim..(l + 1) * dim * hidden_dim];
            let w2 = &self.weights.w2[l * hidden_dim * dim..(l + 1) * hidden_dim * dim];
            let w3 = &self.weights.w3[l * dim * hidden_dim..(l + 1) * dim * hidden_dim];

            // attention rmsnorm
            rmsnorm(&mut self.state.xb, &self.state.x, rms_att_w);

            // qkv matmuls
            matmul(&mut self.state.q, &self.state.xb, wq, dim, dim);
            matmul(&mut self.state.k, &self.state.xb, wk, dim, kv_dim);
            matmul(&mut self.state.v, &self.state.xb, wv, dim, kv_dim);

            // RoPE positional encoding
            for i in (0..dim).step_by(2) {
                let freq = 1.0 / 10000f32.powf((i % head_size) as f32 / head_size as f32);
                let val = pos as f32 * freq;
                let (fci, fcr) = val.sin_cos();
                let (v0, v1) = (self.state.q[i], self.state.q[i + 1]);
                self.state.q[i] = v0 * fcr - v1 * fci;
                self.state.q[i + 1] = v0 * fci + v1 * fcr;
                if i < kv_dim {
                    let (v0, v1) = (self.state.k[i], self.state.k[i + 1]);
                    self.state.k[i] = v0 * fcr - v1 * fci;
                    self.state.k[i + 1] = v0 * fci + v1 * fcr;
                }
            }

            // cache kv
            let loff = l * seq_len * kv_dim;
            let co = loff + pos * kv_dim;
            self.state.key_cache[co..co + kv_dim].copy_from_slice(&self.state.k[..kv_dim]);
            self.state.value_cache[co..co + kv_dim].copy_from_slice(&self.state.v[..kv_dim]);

            // multihead attention
            for h in 0..n_heads {
                let (qo, ao, xo) = (h * head_size, h * seq_len, h * head_size);
                for t in 0..=pos {
                    let ko = loff + t * kv_dim + (h / kv_mul) * head_size;
                    let score: f32 = (0..head_size)
                        .map(|i| self.state.q[qo + i] * self.state.key_cache[ko + i])
                        .sum();
                    self.state.att[ao + t] = score / (head_size as f32).sqrt();
                }
                softmax(&mut self.state.att[ao..ao + pos + 1]);
                self.state.xb[xo..xo + head_size].fill(0.0);
                for t in 0..=pos {
                    let vo = loff + t * kv_dim + (h / kv_mul) * head_size;
                    let a = self.state.att[ao + t];
                    for i in 0..head_size {
                        self.state.xb[xo + i] += a * self.state.value_cache[vo + i];
                    }
                }
            }

            // attention output + residual
            matmul(&mut self.state.xb2, &self.state.xb, wo, dim, dim);
            for i in 0..dim {
                self.state.x[i] += self.state.xb2[i];
            }

            // ffn rmsnorm
            rmsnorm(&mut self.state.xb, &self.state.x, rms_ffn_w);

            // ffn: w2(silu(w1(x)) * w3(x))
            matmul(&mut self.state.hb, &self.state.xb, w1, dim, hidden_dim);
            matmul(&mut self.state.hb2, &self.state.xb, w3, dim, hidden_dim);
            self.state
                .hb
                .iter_mut()
                .zip(self.state.hb2.iter())
                .for_each(|(h, h2)| {
                    *h = (*h / (1.0 + (-*h).exp())) * h2; // silu * gate
                });
            matmul(&mut self.state.xb, &self.state.hb, w2, hidden_dim, dim);
            for i in 0..dim {
                self.state.x[i] += self.state.xb[i];
            }
        }

        // final rmsnorm (in-place)
        let rms_w = self.weights.rms_final_weight;
        let ss = 1.0 / (self.state.x.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-5).sqrt();
        for j in 0..dim {
            self.state.x[j] = rms_w[j] * (ss * self.state.x[j]);
        }

        // classifier into logits
        let wcls = self.weights.wcls;
        matmul(&mut self.state.logits, &self.state.x, wcls, dim, vocab_size);
    }
}

// --- BPE tokenizer ---

struct Tokenizer {
    vocab: Vec<String>,
    vocab_scores: Vec<f32>,
    sorted: Option<Vec<(String, usize)>>,
}

impl Tokenizer {
    fn build(path: &str, vocab_size: usize) -> Self {
        let data = fs::read(path).unwrap_or_else(|_| {
            eprintln!("couldn't load {path}");
            std::process::exit(1);
        });
        let mut p = 0;
        let _max_token_length = read_i32(&data, &mut p);
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut vocab_scores = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            vocab_scores.push(read_f32(&data, &mut p));
            let len = read_i32(&data, &mut p) as usize;
            vocab.push(String::from_utf8_lossy(&data[p..p + len]).into_owned());
            p += len;
        }
        Self {
            vocab,
            vocab_scores,
            sorted: None,
        }
    }

    fn lookup(&self, s: &str) -> Option<usize> {
        let sv = self.sorted.as_ref()?;
        sv.binary_search_by(|(vs, _)| vs.as_str().cmp(s))
            .ok()
            .map(|i| sv[i].1)
    }

    fn encode(&mut self, text: &str, bos: bool, eos: bool) -> Vec<usize> {
        if self.sorted.is_none() {
            let mut sv: Vec<_> = self.vocab.iter().cloned().zip(0..).collect();
            sv.sort_by(|a, b| a.0.cmp(&b.0));
            self.sorted = Some(sv);
        }
        let mut tokens = Vec::new();
        if bos {
            tokens.push(1);
        }
        if !text.is_empty() {
            tokens.push(self.lookup(" ").expect("space token not in vocab"));
        }
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if let Some(id) = self.lookup(s) {
                tokens.push(id);
            } else {
                for &b in s.as_bytes() {
                    tokens.push(b as usize + 3);
                }
            }
        }
        // BPE merge loop
        let mut merge_buf = String::new();
        loop {
            let mut best = (f32::NEG_INFINITY, 0usize, usize::MAX);
            for i in 0..tokens.len().saturating_sub(1) {
                merge_buf.clear();
                merge_buf.push_str(&self.vocab[tokens[i]]);
                merge_buf.push_str(&self.vocab[tokens[i + 1]]);
                if let Some(id) = self.lookup(&merge_buf) {
                    if self.vocab_scores[id] > best.0 {
                        best = (self.vocab_scores[id], id, i);
                    }
                }
            }
            if best.2 == usize::MAX {
                break;
            }
            tokens[best.2] = best.1;
            tokens.remove(best.2 + 1);
        }
        if eos {
            tokens.push(2);
        }
        tokens
    }

    fn decode(&self, prev: usize, token: usize) -> Vec<u8> {
        let piece = self.vocab[token].as_bytes();
        let piece = if prev == 1 && piece.first() == Some(&b' ') {
            &piece[1..]
        } else {
            piece
        };
        if piece.len() == 6 && piece.starts_with(b"<0x") && piece[5] == b'>' {
            if let Ok(s) = std::str::from_utf8(&piece[3..5]) {
                if let Ok(b) = u8::from_str_radix(s, 16) {
                    return vec![b];
                }
            }
        }
        piece.to_vec()
    }
}

fn safe_print(piece: &[u8]) {
    if piece.len() == 1 && !piece[0].is_ascii_graphic() && !piece[0].is_ascii_whitespace() {
        return;
    }
    let _ = io::stdout().write_all(piece);
}

// --- sampler ---

struct Sampler {
    vocab_size: usize,
    temperature: f32,
    topp: f32,
    rng: u64,
    prob_buf: Vec<(f32, usize)>,
}

impl Sampler {
    fn new(vocab_size: usize, temperature: f32, topp: f32, rng_seed: u64) -> Self {
        Self {
            vocab_size,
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

    fn sample(&mut self, logits: &mut [f32]) -> usize {
        if self.temperature == 0.0 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
        }
        logits.iter_mut().for_each(|v| *v /= self.temperature);
        softmax(logits);
        let coin = self.random_f32();
        if self.topp <= 0.0 || self.topp >= 1.0 {
            let mut cdf = 0.0;
            for (i, &p) in logits.iter().enumerate() {
                cdf += p;
                if coin < cdf {
                    return i;
                }
            }
            return logits.len() - 1;
        }
        // top-p (nucleus) sampling
        let cutoff = (1.0 - self.topp) / (self.vocab_size as f32 - 1.0);
        let mut n0 = 0;
        for (i, &p) in logits.iter().enumerate() {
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
                return self.prob_buf[i].1;
            }
        }
        self.prob_buf[last].1
    }
}

// --- generation ---

fn generate(
    t: &mut Transformer,
    tok: &mut Tokenizer,
    sam: &mut Sampler,
    prompt: &str,
    steps: usize,
) {
    let tokens = tok.encode(prompt, true, false);
    assert!(!tokens.is_empty(), "expected at least 1 prompt token");
    let mut start: Option<Instant> = None;
    let mut token = tokens[0];
    let mut pos = 0;
    while pos < steps {
        t.forward(token, pos);
        let next = if pos < tokens.len() - 1 {
            tokens[pos + 1]
        } else {
            sam.sample(&mut t.state.logits)
        };
        pos += 1;
        if next == 1 {
            break;
        }
        safe_print(&tok.decode(token, next));
        let _ = io::stdout().flush();
        token = next;
        if start.is_none() {
            start = Some(Instant::now());
        }
    }
    println!();
    if pos > 1 {
        if let Some(s) = start {
            eprintln!(
                "achieved tok/s: {:.2}",
                (pos - 1) as f64 / s.elapsed().as_secs_f64()
            );
        }
    }
}

fn read_stdin(guide: &str) -> String {
    print!("{guide}");
    let _ = io::stdout().flush();
    let mut buf = String::new();
    let _ = io::stdin().read_line(&mut buf);
    buf.trim_end().to_string()
}

fn chat(
    t: &mut Transformer,
    tok: &mut Tokenizer,
    sam: &mut Sampler,
    cli_user: Option<&str>,
    cli_sys: Option<&str>,
    steps: usize,
) {
    let mut sys_prompt = String::new();
    let mut prompt_tokens: Vec<usize> = Vec::new();
    let mut user_idx = 0;
    let mut user_turn = true;
    let mut next: usize = 0;
    let mut token: usize;
    let mut pos = 0;
    while pos < steps {
        if user_turn {
            if pos == 0 {
                sys_prompt = cli_sys
                    .map(String::from)
                    .unwrap_or_else(|| read_stdin("Enter system prompt (optional): "));
            }
            let user_prompt = if pos == 0 && cli_user.is_some() {
                cli_user.unwrap().to_string()
            } else {
                read_stdin("User: ")
            };
            let rendered = if pos == 0 && !sys_prompt.is_empty() {
                format!("[INST] <<SYS>>\n{sys_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]")
            } else {
                format!("[INST] {user_prompt} [/INST]")
            };
            prompt_tokens = tok.encode(&rendered, true, false);
            user_idx = 0;
            user_turn = false;
            print!("Assistant: ");
            let _ = io::stdout().flush();
        }
        if user_idx < prompt_tokens.len() {
            token = prompt_tokens[user_idx];
            user_idx += 1;
        } else {
            token = next;
        }
        if token == 2 {
            user_turn = true;
        }
        t.forward(token, pos);
        next = sam.sample(&mut t.state.logits);
        pos += 1;
        if user_idx >= prompt_tokens.len() && next != 2 {
            safe_print(&tok.decode(token, next));
            let _ = io::stdout().flush();
        }
        if next == 2 {
            println!();
        }
    }
    println!();
}

// --- CLI ---

#[derive(Parser)]
#[command(about = "Llama 2 inference in Rust")]
struct Args {
    /// Model checkpoint (.bin)
    checkpoint: String,
    /// Temperature (0=greedy)
    #[arg(short = 't', default_value_t = 1.0)]
    temperature: f32,
    /// Top-p nucleus sampling
    #[arg(short = 'p', default_value_t = 0.9)]
    topp: f32,
    /// Random seed (0=time-based)
    #[arg(short = 's', default_value_t = 0)]
    seed: u64,
    /// Steps to run (0=max)
    #[arg(short = 'n', default_value_t = 256)]
    steps: i64,
    /// Input prompt
    #[arg(short = 'i')]
    prompt: Option<String>,
    /// Tokenizer file
    #[arg(short = 'z', default_value = "tokenizer.bin")]
    tokenizer: String,
    /// Mode: generate|chat
    #[arg(short = 'm', default_value = "generate")]
    mode: String,
    /// System prompt (chat mode)
    #[arg(short = 'y')]
    system: Option<String>,
}

fn main() {
    let args = Args::parse();

    // mmap checkpoint
    let file = File::open(&args.checkpoint).expect("couldn't open checkpoint");
    // SAFETY: file is not modified while mapped
    let mmap = unsafe { Mmap::map(&file) }.expect("mmap failed");
    let (config, shared) = Config::from_bytes(&mmap);
    let weight_data = bytes_to_f32s(&mmap[28..]);
    let weights = Weights::from_data(weight_data, &config, shared);
    let state = RunState::new(&config);

    let mut steps = args.steps.max(0) as usize;
    if steps == 0 || steps > config.seq_len {
        steps = config.seq_len;
    }

    let mut tokenizer = Tokenizer::build(&args.tokenizer, config.vocab_size);

    let rng_seed = if args.seed == 0 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    } else {
        args.seed
    };
    let temperature = args.temperature.max(0.0);
    let topp = if (0.0..=1.0).contains(&args.topp) {
        args.topp
    } else {
        0.9
    };
    let mut sampler = Sampler::new(config.vocab_size, temperature, topp, rng_seed);

    let mut transformer = Transformer {
        config,
        weights,
        state,
    };

    match args.mode.as_str() {
        "generate" => generate(
            &mut transformer,
            &mut tokenizer,
            &mut sampler,
            args.prompt.as_deref().unwrap_or(""),
            steps,
        ),
        "chat" => chat(
            &mut transformer,
            &mut tokenizer,
            &mut sampler,
            args.prompt.as_deref(),
            args.system.as_deref(),
            steps,
        ),
        other => {
            eprintln!("unknown mode: {other}");
            std::process::exit(1);
        }
    }
}
