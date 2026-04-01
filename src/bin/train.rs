use burn::backend::Autodiff;
use burn::backend::NdArray;
use burn::module::{AutodiffModule, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use clap::Parser;

use llama2_rs::checkpoint::save_checkpoint;
use llama2_rs::config::ModelConfig;
use llama2_rs::data::DataLoader;
use llama2_rs::model::Transformer;
use llama2_rs::optim::MuonOptimizer;

#[derive(Parser)]
#[command(about = "Llama 2 training (burn)")]
struct Args {
    #[arg(long, default_value = "out")]
    out_dir: String,
    #[arg(long, default_value = "data")]
    data_dir: String,
    #[arg(long, default_value_t = 288)]
    dim: usize,
    #[arg(long, default_value_t = 6)]
    n_layers: usize,
    #[arg(long, default_value_t = 6)]
    n_heads: usize,
    #[arg(long, default_value_t = 6)]
    n_kv_heads: usize,
    #[arg(long, default_value_t = 32000)]
    vocab_size: usize,
    #[arg(long, default_value_t = 256)]
    seq_len: usize,
    #[arg(long, default_value_t = 32)]
    multiple_of: usize,
    #[arg(long, default_value_t = 32)]
    batch_size: usize,
    #[arg(long, default_value_t = 4)]
    grad_accum_steps: usize,
    #[arg(long, default_value_t = 5e-4)]
    learning_rate: f64,
    #[arg(long, default_value_t = 100000)]
    max_iters: usize,
    #[arg(long, default_value_t = 0.1)]
    weight_decay: f64,
    #[arg(long, default_value_t = 1000)]
    warmup_iters: usize,
    #[arg(long, default_value_t = 100)]
    eval_interval: usize,
    #[arg(long, default_value_t = 10)]
    eval_iters: usize,
    #[arg(long, default_value_t = 1)]
    log_interval: usize,
    #[arg(long, default_value = "adamw")]
    optimizer: String,
    #[arg(short = 'd', long = "device", default_value = "cpu")]
    device: String,
}

fn cosine_lr(iter: usize, warmup: usize, max_iters: usize, max_lr: f64) -> f64 {
    if iter < warmup {
        max_lr * iter as f64 / warmup as f64
    } else if iter >= max_iters {
        0.0
    } else {
        let ratio = (iter - warmup) as f64 / (max_iters - warmup) as f64;
        0.5 * (1.0 + (std::f64::consts::PI * ratio).cos()) * max_lr
    }
}

fn evaluate<B: AutodiffBackend>(
    model: &Transformer<B>,
    val_loader: &mut DataLoader,
    eval_iters: usize,
    device: &B::Device,
) -> f32
where
    <B as AutodiffBackend>::InnerBackend: burn::tensor::backend::Backend,
{
    let inner_model = model.valid();
    let mut total = 0.0f32;
    for _ in 0..eval_iters {
        let (x, y) = val_loader.next_batch::<B::InnerBackend>(device);
        let logits = inner_model.forward_train(x);
        let [b, s, v] = logits.dims();
        let logits = logits.reshape([b * s, v]);
        let y: Tensor<B::InnerBackend, 1, Int> = y.reshape([b * s]);
        let loss_fn = CrossEntropyLossConfig::new().init::<B::InnerBackend>(device);
        let loss = loss_fn.forward(logits, y);
        total += loss.into_scalar().elem::<f32>();
    }
    total / eval_iters as f32
}

/// Apply Muon optimizer updates to all parameters of the Transformer.
/// Operates on inner (non-autodiff) tensors: extracts gradients, applies Muon step,
/// then wraps updated weights back into the autodiff backend.
fn muon_apply<B: AutodiffBackend>(
    muon: &mut MuonOptimizer<B::InnerBackend>,
    model: &mut Transformer<B>,
    grads: <B as AutodiffBackend>::Gradients,
    lr: f32,
) {
    // Helper: update a 2D parameter (Linear weight)
    macro_rules! update_2d {
        ($param:expr) => {{
            let id = $param.id.clone();
            if let Some(g) = $param.val().grad(&grads) {
                let w = $param.val().inner();
                let new_w = muon.step_2d(id.clone(), w, g, lr);
                $param = Param::initialized(id, Tensor::from_inner(new_w));
            }
        }};
    }

    // Helper: update a 1D parameter (RmsNorm gamma)
    macro_rules! update_1d {
        ($param:expr) => {{
            let id = $param.id.clone();
            if let Some(g) = $param.val().grad(&grads) {
                let w = $param.val().inner();
                let new_w = muon.step_1d(id.clone(), w, g, lr);
                $param = Param::initialized(id, Tensor::from_inner(new_w));
            }
        }};
    }

    // Token embeddings
    update_2d!(model.tok_embeddings.weight);

    // Per-layer parameters
    for layer in &mut model.layers {
        update_1d!(layer.attention_norm.gamma);
        update_2d!(layer.attention.wq.weight);
        update_2d!(layer.attention.wk.weight);
        update_2d!(layer.attention.wv.weight);
        update_2d!(layer.attention.wo.weight);
        update_1d!(layer.ffn_norm.gamma);
        update_2d!(layer.feed_forward.w1.weight);
        update_2d!(layer.feed_forward.w2.weight);
        update_2d!(layer.feed_forward.w3.weight);
    }

    // Final norm + output projection
    update_1d!(model.norm.gamma);
    update_2d!(model.output.weight);
}

fn run_train<B: AutodiffBackend>(device: &B::Device, args: &Args)
where
    <B as AutodiffBackend>::InnerBackend: burn::tensor::backend::Backend,
{
    let hidden_dim = ModelConfig::compute_hidden_dim(args.dim, args.multiple_of);
    let config = ModelConfig {
        dim: args.dim,
        hidden_dim,
        n_layers: args.n_layers,
        n_heads: args.n_heads,
        n_kv_heads: args.n_kv_heads,
        vocab_size: args.vocab_size,
        seq_len: args.seq_len,
    };

    eprintln!(
        "Model: dim={}, hidden_dim={}, layers={}, heads={}, vocab={}, seq={}",
        config.dim,
        config.hidden_dim,
        config.n_layers,
        config.n_heads,
        config.vocab_size,
        config.seq_len
    );
    eprintln!("Optimizer: {}", args.optimizer);

    let mut model = Transformer::<B>::new_random(&config, device);

    let mut train_loader =
        DataLoader::new(&args.data_dir, "train", args.batch_size, args.seq_len, 42)
            .expect("failed to create train loader");
    let mut val_loader =
        DataLoader::new(&args.data_dir, "val", args.batch_size, args.seq_len, 1337)
            .expect("failed to create val loader");

    std::fs::create_dir_all(&args.out_dir).ok();

    let loss_fn = CrossEntropyLossConfig::new().init(device);

    // Initialize optimizers
    let adamw_config = AdamWConfig::new()
        .with_weight_decay(args.weight_decay as f32)
        .with_beta_1(0.9_f32)
        .with_beta_2(0.95_f32);
    let mut adamw = adamw_config.init::<B, Transformer<B>>();
    let mut muon: MuonOptimizer<B::InnerBackend> = MuonOptimizer::new(0.95, 5);
    let use_muon = args.optimizer == "muon";

    let mut best_val_loss = f32::INFINITY;

    for iter_num in 0..args.max_iters {
        let lr = cosine_lr(
            iter_num,
            args.warmup_iters,
            args.max_iters,
            args.learning_rate,
        );

        // Evaluation
        if iter_num % args.eval_interval == 0 {
            let val_loss = evaluate(&model, &mut val_loader, args.eval_iters, device);
            eprintln!("step {} | val loss {:.4}", iter_num, val_loss);
            if val_loss < best_val_loss {
                best_val_loss = val_loss;
                let inner_model = model.valid();
                let path = format!("{}/model.bin", args.out_dir);
                save_checkpoint(&inner_model, &config, &path, true)
                    .expect("failed to save checkpoint");
                eprintln!("  saved to {path}");
            }
        }

        // Training step
        let mut accumulated_loss = 0.0f32;
        for _micro in 0..args.grad_accum_steps {
            let (x, y) = train_loader.next_batch::<B>(device);
            let logits = model.forward_train(x);
            let [b, s, v] = logits.dims();
            let logits = logits.reshape([b * s, v]);
            let y: Tensor<B, 1, Int> = y.reshape([b * s]);
            let loss = loss_fn.forward(logits, y);
            accumulated_loss += loss.clone().into_scalar().elem::<f32>();

            let scaled = loss / (args.grad_accum_steps as f32);
            let grads = scaled.backward();

            if use_muon {
                muon_apply(&mut muon, &mut model, grads, lr as f32);
            } else {
                let grads = GradientsParams::from_grads(grads, &model);
                model = adamw.step(lr, model, grads);
            }
        }

        if iter_num % args.log_interval == 0 {
            let avg = accumulated_loss / args.grad_accum_steps as f32;
            eprintln!("step {} | loss {:.4} | lr {:.2e}", iter_num, avg, lr);
        }
    }

    eprintln!("Training complete. Best val loss: {:.4}", best_val_loss);
}

fn main() {
    let args = Args::parse();
    match args.optimizer.as_str() {
        "adamw" | "muon" => {}
        other => {
            eprintln!("unknown optimizer: {other}. Use 'adamw' or 'muon'");
            std::process::exit(1);
        }
    }
    match args.device.as_str() {
        "cpu" => {
            type B = Autodiff<NdArray>;
            run_train::<B>(&burn::backend::ndarray::NdArrayDevice::Cpu, &args);
        }
        #[cfg(feature = "wgpu")]
        "gpu" | "wgpu" => {
            type B = Autodiff<burn::backend::Wgpu>;
            run_train::<B>(&burn::backend::wgpu::WgpuDevice::default(), &args);
        }
        #[cfg(feature = "cuda")]
        "cuda" => {
            type B = Autodiff<burn::backend::Cuda>;
            run_train::<B>(&Default::default(), &args);
        }
        other => {
            eprintln!("unknown device: {other}. Use 'cpu', 'gpu', or 'cuda'");
            std::process::exit(1);
        }
    }
}
