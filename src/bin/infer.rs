use burn::backend::NdArray;
use burn::prelude::*;
use clap::Parser;
use std::io::{self, Write};
use std::time::Instant;

use llama2_rs::checkpoint::load_checkpoint;
use llama2_rs::model::KvCache;
use llama2_rs::sampler::Sampler;
use llama2_rs::tokenizer::{self, Tokenizer};

#[derive(Parser)]
#[command(about = "Llama 2 inference (burn)")]
struct Args {
    /// Model checkpoint (.bin)
    checkpoint: String,
    #[arg(short = 't', default_value_t = 1.0)]
    temperature: f32,
    #[arg(short = 'p', default_value_t = 0.9)]
    topp: f32,
    #[arg(short = 's', default_value_t = 0)]
    seed: u64,
    #[arg(short = 'n', default_value_t = 256)]
    steps: i64,
    #[arg(short = 'i')]
    prompt: Option<String>,
    #[arg(short = 'z', default_value = "tokenizer.bin")]
    tokenizer: String,
    #[arg(short = 'm', default_value = "generate")]
    mode: String,
    #[arg(short = 'y')]
    system: Option<String>,
    #[arg(short = 'd', long = "device", default_value = "cpu")]
    device: String,
}

fn make_sampler(args: &Args, vocab_size: usize) -> Sampler {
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
    Sampler::new(vocab_size, temperature, topp, rng_seed)
}

fn run_generate<B: Backend>(device: &B::Device, args: &Args) {
    let (config, model) =
        load_checkpoint::<B>(&args.checkpoint, device).expect("failed to load checkpoint");

    let mut steps = args.steps.max(0) as usize;
    if steps == 0 || steps > config.seq_len {
        steps = config.seq_len;
    }

    let mut tokenizer = Tokenizer::build(&args.tokenizer, config.vocab_size);
    let mut sampler = make_sampler(args, config.vocab_size);

    let prompt_str = args.prompt.as_deref().unwrap_or("");
    let tokens = tokenizer.encode(prompt_str, true, false);
    assert!(!tokens.is_empty(), "expected at least 1 prompt token");

    let mut cache = KvCache::<B>::new(config.n_layers);
    let mut start: Option<Instant> = None;
    let mut token = tokens[0];
    let mut pos = 0;

    while pos < steps {
        let logits = model.forward_inference(token, pos, &mut cache);
        let logits_1d: Tensor<B, 1> = logits.squeeze();

        let next = if pos < tokens.len() - 1 {
            tokens[pos + 1]
        } else {
            sampler.sample(logits_1d)
        };
        pos += 1;

        if next == 1 {
            break;
        }
        let piece = tokenizer.decode(token, next);
        tokenizer::safe_print(&piece);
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

fn run_chat<B: Backend>(device: &B::Device, args: &Args) {
    let (config, model) =
        load_checkpoint::<B>(&args.checkpoint, device).expect("failed to load checkpoint");

    let mut steps = args.steps.max(0) as usize;
    if steps == 0 || steps > config.seq_len {
        steps = config.seq_len;
    }

    let mut tokenizer = Tokenizer::build(&args.tokenizer, config.vocab_size);
    let mut sampler = make_sampler(args, config.vocab_size);
    let mut cache = KvCache::<B>::new(config.n_layers);

    let mut sys_prompt = String::new();
    let mut prompt_tokens: Vec<u32> = Vec::new();
    let mut user_idx = 0;
    let mut user_turn = true;
    let mut next: u32 = 0;
    let mut token: u32;
    let mut pos = 0;

    while pos < steps {
        if user_turn {
            if pos == 0 {
                sys_prompt = args
                    .system
                    .as_deref()
                    .map(String::from)
                    .unwrap_or_else(|| read_stdin("Enter system prompt (optional): "));
            }
            let user_prompt = if pos == 0 && args.prompt.is_some() {
                args.prompt.as_deref().unwrap().to_string()
            } else {
                read_stdin("User: ")
            };
            let rendered = if pos == 0 && !sys_prompt.is_empty() {
                format!("[INST] <<SYS>>\n{sys_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]")
            } else {
                format!("[INST] {user_prompt} [/INST]")
            };
            prompt_tokens = tokenizer.encode(&rendered, true, false);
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

        let logits = model.forward_inference(token, pos, &mut cache);
        let logits_1d: Tensor<B, 1> = logits.squeeze();
        next = sampler.sample(logits_1d);
        pos += 1;

        if user_idx >= prompt_tokens.len() && next != 2 {
            let piece = tokenizer.decode(token, next);
            tokenizer::safe_print(&piece);
            let _ = io::stdout().flush();
        }
        if next == 2 {
            println!();
        }
    }
    println!();
}

fn run_with_backend<B: Backend>(device: &B::Device, args: &Args) {
    match args.mode.as_str() {
        "generate" => run_generate::<B>(device, args),
        "chat" => run_chat::<B>(device, args),
        other => {
            eprintln!("unknown mode: {other}. Use 'generate' or 'chat'");
            std::process::exit(1);
        }
    }
}

fn main() {
    let args = Args::parse();
    match args.device.as_str() {
        "cpu" => {
            type B = NdArray;
            run_with_backend::<B>(&burn::backend::ndarray::NdArrayDevice::Cpu, &args);
        }
        #[cfg(feature = "wgpu")]
        "gpu" | "wgpu" => {
            type B = burn::backend::Wgpu;
            run_with_backend::<B>(&burn::backend::wgpu::WgpuDevice::default(), &args);
        }
        #[cfg(feature = "cuda")]
        "cuda" => {
            type B = burn::backend::Cuda;
            run_with_backend::<B>(&Default::default(), &args);
        }
        other => {
            eprintln!("unknown device: {other}. Use 'cpu', 'gpu', or 'cuda'");
            std::process::exit(1);
        }
    }
}
