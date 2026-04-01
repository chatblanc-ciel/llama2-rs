use clap::Parser;
use rand::prelude::*;
use std::io::Write;

#[derive(Parser)]
#[command(about = "Generate synthetic test data for llama2-rs training")]
struct Args {
    #[arg(long, default_value = "data")]
    data_dir: String,
    #[arg(long, default_value_t = 2048)]
    num_tokens: usize,
    #[arg(long, default_value_t = 32000)]
    vocab_size: u16,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn write_shard(
    path: &str,
    num_tokens: usize,
    vocab_size: u16,
    rng: &mut StdRng,
) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    for _ in 0..num_tokens {
        let token: u16 = rng.random_range(0..vocab_size);
        file.write_all(&token.to_le_bytes())?;
    }
    Ok(())
}

fn main() {
    let args = Args::parse();
    std::fs::create_dir_all(&args.data_dir).ok();

    let mut rng = StdRng::seed_from_u64(args.seed);

    let train_path = format!("{}/test_train_00.bin", args.data_dir);
    write_shard(&train_path, args.num_tokens, args.vocab_size, &mut rng)
        .expect("failed to write train shard");
    eprintln!("wrote {} ({} tokens)", train_path, args.num_tokens);

    let val_path = format!("{}/test_val_00.bin", args.data_dir);
    write_shard(&val_path, args.num_tokens, args.vocab_size, &mut rng)
        .expect("failed to write val shard");
    eprintln!("wrote {} ({} tokens)", val_path, args.num_tokens);
}
