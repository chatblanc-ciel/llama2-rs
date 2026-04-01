use burn::prelude::*;
use memmap2::Mmap;
use rand::prelude::*;
use std::fs::File;
use std::path::PathBuf;

/// Training data loader for pretokenized .bin files (uint16 token IDs).
/// Shard 0 is validation, shards 1+ are training.
pub struct DataLoader {
    shards: Vec<PathBuf>,
    seq_len: usize,
    batch_size: usize,
    current_shard: usize,
    current_pos: usize,
    rng: StdRng,
    data: Vec<u16>,
}

impl DataLoader {
    pub fn new(
        data_dir: &str,
        split: &str,
        batch_size: usize,
        seq_len: usize,
        seed: u64,
    ) -> anyhow::Result<Self> {
        let mut shards: Vec<PathBuf> = std::fs::read_dir(data_dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension().is_some_and(|e| e == "bin")
                    && p.file_name().unwrap().to_str().unwrap().contains(split)
            })
            .collect();
        shards.sort();
        anyhow::ensure!(!shards.is_empty(), "no {split} shards found in {data_dir}");

        let mut rng = StdRng::seed_from_u64(seed);
        shards.shuffle(&mut rng);

        let data = load_shard(&shards[0])?;
        Ok(Self {
            shards,
            seq_len,
            batch_size,
            current_shard: 0,
            current_pos: 0,
            rng,
            data,
        })
    }

    /// Returns (x, y) where x and y are (batch_size, seq_len) i64 tensors.
    pub fn next_batch<B: Backend>(
        &mut self,
        device: &B::Device,
    ) -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>) {
        let chunk = self.seq_len + 1;
        let mut x_data = Vec::with_capacity(self.batch_size * self.seq_len);
        let mut y_data = Vec::with_capacity(self.batch_size * self.seq_len);

        for _ in 0..self.batch_size {
            // Ensure enough data remains
            if self.current_pos + chunk > self.data.len() {
                self.advance_shard();
            }
            let start = self.current_pos;
            for i in 0..self.seq_len {
                x_data.push(self.data[start + i] as i64);
                y_data.push(self.data[start + i + 1] as i64);
            }
            self.current_pos += chunk;
        }

        let x = Tensor::from_ints(
            TensorData::new(x_data, [self.batch_size, self.seq_len]),
            device,
        );
        let y = Tensor::from_ints(
            TensorData::new(y_data, [self.batch_size, self.seq_len]),
            device,
        );
        (x, y)
    }

    fn advance_shard(&mut self) {
        self.current_shard = (self.current_shard + 1) % self.shards.len();
        if self.current_shard == 0 {
            self.shards.shuffle(&mut self.rng);
        }
        self.data = load_shard(&self.shards[self.current_shard]).expect("failed to load shard");
        self.current_pos = 0;
    }
}

fn load_shard(path: &PathBuf) -> anyhow::Result<Vec<u16>> {
    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let data: Vec<u16> = mmap
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    Ok(data)
}
