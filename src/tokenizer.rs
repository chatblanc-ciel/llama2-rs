use std::fs;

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

pub struct Tokenizer {
    vocab: Vec<String>,
    vocab_scores: Vec<f32>,
    sorted: Option<Vec<(String, usize)>>,
}

impl Tokenizer {
    pub fn build(path: &str, vocab_size: usize) -> Self {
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

    pub fn encode(&mut self, text: &str, bos: bool, eos: bool) -> Vec<u32> {
        if self.sorted.is_none() {
            let mut sv: Vec<_> = self.vocab.iter().cloned().zip(0..).collect();
            sv.sort_by(|a, b| a.0.cmp(&b.0));
            self.sorted = Some(sv);
        }
        let mut tokens: Vec<u32> = Vec::new();
        if bos {
            tokens.push(1);
        }
        if !text.is_empty() {
            tokens.push(self.lookup(" ").expect("space token not in vocab") as u32);
        }
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if let Some(id) = self.lookup(s) {
                tokens.push(id as u32);
            } else {
                for &b in s.as_bytes() {
                    tokens.push(b as u32 + 3);
                }
            }
        }
        let mut merge_buf = String::new();
        loop {
            let mut best = (f32::NEG_INFINITY, 0u32, usize::MAX);
            for i in 0..tokens.len().saturating_sub(1) {
                merge_buf.clear();
                merge_buf.push_str(&self.vocab[tokens[i] as usize]);
                merge_buf.push_str(&self.vocab[tokens[i + 1] as usize]);
                if let Some(id) = self.lookup(&merge_buf) {
                    if self.vocab_scores[id] > best.0 {
                        best = (self.vocab_scores[id], id as u32, i);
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

    pub fn decode(&self, prev: u32, token: u32) -> Vec<u8> {
        let piece = self.vocab[token as usize].as_bytes();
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

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
}

pub fn safe_print(piece: &[u8]) {
    use std::io::Write;
    if piece.len() == 1 && !piece[0].is_ascii_graphic() && !piece[0].is_ascii_whitespace() {
        return;
    }
    let _ = std::io::stdout().write_all(piece);
}
