//! A reader for the few tensors a fixture test needs from one safetensors
//! file: no dependency, bf16 and f32 read as f64.

#![allow(dead_code)]

use std::collections::HashMap;

/// One file read into memory with its header parsed.
pub struct Safetensors {
    data: Vec<u8>,
    start: usize,
    tensors: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

impl Safetensors {
    /// Reads `path`; panics with the reason when the file is not safetensors.
    pub fn open(path: &std::path::Path) -> Self {
        let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let n = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&data[8..8 + n]).unwrap();
        let mut tensors = HashMap::new();
        // The header is {"name": {"dtype": .., "shape": [..], "data_offsets": [a, b]}, ..}.
        let mut rest = header;
        while let Some(q) = rest.find("\":{\"dtype\":\"") {
            let name_start = rest[..q].rfind('"').unwrap() + 1;
            let name = rest[name_start..q].to_string();
            let body = &rest[q + 3..];
            let end = body.find("]}").unwrap() + 2;
            let body = &body[..end];
            let field = |key: &str| -> &str {
                let at = body.find(key).unwrap() + key.len();
                &body[at..]
            };
            let dtype = field("\"dtype\":\"").split('"').next().unwrap().to_string();
            let list = |key: &str| -> Vec<usize> {
                let s = field(key);
                let inner = &s[1..s.find(']').unwrap()];
                inner
                    .split(',')
                    .filter(|p| !p.trim().is_empty())
                    .map(|p| p.trim().parse().unwrap())
                    .collect()
            };
            let shape = list("\"shape\":");
            let offsets = list("\"data_offsets\":");
            tensors.insert(name, (dtype, shape, offsets[0], offsets[1]));
            rest = &rest[q + 3 + end..];
        }
        Self {
            data,
            start: 8 + n,
            tensors,
        }
    }

    /// The shape of `name`.
    pub fn shape(&self, name: &str) -> &[usize] {
        &self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("no tensor {name}"))
            .1
    }

    /// The values of `name`, widened to f64.
    pub fn f64s(&self, name: &str) -> Vec<f64> {
        let (dtype, _, a, b) = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        let bytes = &self.data[self.start + a..self.start + b];
        match dtype.as_str() {
            "BF16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f64::from(half::bf16::from_le_bytes(*c).to_f32()))
                .collect(),
            "F32" => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f64::from(f32::from_le_bytes(*c)))
                .collect(),
            other => panic!("{name}: dtype {other} is not read here"),
        }
    }
}
