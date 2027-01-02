//! What `scripts/qwen35_reference.py` keeps of the replies of `transformers`, for the tests of
//! the server over HTTP and for those of its steps.

use std::path::{Path, PathBuf};

/// A prompt, and the tokens that `transformers` writes greedily after it.
pub type Reply = (Vec<u32>, Vec<u32>);

/// The reduced models that FERROTENSOR_QWEN35_TINY_FIXTURE names, `None` without it.
///
/// # Panics
/// Without it where FERROTENSOR_REQUIRE_FIXTURES is 1.
pub fn models() -> Option<Vec<PathBuf>> {
    const NAME: &str = "FERROTENSOR_QWEN35_TINY_FIXTURE";
    let Some(dirs) = std::env::var_os(NAME) else {
        let required = std::env::var("FERROTENSOR_REQUIRE_FIXTURES").is_ok_and(|v| v == "1");
        assert!(!required, "{NAME} is not set");
        eprintln!("skipped: {NAME} is not set");
        return None;
    };
    Some(std::env::split_paths(&dirs).collect())
}

/// The replies under `name` (`greedy`, or `greedy_q4` for weights in 4 bits) of the model in
/// `dir`. Each of their tokens leads the second most likely by more than a kernel rounds.
pub fn replies(dir: &Path, name: &str) -> Vec<Reply> {
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let rows = |name: &str| -> Vec<Vec<u32>> {
        let tensor = file.tensor(name).unwrap();
        let ids = tensor.data().as_chunks::<8>().0.iter();
        let ids: Vec<u32> = ids.map(|&id| i64::from_le_bytes(id) as u32).collect();
        ids.chunks(tensor.shape()[1]).map(<[_]>::to_vec).collect()
    };
    let texts = rows("ids");
    let reply = |row: Vec<u32>| {
        let prompt = &texts[row[0] as usize][..row[1] as usize];
        (prompt.to_vec(), row[2..].to_vec())
    };
    rows(name).into_iter().map(reply).collect()
}
