//! The export of a tiny checkpoint of every kind against the file llama.cpp's
//! own converter makes of it (`scripts/gen_gguf_fixtures.py`, llama.cpp commit
//! 7b923e60af99239b876f33c192b736623ab573cf).

use super::tests::{parse, temp_dir, Parsed};
use super::{export_gguf, GgufPrecision, MetaValue, NORMAL, TEMPLATE_COMMENT};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Keys that only the converter writes, for every kind: what the model page
/// says, and flags llama.cpp does not need. `clean_spaces` is only `true`
/// here, which is llama.cpp's default for `llama-bpe`; a missing
/// `add_*_token` is false for every pre-tokenizer but `llama-bpe`.
const THEIRS: [&str; 6] = [
    "general.quantization_version",
    "general.size_label",
    "general.type",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.add_sep_token",
    "tokenizer.ggml.clean_spaces",
];

/// Keys that only the export writes: the values llama.cpp takes when they are
/// missing.
const OURS: [&str; 5] = [
    "general.alignment",
    "attention.key_length",
    "attention.value_length",
    "rope.dimension_count",
    "vocab_size",
];

fn fixture(kind: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gguf")
        .join(kind)
}

/// Name, dimensions, type and bytes of every tensor, in file order.
fn tensors(file: &[u8], parsed: &Parsed) -> Vec<(String, Vec<u64>, u32, Vec<u8>)> {
    let read = |(name, dims, kind, offset): &(String, Vec<u64>, u32, u64)| {
        let width = match kind {
            0 => 4,
            1 => 2,
            other => panic!("{name} has the type {other}"),
        };
        let len = dims.iter().product::<u64>() as usize * width;
        let start = parsed.data_start + *offset as usize;
        let bytes = file[start..start + len].to_vec();
        (name.clone(), dims.clone(), *kind, bytes)
    };
    parsed.tensors.iter().map(read).collect()
}

/// The ids of the normal tokens of more than one character, in the order in
/// which llama.cpp prefers them when it merges.
fn merge_order(keys: &BTreeMap<String, MetaValue>) -> Vec<usize> {
    let (MetaValue::Strs(tokens), MetaValue::F32s(scores), MetaValue::I32s(types)) = (
        &keys["tokenizer.ggml.tokens"],
        &keys["tokenizer.ggml.scores"],
        &keys["tokenizer.ggml.token_type"],
    ) else {
        panic!("the vocabulary has other types");
    };
    let mut ids: Vec<usize> = (0..tokens.len())
        .filter(|&id| types[id] == NORMAL && tokens[id].chars().count() > 1)
        .collect();
    ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    ids
}

/// Exports the fixture of `kind` and compares every key and tensor with the
/// converter's file. `theirs_too` are further keys that only the converter
/// writes for this kind.
fn compare(kind: &str, theirs_too: &[&str]) {
    let dir = temp_dir(&format!("converter_{kind}"));
    let out = dir.join("ours.gguf");
    export_gguf(&fixture(kind), kind, None, &out, GgufPrecision::F16).unwrap();
    let ours = std::fs::read(&out).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let theirs = std::fs::read(fixture(kind).join("converter.gguf")).unwrap();
    let (our_file, their_file) = (parse(&ours), parse(&theirs));

    let ours_t = tensors(&ours, &our_file);
    let theirs_t = tensors(&theirs, &their_file);
    let names = |list: &[(String, Vec<u64>, u32, Vec<u8>)]| {
        list.iter().map(|t| t.0.clone()).collect::<Vec<_>>()
    };
    assert_eq!(names(&ours_t), names(&theirs_t), "{kind}");
    for (our, their) in ours_t.iter().zip(&theirs_t) {
        assert_eq!((&our.1, our.2), (&their.1, their.2), "{kind}: {}", our.0);
        assert!(our.3 == their.3, "{kind}: the bytes of {} differ", our.0);
    }

    let mut ours: BTreeMap<String, MetaValue> = our_file.metadata.into_iter().collect();
    let mut theirs: BTreeMap<String, MetaValue> = their_file.metadata.into_iter().collect();
    // The converter makes the name from that of the folder.
    assert_eq!(
        ours.remove("general.name"),
        Some(MetaValue::Str(kind.into()))
    );
    theirs.remove("general.name");
    if let Some(MetaValue::Str(template)) = ours.get_mut("tokenizer.chat_template") {
        *template = template.strip_prefix(TEMPLATE_COMMENT).unwrap().to_string();
    }
    if ours["tokenizer.ggml.model"] == MetaValue::Str("llama".into()) {
        // tokenizer.json has no scores, so the export numbers the merges.
        assert_eq!(merge_order(&ours), merge_order(&theirs), "{kind}");
        ours.remove("tokenizer.ggml.scores");
        theirs.remove("tokenizer.ggml.scores");
    }
    for key in THEIRS.iter().chain(theirs_too) {
        if !ours.contains_key(*key) {
            theirs.remove(*key);
        }
    }
    ours.retain(|key, _| {
        let known = OURS.iter().any(|end| key.ends_with(end));
        !known || theirs.contains_key(key)
    });
    assert_eq!(ours, theirs, "{kind}");
}

#[test]
fn llama_is_what_the_converter_writes() {
    compare("llama", &[]);
}

#[test]
fn llama_with_smollms_tokenizer_is_what_the_converter_writes() {
    compare("smollm", &["tokenizer.ggml.add_bos_token"]);
}

#[test]
fn qwen2_is_what_the_converter_writes() {
    compare("qwen2", &[]);
}

#[test]
fn qwen3_is_what_the_converter_writes() {
    compare("qwen3", &[]);
}

#[test]
fn mistral_is_what_the_converter_writes() {
    compare("mistral", &[]);
}

#[test]
fn mistral_v3_is_what_the_converter_writes() {
    compare("mistral_v3", &[]);
}

/// llama.cpp has the sliding window of `phi3` switched off and reads the
/// original context only for the long RoPE factors, which no exported model
/// has.
#[test]
fn phi3_is_what_the_converter_writes() {
    compare(
        "phi3",
        &[
            "phi3.attention.sliding_window",
            "phi3.rope.scaling.original_context_length",
        ],
    );
}

#[test]
fn gpt2_is_what_the_converter_writes() {
    compare("gpt2", &["tokenizer.ggml.add_bos_token"]);
}
