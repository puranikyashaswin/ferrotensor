//! DeepSeek-V4's compressed vocabulary for its Engram n-gram hashing.
//!
//! Engram hashes n-grams over compressed ids, so that tokens which normalise
//! to the same text (" The", "the" and "THE") hash alike. A token's key is its
//! decoded text (special tokens included) after NFKC, NFD, accent stripping,
//! lower-casing, collapsing every run of spaces, tabs and line breaks to one
//! space, and stripping; a token that is only such whitespace keeps one space.
//! A token whose decoding holds U+FFFD (a partial UTF-8 sequence) is keyed by
//! its raw vocabulary form instead, and a text that normalises to nothing
//! keeps its decoded form. Raw forms and normalised texts share one key space.
//! Keys get ids in order of first appearance, from token 0.
//!
//! The number of keys is a constant of the model
//! (`engram_compressed_vocab_size`, 99,092 for DeepSeek-V4.1-Flash) and every
//! hash multiplier derives from it, so [`compressed_vocab`] returns it for the
//! caller to check against the configuration.

use std::collections::HashMap;
use tokenizers::normalizers::replace::ReplacePattern;
use tokenizers::normalizers::{Lowercase, Replace, Strip, StripAccents, NFD, NFKC};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

/// Stands in for a whitespace-only token while the text is stripped.
const SENTINEL: &str = "\u{e000}";

fn normaliser() -> Result<Vec<Box<dyn Normalizer>>, String> {
    let re = |p: &str, c: &str| {
        Replace::new(ReplacePattern::Regex(p.to_string()), c)
            .map_err(|e| format!("normaliser {p:?}: {e}"))
    };
    Ok(vec![
        Box::new(NFKC),
        Box::new(NFD),
        Box::new(StripAccents),
        Box::new(Lowercase),
        Box::new(re(r"[ \t\r\n]+", " ")?),
        Box::new(re(r"^ $", SENTINEL)?),
        Box::new(Strip::new(true, true)),
        Box::new(
            Replace::new(ReplacePattern::String(SENTINEL.to_string()), " ")
                .map_err(|e| format!("normaliser: {e}"))?,
        ),
    ])
}

/// The compressed id of every token id of `tokenizer` (added tokens
/// included), and the number of compressed ids.
///
/// # Errors
///
/// Returns an error when the normaliser cannot be built or a token cannot be
/// decoded or normalised.
pub fn compressed_vocab(tokenizer: &Tokenizer) -> Result<(Vec<u32>, usize), String> {
    let steps = normaliser()?;
    let n = tokenizer.get_vocab_size(true);
    let mut keys: HashMap<Option<String>, u32> = HashMap::new();
    let mut lookup = Vec::with_capacity(n);
    for id in 0..n {
        let id = u32::try_from(id).map_err(|_| format!("token id {id} does not fit in a u32"))?;
        let text = tokenizer
            .decode(&[id], false)
            .map_err(|e| format!("decoding token {id}: {e}"))?;
        let key = if text.contains('\u{fffd}') {
            tokenizer.id_to_token(id)
        } else {
            let mut s = NormalizedString::from(text.as_str());
            for step in &steps {
                step.normalize(&mut s)
                    .map_err(|e| format!("normalising token {id}: {e}"))?;
            }
            Some(if s.get().is_empty() {
                text
            } else {
                s.get().to_string()
            })
        };
        let next = u32::try_from(keys.len()).map_err(|_| "too many keys".to_string())?;
        lookup.push(*keys.entry(key).or_insert(next));
    }
    Ok((lookup, keys.len()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn word_level(tokens: &[&str]) -> Tokenizer {
        let vocab: Vec<String> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{}:{i}", serde_json::to_string(t).unwrap()))
            .collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
                "pre_tokenizer":null,"post_processor":null,"decoder":null,
                "model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"x"}}}}"#,
            vocab.join(",")
        );
        Tokenizer::from_str(&json).unwrap()
    }

    #[test]
    fn case_accents_and_whitespace_collapse_and_partial_bytes_keep_their_form() {
        let t = word_level(&[
            "The",
            " the",
            "THE",
            "\u{e9}",
            "e",
            " ",
            "  ",
            "\n",
            "x",
            "a\u{fffd}b",
            "e\u{301}",
        ]);
        let (lookup, n) = compressed_vocab(&t).unwrap();
        // the, the, the | e (accent stripped), e | one space x3 | x | the raw form | e again
        assert_eq!(lookup, vec![0, 0, 0, 1, 1, 2, 2, 2, 3, 4, 1]);
        assert_eq!(n, 5);
    }

    /// With `FERROTENSOR_DEEPSEEK_TOKENIZER` naming DeepSeek-V4.1-Flash's
    /// tokenizer.json: the compressed vocabulary has the configured size.
    #[test]
    fn deepseek_v41_flash_compresses_to_its_configured_size() {
        let Ok(path) = std::env::var("FERROTENSOR_DEEPSEEK_TOKENIZER") else {
            eprintln!("FERROTENSOR_DEEPSEEK_TOKENIZER is not set: skipped");
            return;
        };
        let t = Tokenizer::from_file(&path).unwrap();
        let (lookup, n) = compressed_vocab(&t).unwrap();
        eprintln!(
            "{} tokens, {n} compressed ids; the pad token 2 is {}",
            lookup.len(),
            lookup[2]
        );
        assert_eq!(lookup.len(), 129_280);
        assert_eq!(n, 99_092, "engram_compressed_vocab_size in config.json");
    }
}
