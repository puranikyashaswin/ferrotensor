//! The text of a reply while its tokens come in: whole characters only, on a
//! thread of its own.

use crate::{unmet, Result};
use ferrotensor_loader::Tokenizer;
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;

/// The text of a reply that grows by one id at a time.
///
/// Text up to an id boundary where every character is complete is kept, and
/// only the ids after it are decoded again. The byte-level decoder of the
/// Qwen4 tokenizer joins the bytes of its ids, so the text is the one that a
/// decode of all ids gives.
#[derive(Default)]
pub(crate) struct ReplyText {
    settled: String,
    /// Ids whose text is in `settled`.
    ids: usize,
}

impl ReplyText {
    /// Ids that are decoded again before their text is kept.
    const OPEN_IDS: usize = 32;

    /// The text of `reply`, which is the list of the last call with ids
    /// added at its end. `decode` gives the text of a run of ids.
    ///
    /// # Errors
    /// An error of `decode`.
    pub(crate) fn text(
        &mut self,
        reply: &[u32],
        decode: impl Fn(&[u32]) -> Result<String>,
    ) -> Result<String> {
        let mut text = self.settled.clone();
        text.push_str(&decode(&reply[self.ids..])?);
        // A character cut in the middle ends in a replacement character.
        if reply.len() - self.ids >= Self::OPEN_IDS && !text.ends_with('\u{FFFD}') {
            self.settled.clone_from(&text);
            self.ids = reply.len();
        }
        Ok(text)
    }
}

/// The part of `text` after the first `emitted` bytes that is safe to send.
///
/// A character cut in the middle decodes to U+FFFD until its last byte
/// arrives, so a replacement character at the end is held back.
pub(crate) fn stable_tail(text: &str, emitted: usize) -> Option<&str> {
    let stable = text.trim_end_matches('\u{FFFD}');
    if stable.len() > emitted && stable.is_char_boundary(emitted) {
        Some(&stable[emitted..])
    } else {
        None
    }
}

/// Streams whole UTF-8 characters decoded from the growing token list of a
/// reply while holding back trailing incomplete byte sequences (`U+FFFD`).
#[derive(Default)]
pub(crate) struct ReplyChars {
    emitted: usize,
    incomplete: bool,
    stopped_by_text: bool,
}

impl ReplyChars {
    /// Emits any newly completed characters from `text` (the full decoded
    /// reply so far), calling `emit` once per token even when no new
    /// character is ready (`""`) so per-token timeout, disconnect, and stop
    /// checks still run. Returns `true` when `prompt` has halted.
    pub(crate) fn step(
        &mut self,
        text: &str,
        prompt: &crate::Prompt,
        emit: &mut impl FnMut(&str),
    ) -> bool {
        let stable = text.trim_end_matches('\u{FFFD}');
        let delta = if stable.len() > self.emitted && stable.is_char_boundary(self.emitted) {
            &stable[self.emitted..]
        } else {
            ""
        };
        self.emitted += delta.len();
        self.incomplete = text.len() > stable.len();
        emit(delta);
        self.stopped_by_text = crate::earliest_stop_text(stable, &prompt.stop_text).is_some();
        self.stopped_by_text || prompt.cancelled()
    }

    /// Flushes a single trailing replacement character at the end of a reply
    /// that stopped in the middle of a multi-byte character, unless a stop
    /// string already ended the reply at an earlier boundary.
    pub(crate) fn finish(&mut self, emit: &mut impl FnMut(&str)) {
        if self.incomplete && !self.stopped_by_text {
            self.incomplete = false;
            emit("\u{FFFD}");
        }
    }
}

/// Writes a reply as it grows, on a thread of its own. The tables of the
/// tokenizer are touched once per token, and when the memory is short the
/// system has paged them out, so the text of a token takes milliseconds that
/// the next step need not wait for.
///
/// Dropped before [`finish`](Self::finish), after an error, it still writes the
/// text up to there.
pub(crate) struct ReplyThread {
    /// `None` when no more ids come.
    ids: Option<mpsc::Sender<u32>>,
    thread: Option<JoinHandle<Written>>,
}

/// Why [`ReplyThread`] stopped before finishing a reply.
enum ReplyError {
    Decode(String),
    Io(std::io::Error),
}

/// The text of the whole reply, or what stopped it from being decoded or written.
type Written = std::result::Result<String, ReplyError>;

impl ReplyThread {
    /// # Errors
    /// When the system gives no thread.
    pub(crate) fn start(tokenizer: Arc<Tokenizer>, json: bool) -> Result<Self> {
        let (sender, ids) = mpsc::channel();
        let write = move || {
            let (mut reply, mut text) = (Vec::new(), String::new());
            let mut stream = ReplyText::default();
            let mut sent = 0;
            for id in ids {
                reply.push(id);
                let grown = stream
                    .text(&reply, |ids| Ok(tokenizer.decode(ids)?))
                    .map_err(|e| ReplyError::Decode(e.to_string()))?;
                if let Some(new) = stable_tail(&grown, sent) {
                    crate::stream_text(new, json).map_err(ReplyError::Io)?;
                    sent += new.len();
                }
                text = grown;
            }
            // A reply can end in the middle of a character.
            crate::stream_text(text.get(sent..).unwrap_or_default(), json)
                .map_err(ReplyError::Io)?;
            Ok(text)
        };
        let thread = std::thread::Builder::new()
            .name("reply-text".to_owned())
            .spawn(write)?;
        Ok(Self {
            ids: Some(sender),
            thread: Some(thread),
        })
    }

    /// Adds a token to the reply. False when the thread has ended, which it
    /// does early only on the error that [`finish`](Self::finish) returns.
    pub(crate) fn push(&self, id: u32) -> bool {
        self.ids.as_ref().is_some_and(|ids| ids.send(id).is_ok())
    }

    /// Waits until the reply is written and returns its text.
    ///
    /// # Errors
    /// When a token could not be decoded or stdout failed.
    pub(crate) fn finish(mut self) -> Result<String> {
        Self::finish_outcome(self.end())
    }

    fn finish_outcome(outcome: Option<std::thread::Result<Written>>) -> Result<String> {
        match outcome {
            Some(Ok(Ok(text))) => Ok(text),
            Some(Ok(Err(ReplyError::Decode(msg)))) => Err(unmet(msg)),
            Some(Ok(Err(ReplyError::Io(err)))) => Err(err.into()),
            Some(Err(_)) | None => Err(unmet("the thread that writes the reply panicked")),
        }
    }

    /// Waits for the thread, once.
    fn end(&mut self) -> Option<std::thread::Result<Written>> {
        self.ids = None;
        self.thread.take().map(JoinHandle::join)
    }
}

impl Drop for ReplyThread {
    fn drop(&mut self) {
        if let Some(Err(_) | Ok(Err(_))) = self.end() {
            log::warn!("the last text of a reply was not written");
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use std::path::Path;

    #[test]
    fn a_character_cut_in_the_middle_is_held_back() {
        // "ab" and the first byte of an emoji decode to "ab" and U+FFFD.
        assert_eq!(stable_tail("ab\u{FFFD}", 0), Some("ab"));
        assert_eq!(stable_tail("ab\u{FFFD}", 2), None);
        // The finished emoji follows once its last byte has arrived.
        assert_eq!(stable_tail("ab\u{1F44B}", 2), Some("\u{1F44B}"));
        assert_eq!(stable_tail("ab", 2), None);
    }

    #[test]
    fn a_dropped_thread_has_written_what_it_was_sent() {
        let json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json().to_string();
        let tokenizer = Tokenizer::from_json_text(Path::new("t.json"), &json, None).unwrap();
        let tokenizer = Arc::new(tokenizer);
        let ids = tokenizer.encode_continuation("cut off").unwrap();
        let thread = ReplyThread::start(tokenizer.clone(), true).unwrap();
        assert!(ids.iter().all(|&id| thread.push(id)));
        drop(thread);
        // The thread owns the other one until it ends.
        assert_eq!(Arc::strong_count(&tokenizer), 1);
    }

    #[test]
    fn a_growing_reply_has_the_text_of_a_decode_of_all_its_ids() {
        let json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json().to_string();
        let tokenizer = Tokenizer::from_json_text(Path::new("t.json"), &json, None).unwrap();
        // One id per byte, so characters of two, three and four bytes are cut.
        let text = "fn f(x: f32) -> f32 { x * 2.0 }\n\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{e9}\u{1f980} ok\n".repeat(6);
        let ids = tokenizer.encode_continuation(&text).unwrap();
        assert!(ids.len() > 4 * ReplyText::OPEN_IDS);
        let mut stream = ReplyText::default();
        for n in 1..=ids.len() {
            let grown = stream
                .text(&ids[..n], |ids| Ok(tokenizer.decode(ids)?))
                .unwrap();
            assert_eq!(grown, tokenizer.decode(&ids[..n]).unwrap(), "{n} ids");
        }
        assert_eq!(
            stream.text(&ids, |ids| Ok(tokenizer.decode(ids)?)).unwrap(),
            text
        );
        assert!(stream.ids + 2 * ReplyText::OPEN_IDS > ids.len());
    }

    #[test]
    fn a_reply_is_written_in_whole_characters() {
        let json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json().to_string();
        let tokenizer = Tokenizer::from_json_text(Path::new("t.json"), &json, None).unwrap();
        // One id per byte, so every step but the last cuts these characters.
        let text = "ok \u{1f60a}\u{e9}\u{938}\u{94d} fn \u{1f980}".repeat(9);
        let ids = tokenizer.encode_continuation(&text).unwrap();
        for end in [ids.len(), ids.len() - 1] {
            let mut stream = ReplyText::default();
            let (mut screen, mut grown) = (String::new(), String::new());
            for n in 1..=end {
                grown = stream
                    .text(&ids[..n], |ids| Ok(tokenizer.decode(ids)?))
                    .unwrap();
                if let Some(new) = stable_tail(&grown, screen.len()) {
                    assert!(!new.contains('\u{FFFD}'), "{n} ids: {new:?}");
                    screen.push_str(new);
                }
            }
            screen.push_str(&grown[screen.len()..]);
            assert_eq!(screen, tokenizer.decode(&ids[..end]).unwrap());
        }
    }

    #[test]
    fn the_reply_thread_returns_the_text_of_all_ids() {
        let json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json().to_string();
        let tokenizer = Tokenizer::from_json_text(Path::new("t.json"), &json, None).unwrap();
        let text = "let x = 1; // \u{e9}\u{1f980}\n".repeat(5);
        let ids = tokenizer.encode_continuation(&text).unwrap();
        let reply = ReplyThread::start(Arc::new(tokenizer), true).unwrap();
        assert!(ids.iter().all(|&id| reply.push(id)));
        assert_eq!(reply.finish().unwrap(), text);
    }

    fn prompt_with_stops(stops: &[&str]) -> crate::Prompt {
        crate::Prompt {
            ids: vec![1],
            stop: Vec::new(),
            stop_text: stops.iter().map(|s| (*s).to_owned()).collect(),
            cancel: None,
        }
    }

    #[test]
    fn reply_chars_streams_real_split_utf8_tokens_whole() {
        let json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json().to_string();
        let tokenizer = Tokenizer::from_json_text(Path::new("t.json"), &json, None).unwrap();
        let prompt = prompt_with_stops(&[]);

        for target in ["aéb", "a😊b", "中文"] {
            let ids = tokenizer.encode_continuation(target).unwrap();
            assert!(ids.len() > target.chars().count(), "expected split bytes");
            let mut chars = ReplyChars::default();
            let mut out = String::new();
            let mut calls = 0usize;
            for n in 1..=ids.len() {
                let text = tokenizer.decode(&ids[..n]).unwrap();
                let halted = chars.step(&text, &prompt, &mut |delta| {
                    assert!(!delta.contains('\u{FFFD}'), "partial leak in {target:?}");
                    out.push_str(delta);
                    calls += 1;
                });
                assert!(!halted);
            }
            chars.finish(&mut |delta| out.push_str(delta));
            assert_eq!(out, target);
            assert_eq!(calls, ids.len(), "emit must run once per token");
        }
    }

    #[test]
    fn reply_chars_handles_two_token_bpe_emoji_and_stop_word() {
        let mut json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
        let tokenizer_base =
            Tokenizer::from_json_text(Path::new("t.json"), &json.to_string(), None).unwrap();
        let emoji_ids = tokenizer_base.encode_continuation("😊").unwrap();
        assert_eq!(emoji_ids.len(), 4);
        let tok_name = |id: u32| tokenizer_base.id_to_token[&id].clone();
        let left_pair = format!("{} {}", tok_name(emoji_ids[0]), tok_name(emoji_ids[1]));
        let right_pair = format!("{} {}", tok_name(emoji_ids[2]), tok_name(emoji_ids[3]));
        let left_merged = format!("{}{}", tok_name(emoji_ids[0]), tok_name(emoji_ids[1]));
        let right_merged = format!("{}{}", tok_name(emoji_ids[2]), tok_name(emoji_ids[3]));
        let vocab = json["model"]["vocab"].as_object_mut().unwrap();
        let next = vocab.len() as u64;
        vocab.insert(left_merged, next.into());
        vocab.insert(right_merged, (next + 1).into());
        json["model"]["merges"] = serde_json::json!([left_pair, right_pair]);

        let tokenizer =
            Tokenizer::from_json_text(Path::new("t.json"), &json.to_string(), None).unwrap();
        let ids = tokenizer.encode_continuation("a😊END!").unwrap();
        assert_eq!(tokenizer.encode_continuation("😊").unwrap().len(), 2);

        let prompt = prompt_with_stops(&["END"]);
        let mut chars = ReplyChars::default();
        let mut out = String::new();
        let mut stopped_at = None;
        for n in 1..=ids.len() {
            let text = tokenizer.decode(&ids[..n]).unwrap();
            let halted = chars.step(&text, &prompt, &mut |delta| out.push_str(delta));
            if halted {
                stopped_at = Some(n);
                break;
            }
        }
        chars.finish(&mut |delta| out.push_str(delta));
        assert_eq!(stopped_at, Some(ids.len() - 1));
        assert_eq!(out, "a😊END");
    }

    #[test]
    fn reply_chars_emits_single_replacement_on_truncation_and_handles_mid_stream_invalid() {
        let prompt = prompt_with_stops(&[]);

        // Multiple trailing replacement chars (as ByteFallback emits) collapse to one at finish.
        let mut cut = ReplyChars::default();
        let mut out = String::new();
        for text in [
            "a",
            "a\u{FFFD}",
            "a\u{FFFD}\u{FFFD}",
            "a\u{FFFD}\u{FFFD}\u{FFFD}",
        ] {
            assert!(!cut.step(text, &prompt, &mut |d| out.push_str(d)));
        }
        assert_eq!(out, "a");
        cut.finish(&mut |d| out.push_str(d));
        assert_eq!(out, "a\u{FFFD}");

        // A literal or abandoned replacement followed by a valid character emits once settled.
        let mut mid = ReplyChars::default();
        let mut mid_out = String::new();
        assert!(!mid.step("a\u{FFFD}", &prompt, &mut |d| mid_out.push_str(d)));
        assert_eq!(mid_out, "a");
        assert!(!mid.step("a\u{FFFD}b", &prompt, &mut |d| mid_out.push_str(d)));
        mid.finish(&mut |d| mid_out.push_str(d));
        assert_eq!(mid_out, "a\u{FFFD}b");

        // A stop string split across tokens with a trailing partial byte emits no U+FFFD.
        let stop_prompt = prompt_with_stops(&["END"]);
        let mut stopped = ReplyChars::default();
        let mut stop_out = String::new();
        assert!(!stopped.step("a😊", &stop_prompt, &mut |d| stop_out.push_str(d)));
        assert!(!stopped.step("a😊EN", &stop_prompt, &mut |d| stop_out.push_str(d)));
        assert!(
            stopped.step("a😊END\u{FFFD}", &stop_prompt, &mut |d| stop_out
                .push_str(d))
        );
        stopped.finish(&mut |d| stop_out.push_str(d));
        assert_eq!(stop_out, "a😊END");
    }

    #[test]
    fn finish_outcome_maps_decode_to_unmet_and_io_to_runtime_error() {
        let decode_err =
            ReplyThread::finish_outcome(Some(Ok(Err(ReplyError::Decode("bad id".to_owned())))))
                .unwrap_err();
        assert_eq!(
            crate::Exit::for_error(decode_err.as_ref()),
            crate::Exit::Unmet
        );

        let io_err = ReplyThread::finish_outcome(Some(Ok(Err(ReplyError::Io(
            std::io::Error::new(std::io::ErrorKind::StorageFull, "disk full"),
        )))))
        .unwrap_err();
        assert_eq!(
            crate::Exit::for_error(io_err.as_ref()),
            crate::Exit::RuntimeError
        );
    }
}
