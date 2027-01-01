//! Tokenizer for LFM2.5 models
//!
//! Loads and uses the tokenizer.json from the model directory.

use ferrotensor_backend::{TopAsk, TopRow};
use serde::Deserialize;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer as _};

/// Chat prompt format detected from a tokenizer's special tokens.
///
/// The formatted text never holds the beginning-of-text token:
/// [`Tokenizer::encode_templated`] adds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `<|im_start|>{role}\n{text}<|im_end|>\n` (SmolLM2, Qwen2, Qwen3, LFM2).
    ChatMl,
    /// `<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>`
    /// (Llama 3 Instruct). The templates of 3.1 and 3.2 also always write a
    /// system header with "Cutting Knowledge Date" and "Today Date"; this one
    /// writes a system header only for a given system message, so the prompt
    /// is not equal to theirs.
    Llama3,
    /// `<|system|>\n{sys}</s>\n<|user|>\n{u}</s>\n<|assistant|>\n`, detected
    /// only when `<|user|>` and `<|assistant|>` are tokens of the vocabulary.
    /// The published TinyLlama-Chat and Zephyr tokenizers hold them as plain
    /// text, so they are not detected.
    Zephyr,
    /// `[INST] {user}[/INST] {assistant}</s>`, with the system text before the
    /// last user message (Mistral Instruct v0.3, the first with an `[INST]`
    /// token).
    Mistral,
}

impl ChatTemplate {
    /// Human-readable template name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ChatMl => "ChatML",
            Self::Llama3 => "Llama 3",
            Self::Zephyr => "Zephyr",
            Self::Mistral => "Mistral",
        }
    }

    /// Short identifier stored in adapter metadata.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ChatMl => "chatml",
            Self::Llama3 => "llama3",
            Self::Zephyr => "zephyr",
            Self::Mistral => "mistral",
        }
    }

    /// Parses a template identifier written by [`slug`](Self::slug).
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            "chatml" => Some(Self::ChatMl),
            "llama3" => Some(Self::Llama3),
            "zephyr" => Some(Self::Zephyr),
            "mistral" => Some(Self::Mistral),
            _ => None,
        }
    }

    /// Jinja chat template matching [`format_messages`](Self::format_messages)
    /// and [`Tokenizer::encode_templated`] for `tokenizer_config.json` and GGUF
    /// `tokenizer.chat_template`.
    #[must_use]
    pub const fn jinja(self) -> &'static str {
        match self {
            Self::ChatMl => {
                "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}"
            }
            Self::Llama3 => {
                "{{ bos_token }}{% for message in messages %}{{'<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] + '<|eot_id|>'}}{% endfor %}{% if add_generation_prompt %}{{'<|start_header_id|>assistant<|end_header_id|>\\n\\n'}}{% endif %}"
            }
            Self::Zephyr => {
                "{{ bos_token }}{% for message in messages %}{{'<|' + message['role'] + '|>\\n' + message['content'] + '</s>\\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|assistant|>\\n'}}{% endif %}"
            }
            Self::Mistral => {
                "{{ bos_token }}{% set ns = namespace(sys='', has_sys=false, last_user=-1) %}{%- for m in messages -%}{%- if m['role'] == 'system' -%}{%- if ns.has_sys -%}{%- set ns.sys = ns.sys + '\\n\\n' + m['content'] -%}{%- else -%}{%- set ns.sys = m['content'] -%}{%- endif -%}{%- set ns.has_sys = true -%}{%- endif -%}{%- if m['role'] == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}{%- endfor -%}{%- for m in messages -%}{%- if m['role'] == 'user' and loop.index0 == ns.last_user and ns.has_sys -%}{{'[INST] ' + ns.sys + '\\n\\n' + m['content'] + '[/INST]'}}{%- elif m['role'] == 'user' -%}{{'[INST] ' + m['content'] + '[/INST]'}}{%- elif m['role'] == 'assistant' -%}{{' ' + m['content'] + '</s>'}}{%- endif -%}{%- endfor -%}"
            }
        }
    }

    /// Like [`jinja`](Self::jinja), prepending `{{ bos_token }}` for ChatML
    /// when the tokenizer's post-processor adds BOS during training.
    #[must_use]
    pub const fn jinja_with_bos(self, prepend_bos: bool) -> &'static str {
        match (self, prepend_bos) {
            (Self::ChatMl, true) => {
                "{{ bos_token }}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}"
            }
            _ => self.jinja(),
        }
    }

    /// Special token that ends an assistant turn in this template.
    #[must_use]
    pub const fn stop_token(self) -> &'static str {
        match self {
            Self::ChatMl => "<|im_end|>",
            Self::Llama3 => "<|eot_id|>",
            Self::Zephyr | Self::Mistral => "</s>",
        }
    }

    /// Formats `(role, text)` messages (`"system"`, `"user"`, `"assistant"`)
    /// ending with the open assistant header so the model continues as the
    /// assistant.
    #[must_use]
    pub fn format_messages(self, messages: &[(&str, &str)]) -> String {
        let mut prompt = String::new();
        match self {
            Self::ChatMl => {
                for &(role, text) in messages {
                    prompt.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
                }
                prompt.push_str("<|im_start|>assistant\n");
            }
            Self::Llama3 => {
                for &(role, text) in messages {
                    prompt.push_str(&format!(
                        "<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>"
                    ));
                }
                prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            Self::Zephyr => {
                for &(role, text) in messages {
                    prompt.push_str(&format!("<|{role}|>\n{text}</s>\n"));
                }
                prompt.push_str("<|assistant|>\n");
            }
            Self::Mistral => {
                let system: Vec<&str> = messages
                    .iter()
                    .filter(|(role, _)| *role == "system")
                    .map(|&(_, text)| text)
                    .collect();
                let last_user = messages.iter().rposition(|&(role, _)| role == "user");
                for (at, &(role, text)) in messages.iter().enumerate() {
                    match role {
                        "user" if Some(at) == last_user && !system.is_empty() => {
                            let system = system.join("\n\n");
                            prompt.push_str(&format!("[INST] {system}\n\n{text}[/INST]"));
                        }
                        "user" => prompt.push_str(&format!("[INST] {text}[/INST]")),
                        "assistant" => prompt.push_str(&format!(" {text}</s>")),
                        _ => {}
                    }
                }
            }
        }
        prompt
    }

    /// Formats an optional system turn and alternating user/assistant turns
    /// (user first) ending with the open assistant header.
    #[must_use]
    pub fn format_conversation(self, system: Option<&str>, turns: &[impl AsRef<str>]) -> String {
        let mut msgs: Vec<(&str, &str)> =
            Vec::with_capacity(turns.len() + usize::from(system.is_some()));
        if let Some(sys) = system {
            msgs.push(("system", sys));
        }
        for (i, turn) in turns.iter().enumerate() {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            msgs.push((role, turn.as_ref()));
        }
        self.format_messages(&msgs)
    }
}

/// Wraps a Hugging Face `tokenizer.json` with special-token ids.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// Token string to id.
    pub vocab: HashMap<String, u32>,
    /// Id to token string.
    pub id_to_token: HashMap<u32, String>,
    /// Beginning-of-sequence token id: the `bos_token` of the
    /// `tokenizer_config.json` beside `tokenizer.json` when it names one,
    /// else `<|im_start|>`, else `<s>`, else `<|begin_of_text|>`, else 1.
    pub bos_token_id: u32,
    /// End-of-sequence token id: the `eos_token` of `tokenizer_config.json`
    /// when it names a token in the vocabulary, else `<|im_end|>`, `</s>`,
    /// `<|eot_id|>`, `<|endoftext|>`, or `<|end|>`, else the first
    /// in-vocabulary `eos_token_id` in `config.json` (when loaded via
    /// [`from_file`](Self::from_file) or
    /// [`from_json_text_with_config`](Self::from_json_text_with_config)),
    /// else 2.
    pub eos_token_id: u32,
    /// Padding token id.
    pub pad_token_id: u32,
    /// Underlying Hugging Face tokenizer; `None` only for a `tokenizer.json`
    /// that is a plain `model.vocab` map with no model `type`, which encodes
    /// with the whitespace and character reader of [`Tokenizer::encode`].
    pub hf_tokenizer: Option<Arc<tokenizers::Tokenizer>>,
    /// The model's own released Jinja chat template and its source text, from
    /// `chat_template.jinja`, `tokenizer_config.json`, or GGUF metadata.
    released_template: Option<(crate::chat_template::ChatTemplate, String)>,
    released_stop_strings: Vec<String>,
    released_eos_str: Option<String>,
    prepended_bos: Option<(u32, String)>,
    /// Explicit `add_bos_token` setting from `tokenizer_config.json`, if set.
    add_bos_token: Option<bool>,
    /// Whether `tokenizer_config.json` names a `bos_token` of the vocabulary
    /// (`true`) or says `null` (`false`); `None` when it says neither, and
    /// `bos_token_id` is a guess.
    has_bos: Option<bool>,
}

/// Largest `tokenizer.json` the loader will read (real ones are well under 100 MB).
const MAX_TOKENIZER_FILE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Deserialize)]
struct TokenizerJson {
    model: TokenizerModel,
}

#[derive(Deserialize)]
struct TokenizerModel {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    vocab: HashMap<String, u32>,
}

type EncodedWithOffsets = (Vec<u32>, Vec<(usize, usize)>);

impl Tokenizer {
    /// Load tokenizer from tokenizer.json
    ///
    /// Fails, with a message naming the file, if it or the
    /// `tokenizer_config.json` beside it is not a regular file, is too large
    /// or is not valid, or if the vocabulary is empty.
    /// A file the Hugging Face reader refuses is read as a plain `model.vocab`
    /// map only when its model names no `type`; a typed model the Hugging Face
    /// reader refuses is an error, not a silent switch to the plain reader.
    /// In the plain reader two tokens sharing one id are rejected; gaps
    /// between ids are fine.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path = path.as_ref();
        let file = crate::open_regular_file(path, Some(MAX_TOKENIZER_FILE_BYTES))
            .map_err(|e| format!("Failed to read tokenizer.json: {e}"))?;
        let config_text = read_sibling_text(path, "tokenizer_config.json")?;
        let model_config_text = read_sibling_text(path, "config.json").ok().flatten();
        let jinja_text = match read_sibling_text(path, "chat_template.jinja") {
            Ok(text) => text,
            Err(e) => {
                eprintln!(
                    "warning: cannot read chat_template.jinja of {}: {e}",
                    path.display()
                );
                None
            }
        };
        let mut content = String::new();
        std::io::Read::read_to_string(&mut std::io::BufReader::new(file), &mut content)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        Self::from_json_text_with_config_and_templates(
            path,
            &content,
            config_text.as_deref(),
            model_config_text.as_deref(),
            jinja_text.as_deref(),
            None,
            None,
        )
    }

    /// Loads a tokenizer from the text of a `tokenizer.json` that `origin`
    /// names in messages, and the text of its `tokenizer_config.json` when
    /// there is one. Fails as [`from_file`](Self::from_file) does, for text
    /// that is not valid or too large.
    pub fn from_json_text(
        origin: &Path,
        tokenizer_json: &str,
        tokenizer_config: Option<&str>,
    ) -> Result<Self, String> {
        Self::from_json_text_with_config_and_templates(
            origin,
            tokenizer_json,
            tokenizer_config,
            None,
            None,
            None,
            None,
        )
    }

    /// Loads a tokenizer from the text of `tokenizer.json`, optional
    /// `tokenizer_config.json`, and optional `config.json` (used as fallback
    /// for `eos_token_id` when `tokenizer_config.json` is absent or names a
    /// token outside the vocabulary).
    pub fn from_json_text_with_config(
        origin: &Path,
        tokenizer_json: &str,
        tokenizer_config: Option<&str>,
        model_config: Option<&str>,
    ) -> Result<Self, String> {
        Self::from_json_text_with_config_and_templates(
            origin,
            tokenizer_json,
            tokenizer_config,
            model_config,
            None,
            None,
            None,
        )
    }

    /// Loads a tokenizer from `tokenizer.json` text with optional
    /// `tokenizer_config.json`, standalone `chat_template.jinja`, fallback
    /// template text (such as GGUF `tokenizer.chat_template`), and fallback
    /// `add_bos_token` setting (such as GGUF `tokenizer.ggml.add_bos_token`).
    pub fn from_json_text_with_templates(
        origin: &Path,
        tokenizer_json: &str,
        tokenizer_config: Option<&str>,
        chat_template_jinja: Option<&str>,
        fallback_chat_template: Option<&str>,
        fallback_add_bos_token: Option<bool>,
    ) -> Result<Self, String> {
        Self::from_json_text_with_config_and_templates(
            origin,
            tokenizer_json,
            tokenizer_config,
            None,
            chat_template_jinja,
            fallback_chat_template,
            fallback_add_bos_token,
        )
    }

    /// Loads a tokenizer from `tokenizer.json` text with optional
    /// `tokenizer_config.json`, `config.json`, standalone
    /// `chat_template.jinja`, fallback template text (such as GGUF
    /// `tokenizer.chat_template`), and fallback `add_bos_token` setting (such
    /// as GGUF `tokenizer.ggml.add_bos_token`).
    pub fn from_json_text_with_config_and_templates(
        origin: &Path,
        tokenizer_json: &str,
        tokenizer_config: Option<&str>,
        model_config: Option<&str>,
        chat_template_jinja: Option<&str>,
        fallback_chat_template: Option<&str>,
        fallback_add_bos_token: Option<bool>,
    ) -> Result<Self, String> {
        if tokenizer_json.len() as u64 > MAX_TOKENIZER_FILE_BYTES {
            return Err(format!("{}: file is too large", origin.display()));
        }
        let (mut specials, add_bos_token) = match tokenizer_config {
            Some(text) => declared_specials_and_flag_from(text).map_err(|e| {
                format!(
                    "Failed to parse tokenizer_config.json of {}: {e}",
                    origin.display()
                )
            })?,
            None => (DeclaredSpecials::default(), None),
        };
        if let Some(text) = model_config {
            specials.config_eos_ids = config_eos_token_ids_from(text);
        }
        let released_template = match crate::chat_template::ChatTemplate::from_texts(
            chat_template_jinja,
            tokenizer_config,
            fallback_chat_template,
        ) {
            Ok(template) => template,
            Err(e) => {
                eprintln!(
                    "warning: cannot parse chat template of {}: {e}",
                    origin.display()
                );
                None
            }
        };
        let mut tok = Self::from_json(origin, tokenizer_json, &specials)?;
        tok.released_template = released_template;
        tok.cache_released_stop_strings();
        tok.add_bos_token = add_bos_token.or(fallback_add_bos_token);
        tok.has_bos = match &specials.bos {
            Some(token) => tok.vocab.contains_key(token).then_some(true),
            None => specials.no_bos.then_some(false),
        };
        Ok(tok)
    }

    fn from_json(path: &Path, content: &str, specials: &DeclaredSpecials) -> Result<Self, String> {
        let hf_error = match content.parse::<tokenizers::Tokenizer>() {
            Ok(hf_tokenizer) => {
                return Self::from_hf_tokenizer(path, hf_tokenizer, specials);
            }
            Err(e) => e,
        };

        // Newer files (Qwen3) store each merge as a `["left", "right"]` pair,
        // which the pinned `tokenizers` reader refuses; read them as "left right".
        if let Some(hf_tokenizer) = read_with_pair_merges(content) {
            return Self::from_hf_tokenizer(path, hf_tokenizer, specials);
        }

        let parsed: TokenizerJson = serde_json::from_str(content)
            .map_err(|e| format!("Failed to parse {}: {}", path.display(), e))?;
        if let Some(kind) = parsed.model.kind {
            return Err(format!(
                "{}: cannot load the {kind} tokenizer: {hf_error}",
                path.display()
            ));
        }

        let vocab = parsed.model.vocab;
        if vocab.is_empty() {
            return Err(format!("{}: tokenizer vocabulary is empty", path.display()));
        }
        let mut id_to_token: HashMap<u32, String> = HashMap::with_capacity(vocab.len());
        for (token, &id) in &vocab {
            if id_to_token.insert(id, token.clone()).is_some() {
                return Err(format!(
                    "{}: token id {id} is used by more than one token",
                    path.display()
                ));
            }
        }

        let bos_token_id = *specials
            .bos
            .as_deref()
            .and_then(|token| vocab.get(token))
            .or_else(|| vocab.get("<|im_start|>"))
            .or_else(|| vocab.get("<s>"))
            .or_else(|| vocab.get("<|begin_of_text|>"))
            .unwrap_or(&1);
        let eos_token_id = specials
            .eos
            .as_deref()
            .and_then(|token| vocab.get(token).copied())
            .or_else(|| vocab.get("<|im_end|>").copied())
            .or_else(|| vocab.get("</s>").copied())
            .or_else(|| vocab.get("<|eot_id|>").copied())
            .or_else(|| vocab.get("<|endoftext|>").copied())
            .or_else(|| vocab.get("<|end|>").copied())
            .or_else(|| {
                specials
                    .config_eos_ids
                    .iter()
                    .copied()
                    .find(|id| id_to_token.contains_key(id))
            })
            .unwrap_or(2);
        let pad_token_id = *vocab.get("<pad>").unwrap_or(&0);

        Ok(Self {
            vocab,
            id_to_token,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            has_bos: None,
            hf_tokenizer: None,
            released_template: None,
            released_stop_strings: Vec::new(),
            released_eos_str: None,
            prepended_bos: None,
            add_bos_token: None,
        })
    }

    /// The tokenizer around a parsed Hugging Face tokenizer, with the special
    /// ids found by name.
    fn from_hf_tokenizer(
        path: &Path,
        mut hf_tokenizer: tokenizers::Tokenizer,
        specials: &DeclaredSpecials,
    ) -> Result<Self, String> {
        let _ = hf_tokenizer.with_truncation(None);
        let vocab = hf_tokenizer.get_vocab(true);
        if vocab.is_empty() {
            return Err(format!("{}: tokenizer vocabulary is empty", path.display()));
        }
        let id_to_token: HashMap<u32, String> =
            vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
        let bos_token_id = specials
            .bos
            .as_deref()
            .and_then(|token| hf_tokenizer.token_to_id(token))
            .or_else(|| hf_tokenizer.token_to_id("<|im_start|>"))
            .or_else(|| hf_tokenizer.token_to_id("<s>"))
            .or_else(|| hf_tokenizer.token_to_id("<|begin_of_text|>"))
            .unwrap_or(1);
        let eos_token_id = specials
            .eos
            .as_deref()
            .and_then(|token| hf_tokenizer.token_to_id(token))
            .or_else(|| hf_tokenizer.token_to_id("<|im_end|>"))
            .or_else(|| hf_tokenizer.token_to_id("</s>"))
            // Llama 3, GPT-2, and Phi-3 lack the markers above; id 2 can be a text token.
            .or_else(|| hf_tokenizer.token_to_id("<|eot_id|>"))
            .or_else(|| hf_tokenizer.token_to_id("<|endoftext|>"))
            .or_else(|| hf_tokenizer.token_to_id("<|end|>"))
            .or_else(|| {
                specials
                    .config_eos_ids
                    .iter()
                    .copied()
                    .find(|id| id_to_token.contains_key(id))
            })
            .unwrap_or(2);
        let pad_token_id = hf_tokenizer.token_to_id("<pad>").unwrap_or(0);

        let mut tok = Self {
            vocab,
            id_to_token,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            has_bos: None,
            hf_tokenizer: Some(Arc::new(hf_tokenizer)),
            released_template: None,
            released_stop_strings: Vec::new(),
            released_eos_str: None,
            prepended_bos: None,
            add_bos_token: None,
        };
        tok.prepended_bos = tok.detect_prepended_bos();
        if specials.bos.is_none() {
            if let Some((bos_id, _)) = tok.prepended_bos {
                tok.bos_token_id = bos_id;
            }
        }
        Ok(tok)
    }

    /// The token that stands for an empty text: bos, or eos when the tokenizer
    /// has no bos.
    ///
    /// `tokenizer_config.json` decides. When it does not mention a `bos_token`,
    /// [`bos_token_id`](Self::bos_token_id) counts if its text is a usual bos.
    /// `<|im_start|>` is not one: it starts a message, and Qwen has it in the
    /// vocabulary without a bos.
    pub fn prefix_token_id(&self) -> u32 {
        let has_bos = self.has_bos.unwrap_or_else(|| {
            matches!(
                self.id_to_token.get(&self.bos_token_id).map(String::as_str),
                Some("<s>" | "<bos>" | "<|begin_of_text|>" | "<|endoftext|>")
            )
        });
        if has_bos {
            self.bos_token_id
        } else {
            self.eos_token_id
        }
    }

    /// Encode text to token IDs, adding the tokenizer's special tokens
    /// (e.g. a leading BOS) when it defines any.
    ///
    /// # Errors
    ///
    /// If the Hugging Face tokenizer fails to encode the text.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.encode_with(text, true)
    }

    /// Encode text without adding special tokens; use this for text that
    /// continues a sequence (an SFT response after its prompt).
    ///
    /// # Errors
    ///
    /// If the Hugging Face tokenizer fails to encode the text.
    pub fn encode_continuation(&self, text: &str) -> Result<Vec<u32>, String> {
        self.encode_with(text, false)
    }

    fn encode_with(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        self.encode_with_offsets(text, add_special_tokens)
            .map(|(ids, _)| ids)
    }

    fn encode_with_offsets(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<EncodedWithOffsets, String> {
        if let Some(tokenizer) = &self.hf_tokenizer {
            return tokenizer
                .encode(text, add_special_tokens)
                .map(|encoding| (encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()))
                .map_err(|e| format!("tokenizer cannot encode the text: {e}"));
        }

        let mut tokens = Vec::new();
        let mut offsets = Vec::new();
        if add_special_tokens {
            tokens.push(self.bos_token_id);
            offsets.push((0, 0));
        }

        // A plain `model.vocab` map has no merges: whole words, then the
        // word after a space, then single characters, then `<unk>`.
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && text[i..].chars().next().is_some_and(char::is_whitespace) {
                i += text[i..].chars().next().map_or(1, char::len_utf8);
            }
            if i >= bytes.len() {
                break;
            }
            let start = i;
            while i < bytes.len() && !text[i..].chars().next().is_some_and(char::is_whitespace) {
                i += text[i..].chars().next().map_or(1, char::len_utf8);
            }
            let word = &text[start..i];
            if let Some(&id) = self.vocab.get(word) {
                tokens.push(id);
                offsets.push((start, i));
            } else if let Some(&id) = self.vocab.get(&format!("Ġ{word}")) {
                tokens.push(id);
                offsets.push((start, i));
            } else {
                let mut pos = start;
                for c in word.chars() {
                    let end = pos + c.len_utf8();
                    if let Some(&id) = self.vocab.get(&c.to_string()) {
                        tokens.push(id);
                    } else {
                        tokens.push(self.vocab.get("<unk>").copied().unwrap_or(0));
                    }
                    offsets.push((pos, end));
                    pos = end;
                }
            }
        }

        Ok((tokens, offsets))
    }

    /// Decode token IDs back to text.
    ///
    /// # Errors
    ///
    /// If the Hugging Face tokenizer fails to decode the ids.
    pub fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        if let Some(tokenizer) = &self.hf_tokenizer {
            return tokenizer
                .decode(tokens, true)
                .map_err(|e| format!("tokenizer cannot decode {} ids: {e}", tokens.len()));
        }

        let mut result = String::new();
        for &id in tokens {
            if id == self.bos_token_id || id == self.eos_token_id || id == self.pad_token_id {
                continue;
            }
            if let Some(token) = self.id_to_token.get(&id) {
                // Handle Ġ prefix (space before word)
                if let Some(word) = token.strip_prefix('Ġ') {
                    if !result.is_empty() {
                        result.push(' ');
                    }
                    result.push_str(word);
                } else {
                    result.push_str(token);
                }
            }
        }
        Ok(result)
    }

    /// Detects the chat template this tokenizer's special tokens support:
    /// ChatML, Llama 3, Zephyr or Mistral, in that order. A vocabulary with
    /// `<|end|>` beside the Zephyr markers (Phi-3) is not supported. The
    /// markers of the last three must also encode to their own ids: a marker
    /// that is only listed in the vocabulary would reach the model as text.
    #[must_use]
    pub fn chat_template(&self) -> Option<ChatTemplate> {
        let listed = |tok: &str| self.vocab.contains_key(tok);
        if listed("<|im_start|>") && listed("<|im_end|>") {
            return Some(ChatTemplate::ChatMl);
        }
        let has = |tok: &str| {
            self.hf_tokenizer.is_some()
                && self.vocab.get(tok).is_some_and(|&id| {
                    self.encode_continuation(tok)
                        .is_ok_and(|ids| ids.as_slice() == [id])
                })
        };
        // `encode_templated` starts a prompt with the BOS token, so each needs one.
        if has("<|begin_of_text|>")
            && has("<|start_header_id|>")
            && has("<|end_header_id|>")
            && has("<|eot_id|>")
        {
            Some(ChatTemplate::Llama3)
        } else if has("<|user|>") && has("<|assistant|>") && has("<s>") && has("</s>") {
            // Phi-3 has these markers too but ends its turns with `<|end|>`.
            (!listed("<|end|>")).then_some(ChatTemplate::Zephyr)
        } else if has("[INST]") && has("[/INST]") && has("<s>") && has("</s>") {
            Some(ChatTemplate::Mistral)
        } else {
            None
        }
    }

    /// Whether the model provided its own Jinja chat template via
    /// `chat_template.jinja`, `tokenizer_config.json`, or GGUF metadata.
    #[must_use]
    pub fn has_released_chat_template(&self) -> bool {
        self.released_template.is_some()
    }

    /// Whether the tokenizer has either a released Jinja chat template or
    /// recognizable special-token markers for a built-in template.
    #[must_use]
    pub fn has_any_chat_template(&self) -> bool {
        self.released_template.is_some() || self.chat_template().is_some()
    }

    fn released_eos_if_used(&self) -> Option<(u32, String)> {
        let (template, source) = self.released_template.as_ref()?;
        let eos_str = template
            .token_value("eos_token")
            .or_else(|| self.id_to_token(self.eos_token_id))?;
        if eos_str.is_empty() || (!template.uses_eos_token() && !source.contains(eos_str)) {
            return None;
        }
        let eos_id = self
            .vocab
            .get(eos_str)
            .copied()
            .unwrap_or(self.eos_token_id);
        Some((eos_id, eos_str.to_string()))
    }

    /// Stop token ids mentioned as turn-closing markers or via `eos_token` in
    /// the released Jinja chat template that exist as single tokens in this
    /// vocabulary.
    #[must_use]
    pub fn released_chat_stop_tokens(&self) -> Vec<u32> {
        let Some((_, source)) = &self.released_template else {
            return Vec::new();
        };
        let mut ids = Vec::new();
        for marker in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|eot|>",
            "<|end|>",
            "<|EOT|>",
            "</s>",
            "<end_of_turn>",
            "<|end_of_turn|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "<|return|>",
            "<｜end▁of▁sentence｜>",
        ] {
            if source.contains(marker) {
                if let Some(&id) = self.vocab.get(marker) {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
        }
        if let Some((eos_id, _)) = self.released_eos_if_used() {
            if !ids.contains(&eos_id) {
                ids.push(eos_id);
            }
        }
        ids
    }

    /// Renders `(role, content)` pairs using the model's released Jinja chat
    /// template (mapping `"developer"` to `"system"` when the template does not
    /// check for `"developer"`), returning `Ok(None)` when no released template
    /// is loaded.
    ///
    /// # Errors
    /// If the released template refuses the messages or fails to render.
    pub fn render_released_messages(
        &self,
        messages: &[(&str, &str)],
    ) -> Result<Option<String>, String> {
        self.render_released_messages_with(messages, true)
    }

    fn split_think_block(text: &str) -> Option<(&str, &str)> {
        let after_open = text.trim_start().strip_prefix("<think>")?;
        let (reasoning, after_close) = after_open.split_once("</think>")?;
        Some((
            reasoning.trim_matches(['\r', '\n']),
            after_close.trim_start_matches(['\r', '\n']),
        ))
    }

    fn template_reads_reasoning_content(source: &str) -> bool {
        source.contains(".reasoning_content")
            || source.contains("'reasoning_content'")
            || source.contains("\"reasoning_content\"")
    }

    fn released_template_args(
        &self,
        messages: &[(&str, &str)],
    ) -> Option<(
        &crate::chat_template::ChatTemplate,
        crate::chat_template::Value,
    )> {
        use crate::chat_template::Value;
        let (template, source) = self.released_template.as_ref()?;
        let knows_dev = template.handles_developer_role();
        let reads_rc = Self::template_reads_reasoning_content(source);
        let list = messages
            .iter()
            .map(|&(role, content)| {
                let role = if role == "developer" && !knows_dev {
                    "system"
                } else {
                    role
                };
                if role == "assistant" && reads_rc {
                    if let Some((reasoning, answer)) = Self::split_think_block(content) {
                        return Value::dict([
                            ("role", Value::str(role)),
                            ("content", Value::str(answer)),
                            ("reasoning_content", Value::str(reasoning)),
                        ]);
                    }
                }
                Value::dict([("role", Value::str(role)), ("content", Value::str(content))])
            })
            .collect();
        Some((template, Value::list(list)))
    }

    fn released_template_extra(
        add_generation_prompt: bool,
    ) -> Vec<(String, crate::chat_template::Value)> {
        if add_generation_prompt {
            Vec::new()
        } else {
            vec![(
                "add_generation_prompt".to_string(),
                crate::chat_template::Value::Bool(false),
            )]
        }
    }

    /// Like [`render_released_messages`](Self::render_released_messages), with
    /// an explicit `add_generation_prompt` flag for rendering completed turns.
    ///
    /// # Errors
    /// If the released template refuses the messages or fails to render.
    pub fn render_released_messages_with(
        &self,
        messages: &[(&str, &str)],
        add_generation_prompt: bool,
    ) -> Result<Option<String>, String> {
        let Some((template, list)) = self.released_template_args(messages) else {
            return Ok(None);
        };
        template
            .render(
                list,
                None,
                Self::released_template_extra(add_generation_prompt),
            )
            .map(Some)
            .map_err(|e| format!("chat template error: {e}"))
    }

    fn cache_released_stop_strings(&mut self) {
        self.released_stop_strings.clear();
        self.released_eos_str = None;
        let Some((template, _)) = &self.released_template else {
            return;
        };
        let mut stops = Vec::new();
        let mut push_unique = |s: &str| {
            if !s.is_empty() && !stops.iter().any(|existing: &String| existing == s) {
                stops.push(s.to_string());
            }
        };
        for id in self.released_chat_stop_tokens() {
            if let Some(tok) = self.id_to_token(id) {
                push_unique(tok);
            }
        }
        if let Some((_, eos)) = self.released_eos_if_used() {
            push_unique(&eos);
        }
        self.released_eos_str = template
            .token_value("eos_token")
            .map(str::to_string)
            .or_else(|| self.id_to_token(self.eos_token_id).map(str::to_string));
        self.released_stop_strings = stops;
    }

    fn strip_released_turn_trailing_sep<'a>(&self, text: &'a str) -> &'a str {
        if self.released_stop_strings.is_empty() {
            return text;
        }
        if let Some(eos) = self.released_eos_str.as_deref().filter(|e| !e.is_empty()) {
            if let Some(before_eos) = text.strip_suffix(eos) {
                let trimmed = before_eos.trim_end_matches(['\r', '\n']);
                if self
                    .released_stop_strings
                    .iter()
                    .any(|st| st != eos && trimmed.ends_with(st.as_str()))
                {
                    return trimmed;
                }
            }
        }
        let trimmed = text.trim_end_matches(['\r', '\n']);
        if trimmed.len() < text.len()
            && self
                .released_stop_strings
                .iter()
                .any(|st| trimmed.ends_with(st.as_str()))
        {
            return trimmed;
        }
        text
    }

    fn render_released_messages_with_spans(
        &self,
        messages: &[(&str, &str)],
        add_generation_prompt: bool,
    ) -> Result<Option<(String, crate::chat_template::MessageSpans)>, String> {
        let Some((template, list)) = self.released_template_args(messages) else {
            return Ok(None);
        };
        template
            .render_with_message_spans(
                list,
                None,
                Self::released_template_extra(add_generation_prompt),
            )
            .map(Some)
            .map_err(|e| format!("chat template error: {e}"))
    }

    /// Encodes text rendered by a released Jinja chat template.
    ///
    /// # Errors
    /// If the Hugging Face tokenizer fails to encode the prompt.
    pub fn encode_released_prompt(&self, rendered: &str) -> Result<Vec<u32>, String> {
        self.encode_released_prompt_with_offsets(rendered)
            .map(|(ids, _)| ids)
    }

    fn encode_released_prompt_with_offsets(
        &self,
        rendered: &str,
    ) -> Result<EncodedWithOffsets, String> {
        match self.add_bos_token {
            Some(true) => {
                let (mut ids, mut offsets) = self.encode_with_offsets(rendered, false)?;
                if ids.first() != Some(&self.bos_token_id) {
                    ids.insert(0, self.bos_token_id);
                    offsets.insert(0, (0, 0));
                }
                Ok((ids, offsets))
            }
            Some(false) => self.encode_with_offsets(rendered, false),
            None => {
                if self.hf_tokenizer.is_some() {
                    let (mut ids, mut offsets) = self.encode_with_offsets(rendered, true)?;
                    if let Some((bos_id, _)) = self.prepended_bos_token() {
                        if ids.first() == Some(&bos_id) && offsets.first() == Some(&(0, 0)) {
                            if let Some(first_text) = offsets.iter().position(|&o| o != (0, 0)) {
                                if ids[first_text] == bos_id {
                                    let drop_idx = if first_text == 1 { 0 } else { first_text };
                                    ids.remove(drop_idx);
                                    offsets.remove(drop_idx);
                                }
                            }
                        }
                    }
                    Ok((ids, offsets))
                } else {
                    self.encode_with_offsets(rendered, false)
                }
            }
        }
    }

    /// Encodes `(role, content)` pairs using the model's released Jinja chat
    /// template when present, returning `Ok(None)` otherwise.
    ///
    /// # Errors
    /// If the template fails to render or the tokenizer fails to encode.
    pub fn encode_released_messages(
        &self,
        messages: &[(&str, &str)],
    ) -> Result<Option<Vec<u32>>, String> {
        let Some(rendered) = self.render_released_messages(messages)? else {
            return Ok(None);
        };
        self.encode_released_prompt(&rendered).map(Some)
    }

    /// The detected chat template, else ChatML, which every tokenizer without
    /// a detected template got before templates were detected.
    #[must_use]
    pub fn chat_template_or_chatml(&self) -> ChatTemplate {
        self.chat_template().unwrap_or(ChatTemplate::ChatMl)
    }

    /// The `(bos_token_id, bos_token_str)` prepended by the tokenizer's
    /// post-processor when `encode` runs on a bare prompt, if any.
    #[must_use]
    pub fn prepended_bos_token(&self) -> Option<(u32, &str)> {
        self.prepended_bos.as_ref().map(|(id, s)| (*id, s.as_str()))
    }

    fn detect_prepended_bos(&self) -> Option<(u32, String)> {
        let (Ok(with_specials), Ok(without_specials)) =
            (self.encode("a"), self.encode_continuation("a"))
        else {
            return None;
        };
        if without_specials.is_empty()
            || with_specials.len() <= without_specials.len()
            || with_specials.first() == without_specials.first()
            || !with_specials[1..]
                .windows(without_specials.len())
                .any(|w| w == without_specials.as_slice())
        {
            return None;
        }
        let id = with_specials[0];
        let is_special = id == self.bos_token_id
            || self.id_to_token(id).is_some_and(|tok| {
                matches!(
                    tok,
                    "<s>" | "<|begin_of_text|>" | "<|startoftext|>" | "<bos>"
                ) || self
                    .hf_tokenizer
                    .as_ref()
                    .is_some_and(|hf| hf.get_added_vocabulary().is_special_token(tok))
            });
        is_special
            .then(|| self.id_to_token(id).map(|s| (id, s.to_string())))
            .flatten()
    }

    /// The token string for `id` in this vocabulary, if present.
    #[must_use]
    fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(&id).map(String::as_str)
    }

    /// The token ids of `text`, which is already formatted with `template`.
    /// For Llama 3, Zephyr and Mistral they start with exactly one BOS: the
    /// tokenizer's post-processor adds it, or it is put in front here.
    ///
    /// # Errors
    ///
    /// If the Hugging Face tokenizer fails to encode the text.
    pub fn encode_templated(&self, template: ChatTemplate, text: &str) -> Result<Vec<u32>, String> {
        let mut ids = self.encode(text)?;
        // ChatML keeps the ids it had before.
        if template != ChatTemplate::ChatMl && ids.first() != Some(&self.bos_token_id) {
            ids.insert(0, self.bos_token_id);
        }
        Ok(ids)
    }

    fn role_header_before_think(gen_header: &str) -> &str {
        gen_header
            .split_once("<think>")
            .map_or(gen_header, |(before, _)| before)
    }

    fn released_generation_header(
        &self,
        prompt_messages: &[(&str, &str)],
    ) -> Result<(String, String, String), String> {
        let p_false = self
            .render_released_messages_with(prompt_messages, false)?
            .ok_or_else(|| "missing released chat template".to_string())?;
        let (p_true, spans) = self
            .render_released_messages_with_spans(prompt_messages, true)?
            .ok_or_else(|| "missing released chat template".to_string())?;
        let mut common_len = if p_true.starts_with(&p_false) {
            p_false.len()
        } else {
            self.released_eos_str
                .as_deref()
                .filter(|e| !e.is_empty())
                .and_then(|eos| p_false.trim_end_matches(['\r', '\n']).strip_suffix(eos))
                .and_then(|b| {
                    let t = b.trim_end_matches(['\r', '\n']);
                    if p_true.starts_with(b) { Some(b.len()) } else { p_true.starts_with(t).then_some(t.len()) }
                })
                .ok_or_else(|| {
                    "chat template generation prompt does not extend prompt prefix; cannot determine assistant header"
                        .to_string()
                })?
        };
        if common_len == p_true.len() {
            if let Some(end) = spans.turns.iter().flatten().map(|&(_, e)| e).max() {
                if end < p_true.len() && !p_true[end..].trim().is_empty() {
                    common_len = end;
                }
            }
        }
        let gen_header = p_true[common_len..].to_string();
        let role_header = Self::role_header_before_think(&gen_header).to_string();
        Ok((p_true[..common_len].to_string(), gen_header, role_header))
    }

    fn released_assistant_header_len(
        turn_raw: &str,
        gen_header: &str,
        role_header: &str,
    ) -> Option<usize> {
        if turn_raw.starts_with(gen_header) {
            return Some(gen_header.len());
        }
        if !gen_header.contains("<think>") || !turn_raw.starts_with(role_header) {
            return None;
        }
        let (rt, rg) = (
            &turn_raw[role_header.len()..],
            &gen_header[role_header.len()..],
        );
        let extra = ["<think>\r\n", "<think>\n", "<think>"]
            .iter()
            .find_map(|tag| (rt.starts_with(tag) && rg.starts_with(tag)).then_some(tag.len()))
            .unwrap_or(0);
        Some(role_header.len() + extra)
    }

    fn released_assistant_reply_span(
        full_raw: &str,
        turn_start: usize,
        turn_end: usize,
        gen_span: Option<(usize, usize)>,
        gen_header: &str,
        role_header: &str,
    ) -> Result<(usize, usize), String> {
        if turn_end < turn_start || turn_end > full_raw.len() {
            return Err("chat template assistant turn span is out of bounds".to_string());
        }
        if let Some((gs, ge)) = gen_span {
            if gs < turn_start || ge < gs || ge > turn_end {
                return Err("chat template generation span is out of bounds".to_string());
            }
            let hdr = if gs > turn_start {
                0
            } else {
                Self::released_assistant_header_len(&full_raw[gs..ge], gen_header, role_header)
                    .unwrap_or(0)
            };
            return Ok((gs + hdr, ge));
        }
        let hdr = Self::released_assistant_header_len(
            &full_raw[turn_start..turn_end],
            gen_header,
            role_header,
        )
        .ok_or_else(|| {
            "chat template assistant turn does not start with expected assistant header".to_string()
        })?;
        Ok((turn_start + hdr, turn_end))
    }

    fn render_exchange_turn_with_spans(
        &self,
        prompt_messages: &[(&str, &str)],
        assistant_text: &str,
    ) -> Result<(String, crate::chat_template::MessageSpans), String> {
        let mut full_msgs = Vec::with_capacity(prompt_messages.len() + 2);
        full_msgs.extend_from_slice(prompt_messages);
        full_msgs.push(("assistant", assistant_text));
        let k = prompt_messages.len();
        match self.render_released_messages_with_spans(&full_msgs, false) {
            Ok(Some(res)) => Ok(res),
            Ok(None) => Err("missing released chat template".to_string()),
            Err(first_err) => {
                // Templates that only forbid a closing assistant turn still render
                // the assistant turn cleanly when followed by a probe user message.
                full_msgs.push(("user", "u"));
                match self.render_released_messages_with_spans(&full_msgs, false) {
                    Ok(Some((r, s))) if s.turns.get(k).copied().flatten().is_some() => Ok((r, s)),
                    _ => Err(first_err),
                }
            }
        }
    }

    /// Encodes one exchange (`prompt_messages` followed by assistant reply `text`)
    /// into `(prompt_ids, reply_ids)`, taking `prompt_ids` from
    /// [`encode_released_prompt`](Self::encode_released_prompt) so training matches
    /// `chat` and aligning `reply_ids` to the rendered assistant span.
    ///
    /// # Errors
    /// If the template fails, the assistant turn cannot be extracted, or encoding fails.
    pub fn encode_exchange_in_context(
        &self,
        prompt_messages: &[(&str, &str)],
        text: &str,
    ) -> Result<(Vec<u32>, Vec<u32>), String> {
        if let Some((_, source)) = &self.released_template {
            let (prefix_common, mut gen_header, mut role_header) =
                self.released_generation_header(prompt_messages)?;
            let p_true = format!("{prefix_common}{gen_header}");
            if gen_header.contains("</think>") && text.contains("</think>") {
                return Err("chat template closes </think> in the generation prompt".to_string());
            }
            let k = prompt_messages.len();
            let (full_raw, spans) = self.render_exchange_turn_with_spans(prompt_messages, text)?;
            let trimmed_full = self.strip_released_turn_trailing_sep(&full_raw);
            let (mut reply_slice, mut in_place_start, turn_raw) = if let Some((
                turn_start,
                turn_end,
            )) =
                spans.turns.get(k).copied().flatten()
            {
                if gen_header.is_empty()
                    && turn_start < p_true.len()
                    && p_true.starts_with(&full_raw[..turn_start])
                {
                    let cand = &p_true[turn_start..];
                    if !cand.trim().is_empty() && full_raw[turn_start..turn_end].starts_with(cand) {
                        gen_header = cand.to_string();
                        role_header = Self::role_header_before_think(&gen_header).to_string();
                    }
                }
                let (mut reply_start, raw_end) = Self::released_assistant_reply_span(
                    &full_raw,
                    turn_start,
                    turn_end,
                    spans.generations.get(k).copied().flatten(),
                    &gen_header,
                    &role_header,
                )?;
                // When the prompt already includes `gen_header` (e.g. `<think>\n` before a
                // `{% generation %}` block), start the reply after `gen_header`.
                if !gen_header.is_empty() && full_raw[turn_start..turn_end].starts_with(&gen_header)
                {
                    reply_start = reply_start.max(turn_start + gen_header.len());
                }
                let end_bound = raw_end.min(trimmed_full.len());
                if end_bound < reply_start
                    || reply_start > trimmed_full.len()
                    || (end_bound == reply_start && !text.trim().is_empty())
                {
                    return Err("chat template produced an empty assistant reply".to_string());
                }
                let slice =
                    self.strip_released_turn_trailing_sep(&trimmed_full[reply_start..end_bound]);
                (
                    slice,
                    (full_raw[..reply_start] == p_true).then_some(reply_start),
                    &full_raw[turn_start..turn_end],
                )
            } else {
                let turn_raw = trimmed_full.strip_prefix(&prefix_common).ok_or_else(|| {
                        "chat template changed the prompt prefix when rendering the assistant reply; cannot align reply tokens"
                            .to_string()
                    })?;
                let hdr_len = Self::released_assistant_header_len(
                    turn_raw,
                    &gen_header,
                    &role_header,
                )
                .ok_or_else(|| {
                    "chat template assistant turn does not start with expected assistant header"
                        .to_string()
                })?;
                let reply_start = prefix_common.len() + hdr_len;
                (
                    self.strip_released_turn_trailing_sep(&turn_raw[hdr_len..]),
                    (full_raw[..reply_start] == p_true).then_some(reply_start),
                    turn_raw,
                )
            };
            if gen_header.is_empty() {
                let alt = if text.trim_start().starts_with('a') {
                    "b"
                } else {
                    "a"
                };
                if let Ok((alt_full, alt_spans)) =
                    self.render_exchange_turn_with_spans(prompt_messages, alt)
                {
                    if let Some(alt_turn) = alt_spans
                        .turns
                        .get(k)
                        .copied()
                        .flatten()
                        .and_then(|(s, e)| alt_full.get(s..e))
                        .or_else(|| alt_full.strip_prefix(&prefix_common))
                    {
                        let common: usize = turn_raw
                            .chars()
                            .zip(alt_turn.chars())
                            .take_while(|(a, b)| a == b)
                            .map(|(c, _)| c.len_utf8())
                            .sum();
                        if !turn_raw[..common].trim().is_empty() {
                            if let Some(rest) = reply_slice.strip_prefix(&turn_raw[..common]) {
                                reply_slice = rest;
                                in_place_start = None;
                            }
                        }
                    }
                }
            }
            let reconstructed_reply;
            if !Self::template_reads_reasoning_content(source)
                && p_true.contains("<think>")
                && text.contains("</think>")
                && !reply_slice.contains("</think>")
            {
                let stop_suffix = self
                    .released_stop_strings
                    .iter()
                    .find(|st| reply_slice.ends_with(st.as_str()))
                    .map_or("", String::as_str);
                let trimmed_text = text.trim_start();
                let body = if p_true.ends_with("<think>\n") || p_true.ends_with("<think>\r\n") {
                    trimmed_text
                        .strip_prefix("<think>\r\n")
                        .or_else(|| trimmed_text.strip_prefix("<think>\n"))
                        .or_else(|| trimmed_text.strip_prefix("<think>"))
                        .unwrap_or(text)
                } else if p_true.ends_with("<think>") {
                    trimmed_text.strip_prefix("<think>").unwrap_or(text)
                } else {
                    text
                };
                reconstructed_reply = format!("{body}{stop_suffix}");
                reply_slice = &reconstructed_reply;
                in_place_start = None;
            }
            let wanted_text = text.trim();
            let whole_preserved = reply_slice.contains(wanted_text)
                || ["<think>\r\n", "<think>\n", "<think>"].iter().any(|tag| {
                    p_true.ends_with(tag)
                        && wanted_text
                            .strip_prefix(tag)
                            .is_some_and(|rest| reply_slice.contains(rest.trim()))
                });
            let think_count_ok = !text.contains("</think>")
                || reply_slice.matches("</think>").count() == text.matches("</think>").count();
            if !whole_preserved || !think_count_ok {
                return Err(
                    "chat template altered or dropped part of the assistant response".to_string(),
                );
            }
            if reply_slice.is_empty() && !wanted_text.is_empty() {
                return Err("chat template produced an empty assistant reply".to_string());
            }
            let (owned_full, reply_offset);
            let full_text: &str = if let Some(reply_start) = in_place_start {
                reply_offset = reply_start;
                &trimmed_full[..reply_start + reply_slice.len()]
            } else {
                reply_offset = p_true.len();
                owned_full = format!("{p_true}{reply_slice}");
                &owned_full
            };
            let (full_ids, offsets) = self.encode_released_prompt_with_offsets(full_text)?;
            let split = offsets
                .iter()
                .position(|&(_, oe)| oe > reply_offset)
                .unwrap_or(full_ids.len());
            let straddles = offsets
                .get(split)
                .is_some_and(|&(os, oe)| os < reply_offset && oe > reply_offset)
                || (split > 0
                    && offsets[split - 1] == (reply_offset, reply_offset)
                    && full_text.len() > reply_offset);
            let prompt_ids = self.encode_released_prompt(&p_true)?;
            let mut reply_ids = if straddles {
                self.encode_continuation(reply_slice)?
            } else {
                let mut reply_end_idx = full_ids.len();
                while reply_end_idx > split && offsets[reply_end_idx - 1] == (0, 0) {
                    reply_end_idx -= 1;
                }
                full_ids[split..reply_end_idx].to_vec()
            };
            let stop_ids = self.released_chat_stop_tokens();
            let has_terminator = self
                .released_stop_strings
                .iter()
                .any(|st| reply_slice.ends_with(st.as_str()))
                && reply_ids.last().is_some_and(|id| stop_ids.contains(id));
            if !has_terminator {
                let stop_id = stop_ids
                    .first()
                    .copied()
                    .unwrap_or_else(|| self.chat_stop_token_id());
                if reply_ids.last() != Some(&stop_id) {
                    reply_ids.push(stop_id);
                }
            }
            return Ok((prompt_ids, reply_ids));
        }
        let system = prompt_messages
            .first()
            .filter(|&&(role, _)| role == "system")
            .map(|&(_, content)| content);
        let turns: Vec<&str> = prompt_messages
            .iter()
            .skip(usize::from(system.is_some()))
            .map(|&(_, content)| content)
            .collect();
        let prompt_ids = self.encode_conversation(system, &turns)?;
        let reply_ids = self.encode_reply(text)?;
        Ok((prompt_ids, reply_ids))
    }

    /// The token ids of an assistant reply that follows a prompt of the
    /// detected chat template (ChatML when none is detected), closed by the
    /// stop token.
    ///
    /// # Errors
    ///
    /// If the Hugging Face tokenizer fails to encode the text.
    pub fn encode_reply(&self, text: &str) -> Result<Vec<u32>, String> {
        // Mistral writes a space between `[/INST]` and the reply.
        let mut ids = if self.chat_template() == Some(ChatTemplate::Mistral) {
            self.encode_continuation(&format!(" {text}"))?
        } else {
            self.encode_continuation(text)?
        };
        ids.push(self.chat_stop_token_id());
        Ok(ids)
    }

    /// The stop token id of the detected chat template when present in the
    /// vocabulary, falling back to `eos_token_id`.
    #[must_use]
    pub fn chat_stop_token_id(&self) -> u32 {
        self.chat_template()
            .and_then(|t| self.vocab.get(t.stop_token()).copied())
            .unwrap_or(self.eos_token_id)
    }

    /// Encode a conversation formatted with `template`.
    ///
    /// # Errors
    ///
    /// If the Hugging Face tokenizer fails to encode the prompt.
    pub fn encode_conversation_with(
        &self,
        template: ChatTemplate,
        system: Option<&str>,
        turns: &[impl AsRef<str>],
    ) -> Result<Vec<u32>, String> {
        self.encode_templated(template, &template.format_conversation(system, turns))
    }

    /// The ChatML prompt for one user turn (with an optional system turn),
    /// ending with the assistant header so the model continues as the
    /// assistant: `<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n`.
    pub fn chat_prompt(system: Option<&str>, user: &str) -> String {
        Self::conversation_prompt(system, &[user])
    }

    /// The ChatML prompt for a conversation: an optional system turn, then
    /// `turns` alternating user and assistant (user first), then the
    /// assistant header.
    pub fn conversation_prompt(system: Option<&str>, turns: &[impl AsRef<str>]) -> String {
        let roles = ["user", "assistant"].into_iter().cycle();
        let turns = roles.zip(turns.iter().map(AsRef::<str>::as_ref));
        let mut prompt = String::new();
        for (role, text) in system.map(|sys| ("system", sys)).into_iter().chain(turns) {
            prompt.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
        }
        prompt.push_str("<|im_start|>assistant\n");
        prompt
    }

    /// Encode one user turn (with an optional system turn) as
    /// [`encode_conversation`](Self::encode_conversation) does.
    ///
    /// # Errors
    ///
    /// If the Hugging Face tokenizer fails to encode the prompt.
    pub fn encode_chat(&self, system: Option<&str>, user: &str) -> Result<Vec<u32>, String> {
        self.encode_conversation(system, &[user])
    }

    /// Encode a conversation with the model's released Jinja chat template when
    /// available, else the tokenizer's detected chat template (falling back to
    /// ChatML when none is detected).
    ///
    /// # Errors
    ///
    /// If the template fails to render or the Hugging Face tokenizer fails to
    /// encode the prompt.
    pub fn encode_conversation(
        &self,
        system: Option<&str>,
        turns: &[impl AsRef<str>],
    ) -> Result<Vec<u32>, String> {
        if self.released_template.is_some() {
            let mut msgs: Vec<(&str, &str)> =
                Vec::with_capacity(turns.len() + usize::from(system.is_some()));
            if let Some(sys) = system {
                msgs.push(("system", sys));
            }
            for (i, turn) in turns.iter().enumerate() {
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                msgs.push((role, turn.as_ref()));
            }
            if let Some(ids) = self.encode_released_messages(&msgs)? {
                return Ok(ids);
            }
        }
        self.encode_conversation_with(self.chat_template_or_chatml(), system, turns)
    }
}

/// Id of byte 0 in [`byte_level_tokenizer_json`]: byte `b` is id `b + 3`,
/// after `<pad>` 0, `<s>` 1 and `</s>` 2.
pub const BYTE_LEVEL_FIRST_BYTE_ID: u32 = 3;

/// Number of tokens in [`byte_level_tokenizer_json`].
pub const BYTE_LEVEL_VOCAB_SIZE: usize = 259;

/// A Hugging Face `tokenizer.json` that encodes text as its UTF-8 bytes and
/// decodes them back exactly.
///
/// It is a BPE model without merges over `<pad>` 0, `<s>` 1, `</s>` 2 and
/// the 256 characters the `ByteLevel` pre-tokenizer stands bytes in for,
/// byte `b` at id `b + 3`; [`Tokenizer::from_file`] finds the three special
/// tokens at those ids. They are plain vocabulary entries, not added tokens,
/// so text that contains `<s>` still encodes as its bytes.
pub fn byte_level_tokenizer_json() -> serde_json::Value {
    byte_level_bpe_json(byte_level_tokens(), Vec::new())
}

/// The ChatML token that opens a turn.
pub const CHATML_START_TOKEN: &str = "<|im_start|>";

/// The ChatML token that closes a turn; [`Tokenizer`] takes it as the
/// end-of-sequence id.
pub const CHATML_END_TOKEN: &str = "<|im_end|>";

/// `tokenizer` with [`CHATML_START_TOKEN`] and [`CHATML_END_TOKEN`] added as special tokens at the
/// next two ids after the ones it has, so that `ferrotensor chat` accepts it.
///
/// # Errors
///
/// If `tokenizer` has no `model.vocab` map, or already has either token.
// Each is one id, and text that holds the marker encodes to that id. The tokens are also entered in
// `model.vocab`, as GPT-2 does for its end-of-text token, so that the Hugging Face loader finds
// each at the id the file gives it and prints no warning.
pub fn with_chatml_tokens(mut tokenizer: serde_json::Value) -> Result<serde_json::Value, String> {
    let vocab = tokenizer["model"]["vocab"]
        .as_object()
        .ok_or("the tokenizer has no model.vocab map")?;
    let added = tokenizer["added_tokens"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    for token in [CHATML_START_TOKEN, CHATML_END_TOKEN] {
        if vocab.contains_key(token) || added.iter().any(|t| t["content"] == token) {
            return Err(format!("the tokenizer already has the token {token}"));
        }
    }
    let ids = vocab
        .values()
        .chain(added.iter().map(|t| &t["id"]))
        .filter_map(serde_json::Value::as_u64);
    let next = ids.max().map_or(0, |highest| highest + 1);
    let special = |id: u64, content: &str| {
        serde_json::json!({
            "id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        })
    };
    let tokens = [
        special(next, CHATML_START_TOKEN),
        special(next + 1, CHATML_END_TOKEN),
    ];
    if let Some(vocab) = tokenizer["model"]["vocab"].as_object_mut() {
        vocab.insert(CHATML_START_TOKEN.to_string(), next.into());
        vocab.insert(CHATML_END_TOKEN.to_string(), (next + 1).into());
    }
    match tokenizer["added_tokens"].as_array_mut() {
        Some(list) => list.extend(tokens),
        None => tokenizer["added_tokens"] = serde_json::Value::Array(tokens.into()),
    }
    Ok(tokenizer)
}

/// A byte-level BPE `tokenizer.json` of `vocab_size` tokens learned from
/// `corpus`; the same corpus and size always give the same file.
///
/// It extends [`byte_level_tokenizer_json`] with the same ids for the three
/// special tokens and the 256 bytes, then one token per merge of the most
/// frequent adjacent pair, a tie going to the pair of lowest ids. The words
/// are the pieces the `ByteLevel` pre-tokenizer cuts each line into, as at
/// encoding, so any text encodes and decodes back exactly.
///
/// # Errors
///
/// If the corpus runs out of pairs to merge before `vocab_size` tokens.
pub fn train_byte_level_bpe(corpus: &str, vocab_size: usize) -> Result<serde_json::Value, String> {
    let mut counts = BpeCorpus::default();
    counts.add_text(corpus)?;
    counts.train(vocab_size)
}

/// The words of a corpus given piece by piece, for [`BpeCorpus::train`]: a
/// large corpus is counted as it is read and never held whole.
#[derive(Debug, Default)]
pub struct BpeCorpus {
    word_counts: BTreeMap<Vec<u8>, u64>,
}

impl BpeCorpus {
    /// Counts the words of `text`, which is cut into lines first, as it is
    /// at encoding; adding a text in several pieces cut at line ends counts
    /// the same words as adding it whole.
    ///
    /// # Errors
    ///
    /// If the pre-tokenizer fails on the text.
    pub fn add_text(&mut self, text: &str) -> Result<(), String> {
        for line in text.split_inclusive('\n') {
            self.add_segment(line, 1)?;
        }
        Ok(())
    }

    /// Counts the words of `segment` as one piece of text, as the encoder
    /// meets it between two special tokens, `times` over.
    ///
    /// # Errors
    ///
    /// If the pre-tokenizer fails on the text.
    pub fn add_segment(&mut self, segment: &str, times: u64) -> Result<(), String> {
        let mut pieces = PreTokenizedString::from(segment);
        ByteLevel::new(false, true, true)
            .pre_tokenize(&mut pieces)
            .map_err(|e| format!("cannot pre-tokenize the corpus: {e}"))?;
        for (_, (start, end), _) in pieces.get_splits(OffsetReferential::Original, OffsetType::Byte)
        {
            let word = &segment.as_bytes()[start..end];
            match self.word_counts.get_mut(word) {
                Some(count) => *count += times,
                None => {
                    self.word_counts.insert(word.to_vec(), times);
                }
            }
        }
        Ok(())
    }

    /// The `tokenizer.json` of `vocab_size` tokens learned from the words
    /// added so far, as [`train_byte_level_bpe`] describes.
    ///
    /// # Errors
    ///
    /// If the words run out of pairs to merge before `vocab_size` tokens.
    pub fn train(self, vocab_size: usize) -> Result<serde_json::Value, String> {
        train_from_words(self.byte_level_words(), vocab_size)
    }

    /// The distinct words as byte token ids, in byte order, and how often
    /// each occurs.
    fn byte_level_words(self) -> (Vec<Vec<u32>>, Vec<u64>) {
        self.word_counts
            .into_iter()
            .map(|(word, count)| {
                let ids = word
                    .iter()
                    .map(|&b| u32::from(b) + BYTE_LEVEL_FIRST_BYTE_ID);
                (ids.collect(), count)
            })
            .unzip()
    }
}

fn train_from_words(
    (mut words, counts): (Vec<Vec<u32>>, Vec<u64>),
    vocab_size: usize,
) -> Result<serde_json::Value, String> {
    let mut pair_counts: HashMap<(u32, u32), u64> = HashMap::new();
    let mut pair_words: HashMap<(u32, u32), BTreeSet<usize>> = HashMap::new();
    for (index, (word, &count)) in words.iter().zip(&counts).enumerate() {
        for pair in word.windows(2).map(|w| (w[0], w[1])) {
            *pair_counts.entry(pair).or_default() += count;
            pair_words.entry(pair).or_default().insert(index);
        }
    }
    // Entries go stale as counts change; a popped entry whose count is not
    // the pair's current one is pushed back with the current count.
    let mut queue: BinaryHeap<(u64, Reverse<(u32, u32)>)> = pair_counts
        .iter()
        .map(|(&pair, &count)| (count, Reverse(pair)))
        .collect();
    let mut tokens = byte_level_tokens();
    let mut ids: HashMap<String, u32> = tokens.iter().cloned().zip(0..).collect();
    let mut merges = Vec::new();
    while tokens.len() < vocab_size {
        let Some((count, Reverse(pair))) = queue.pop() else {
            return Err(format!(
                "the corpus yields {} tokens, fewer than {vocab_size}",
                tokens.len()
            ));
        };
        let current = pair_counts.get(&pair).copied().unwrap_or(0);
        if current == 0 {
            continue;
        }
        if count != current {
            queue.push((current, Reverse(pair)));
            continue;
        }
        let (left, right) = (&tokens[pair.0 as usize], &tokens[pair.1 as usize]);
        merges.push(format!("{left} {right}"));
        let merged_token = format!("{left}{right}");
        let merged = match ids.get(&merged_token) {
            Some(&id) => id,
            None => {
                let id = tokens.len() as u32;
                ids.insert(merged_token.clone(), id);
                tokens.push(merged_token);
                id
            }
        };
        let mut grown = HashSet::new();
        for index in pair_words.remove(&pair).into_iter().flatten() {
            let word = &mut words[index];
            if !word.windows(2).any(|w| (w[0], w[1]) == pair) {
                continue;
            }
            for old in word.windows(2) {
                if let Some(old_count) = pair_counts.get_mut(&(old[0], old[1])) {
                    *old_count -= counts[index];
                }
            }
            *word = merge_pair(word, pair, merged);
            for new in word.windows(2).map(|w| (w[0], w[1])) {
                *pair_counts.entry(new).or_default() += counts[index];
                pair_words.entry(new).or_default().insert(index);
                grown.insert(new);
            }
        }
        queue.extend(
            grown
                .into_iter()
                .map(|new| (pair_counts[&new], Reverse(new)))
                .filter(|&(count, _)| count > 0),
        );
    }
    Ok(byte_level_bpe_json(tokens, merges))
}

/// `word` with each occurrence of `pair`, from the left, replaced by `merged`.
fn merge_pair(word: &[u32], pair: (u32, u32), merged: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(word.len());
    let mut i = 0;
    while i < word.len() {
        if word.get(i + 1).is_some_and(|&next| (word[i], next) == pair) {
            out.push(merged);
            i += 2;
        } else {
            out.push(word[i]);
            i += 1;
        }
    }
    out
}

/// `<pad>`, `<s>`, `</s>`, then the character standing for each byte.
fn byte_level_tokens() -> Vec<String> {
    ["<pad>", "<s>", "</s>"]
        .into_iter()
        .map(str::to_owned)
        .chain(byte_level_chars().iter().map(char::to_string))
        .collect()
}

/// A byte-level BPE `tokenizer.json` whose token `i` is `tokens[i]`, with
/// `merges` ("left right") in rank order.
fn byte_level_bpe_json(tokens: Vec<String>, merges: Vec<String>) -> serde_json::Value {
    let vocab: serde_json::Map<String, serde_json::Value> = tokens
        .into_iter()
        .zip(0u32..)
        .map(|(token, id)| (token, id.into()))
        .collect();
    let byte_level = serde_json::json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true
    });
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": byte_level,
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": merges
        }
    })
}

/// The character GPT-2's byte-level BPE, and the `tokenizers` `ByteLevel`
/// pre-tokenizer, uses for each byte: printable Latin-1 bytes stand for
/// themselves, the other 68 take U+0100 onward in byte order.
fn byte_level_chars() -> [char; 256] {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut chars = ['\0'; 256];
    for b in (0..=255u8).filter(|&b| printable(b)) {
        chars[usize::from(b)] = char::from(b);
    }
    for (b, c) in (0..=255u8).filter(|&b| !printable(b)).zip('\u{100}'..) {
        chars[usize::from(b)] = c;
    }
    chars
}

/// The Hugging Face tokenizer of `content` with each `["left", "right"]` merge
/// rewritten as `"left right"`, or `None` when it has no pair merges or is still refused.
///
/// The `None` cases leave the caller to report the error of the first read.
fn read_with_pair_merges(content: &str) -> Option<tokenizers::Tokenizer> {
    let Ok(mut json) = serde_json::from_str::<serde_json::Value>(content) else {
        return None;
    };
    let merges = json.get_mut("model")?.get_mut("merges")?.as_array_mut()?;
    let mut rewrote = false;
    for merge in merges.iter_mut() {
        if let Some([left, right]) = merge.as_array().map(Vec::as_slice) {
            let joined = format!("{} {}", left.as_str()?, right.as_str()?);
            *merge = serde_json::Value::String(joined);
            rewrote = true;
        }
    }
    if !rewrote {
        return None;
    }
    let Ok(tokenizer) = json.to_string().parse::<tokenizers::Tokenizer>() else {
        return None;
    };
    Some(tokenizer)
}

/// Reads an optional sibling text file beside `tokenizer_path` (such as
/// `tokenizer_config.json` or `chat_template.jinja`), returning `Ok(None)` when
/// the file does not exist.
fn read_sibling_text(tokenizer_path: &Path, file_name: &str) -> Result<Option<String>, String> {
    let sibling = tokenizer_path.with_file_name(file_name);
    let file = match crate::open_regular_file(&sibling, Some(MAX_TOKENIZER_FILE_BYTES)) {
        Ok(file) => file,
        Err(crate::LoaderError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(e) => return Err(format!("Failed to read {file_name}: {e}")),
    };
    let mut text = String::new();
    std::io::Read::read_to_string(&mut std::io::BufReader::new(file), &mut text)
        .map_err(|e| format!("Failed to read {}: {e}", sibling.display()))?;
    Ok(Some(text))
}

/// Special-token declarations extracted from `tokenizer_config.json` and
/// `config.json` beside `tokenizer.json`.
#[derive(Default)]
struct DeclaredSpecials {
    bos: Option<String>,
    /// `"bos_token": null`: the model says that it has none.
    no_bos: bool,
    eos: Option<String>,
    config_eos_ids: Vec<u32>,
}

/// Extracts a token string stored either directly as a string or as an
/// added-token object (`{"content": "..."}`).
fn special_token_text(value: &serde_json::Value) -> Option<String> {
    value
        .as_str()
        .or_else(|| value["content"].as_str())
        .map(str::to_owned)
}

/// The `bos_token`, `eos_token`, and optional `add_bos_token` flag in the text
/// of a `tokenizer_config.json`.
fn declared_specials_and_flag_from(
    text: &str,
) -> Result<(DeclaredSpecials, Option<bool>), serde_json::Error> {
    let config: serde_json::Value = serde_json::from_str(text)?;
    let specials = DeclaredSpecials {
        bos: special_token_text(&config["bos_token"]),
        no_bos: config
            .get("bos_token")
            .is_some_and(serde_json::Value::is_null),
        eos: special_token_text(&config["eos_token"]),
        config_eos_ids: Vec::new(),
    };
    let add_bos_token = config["add_bos_token"].as_bool();
    Ok((specials, add_bos_token))
}

/// Fallback `eos_token_id` values parsed from the text of a `config.json`.
fn config_eos_token_ids_from(text: &str) -> Vec<u32> {
    let Ok(config) = serde_json::from_str::<serde_json::Value>(text) else {
        return Vec::new();
    };
    match &config["eos_token_id"] {
        serde_json::Value::Number(n) => n
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .into_iter()
            .collect(),
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(|v| v.as_u64().and_then(|id| u32::try_from(id).ok()))
            .collect(),
        _ => Vec::new(),
    }
}

/// Next-token sampler: temperature, top-k and nucleus (top-p) filtering.
///
/// `temperature <= 0` means greedy decoding. `top_k == 0` and
/// `top_p >= 1` disable the respective filters.
pub struct Sampler {
    /// Softmax temperature.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens (0 = all).
    pub top_k: usize,
    /// Keep the smallest set of tokens whose probability reaches `top_p`.
    pub top_p: f32,
    rng: rand::rngs::StdRng,
    drawn: Option<f32>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new(0.7, 0, 0.9, None)
    }
}

impl Sampler {
    /// A sampler; `seed` makes the draws reproducible.
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: Option<u64>) -> Self {
        use rand::SeedableRng;
        let rng = match seed {
            Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
            None => rand::rngs::StdRng::from_entropy(),
        };
        Self {
            temperature,
            top_k,
            top_p,
            rng,
            drawn: None,
        }
    }

    fn draw(&mut self) -> f32 {
        use rand::Rng;
        self.drawn.take().unwrap_or_else(|| self.rng.gen::<f32>())
    }

    /// What this sampler needs for [`sample_top`](Self::sample_top).
    pub fn ask(&self) -> Option<TopAsk> {
        let values = match (self.is_greedy(), self.top_k) {
            (true, _) => 1,
            (false, 0) => 100,
            (false, k) => k,
        };
        (values <= 256).then_some(TopAsk {
            values,
            temperature: self.temperature,
        })
    }

    /// Samples from the largest logits of a row of `size` values, returning `None`
    /// when these entries do not decide the draw (caching any RNG draw for fallback).
    pub fn sample_top(&mut self, row: &TopRow, size: usize) -> Option<u32> {
        let (e, &(best, max)) = (&row.entries, row.entries.first()?);
        let all = e.len() >= size;
        if e.iter().any(|(_, x)| !x.is_finite()) || (!all && self.top_k > e.len()) {
            return None;
        }
        if self.is_greedy() {
            return Some(best);
        }
        let keep = if self.top_k > 0 { self.top_k } else { e.len() };
        let exp = |&(_, x): &(u32, f32)| ((x - max) / self.temperature).exp();
        let mut p: Vec<_> = e.iter().take(keep).map(exp).collect();
        let whole = all || self.top_k > 0;
        let tot = if whole { p.iter().sum() } else { row.total };
        if !tot.is_finite() || tot <= 0.0 {
            return None;
        }
        p.iter_mut().for_each(|v| *v /= tot);
        if self.top_p < 1.0 {
            let mut sum = 0.0;
            let cut = p.iter().position(|v| {
                sum += v;
                sum >= self.top_p
            });
            if let Some(i) = cut {
                p.truncate(i + 1);
            } else if !whole {
                return None;
            }
        }
        let (capped, r) = (whole || self.top_p < 1.0, self.draw());
        let mut left = r * if capped { p.iter().sum() } else { 1.0 };
        for (&(id, _), &prob) in e.iter().zip(&p) {
            if left < prob {
                return Some(id);
            }
            left -= prob;
        }
        if capped {
            return Some(e[p.len() - 1].0);
        }
        self.drawn = Some(r);
        None
    }

    /// Whether [`sample`](Self::sample) returns the [`argmax`] of the logits.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }

    /// Pick a token id from one row of logits.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        // A row of only NaN has nothing to draw from.
        if self.is_greedy() || logits.iter().all(|v| v.is_nan()) {
            return argmax(logits);
        }
        let u = self.draw();
        self.token_at(logits, u)
    }

    /// The token that the draw `u`, in `[0, 1)`, picks from a row that holds a
    /// number.
    fn token_at(&self, logits: &[f32], u: f32) -> u32 {
        let k = match self.top_k {
            0 => logits.len(),
            k => k.min(logits.len()),
        };
        // A long list has to be sorted, and most of a vocabulary weighs too
        // little to change an f32 sum. So try the part that can change it first.
        if k > ONE_PASS_TOP_K {
            let head = head_len(logits, self.temperature);
            if head < k {
                let order = largest(logits, head);
                let (token, holds) = draw(logits, &order, self.temperature, self.top_p, u);
                if holds {
                    return token;
                }
            }
        }
        draw(logits, &largest(logits, k), self.temperature, self.top_p, u).0
    }
}

/// How many logits weigh enough next to the largest, whose weight is 1, to
/// change an f32 sum; at least 1. Each of the others weighs less than
/// `exp(-18)`, under half of the last bit of any sum from 0.5 up.
fn head_len(logits: &[f32], temperature: f32) -> usize {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = max - 18.0 * temperature;
    logits.iter().filter(|&&v| v >= floor).count().max(1)
}

/// Draws with `u`, in `[0, 1)`, from the softmax of the logits listed in
/// `order`, largest first, cut to the nucleus `top_p`.
///
/// The flag says that a longer list would give the same token: the nucleus or
/// the draw ended inside this one. It holds when what is left off is what
/// [`head_len`] leaves off.
fn draw(logits: &[f32], order: &[usize], temperature: f32, top_p: f32, u: f32) -> (u32, bool) {
    let max = logits[order[0]];
    let mut probs: Vec<f32> = order
        .iter()
        .map(|&i| ((logits[i] - max) / temperature).exp())
        .collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);

    let mut nucleus_ended = false;
    if top_p < 1.0 {
        let mut cumsum = 0.0;
        let mut keep = probs.len();
        for (i, p) in probs.iter().enumerate() {
            cumsum += p;
            if cumsum >= top_p {
                keep = i + 1;
                nucleus_ended = true;
                break;
            }
        }
        probs.truncate(keep);
    }

    let total: f32 = probs.iter().sum();
    let mut r = u * total;
    for (&idx, &p) in order.iter().zip(&probs) {
        if r < p {
            return (idx as u32, true);
        }
        r -= p;
    }
    (order[probs.len() - 1] as u32, nucleus_ended)
}

/// Up to this `k` [`largest`] keeps its list in order while it reads the row
/// once; a longer list costs less to pick out first and sort afterwards.
const ONE_PASS_TOP_K: usize = 256;

/// The indices of the `k` largest logits, largest first; `k` is not 0. Of equal
/// logits the lower index comes first. NaNs are left out.
fn largest(logits: &[f32], k: usize) -> Vec<usize> {
    if k > ONE_PASS_TOP_K {
        let order = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then(a.cmp(&b));
        let mut best: Vec<usize> = (0..logits.len()).filter(|&i| !logits[i].is_nan()).collect();
        if k < best.len() {
            best.select_nth_unstable_by(k, order);
            best.truncate(k);
        }
        best.sort_unstable_by(order);
        return best;
    }
    let mut best: Vec<usize> = Vec::with_capacity(k.min(logits.len()) + 1);
    let mut least = f32::NEG_INFINITY;
    for (i, &value) in logits.iter().enumerate() {
        let full = best.len() == k;
        if value.is_nan() || (full && value <= least) {
            continue;
        }
        let at = best.partition_point(|&j| logits[j] >= value);
        best.insert(at, i);
        best.truncate(k);
        if best.len() == k {
            least = logits[best[k - 1]];
        }
    }
    best
}

/// Index of the largest logit (NaN-safe); the last of equal ones.
///
/// Two passes over integers in the order of [`f32::total_cmp`], each a loop
/// that compiles to vector instructions: a row has 248,320 logits here, and
/// the token waits for this.
pub fn argmax(logits: &[f32]) -> u32 {
    let key = |v: &f32| {
        let bits = v.to_bits() as i32;
        bits ^ (((bits >> 31) as u32) >> 1) as i32
    };
    let max = logits.iter().map(key).fold(i32::MIN, i32::max);
    logits
        .iter()
        .rposition(|v| key(v) == max)
        .map_or(0, |i| i as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let mut s = Sampler::new(0.0, 0, 1.0, Some(1));
        assert!(s.is_greedy());
        assert_eq!(s.sample(&[0.1, 3.0, -1.0, 2.9]), 1);
    }

    #[test]
    fn argmax_returns_the_last_of_equal_maxima() {
        assert_eq!(argmax(&[1.0, 3.0, 2.0, 3.0, 0.0]), 3);
        assert_eq!(argmax(&[-0.0, 0.0, -0.0]), 1);
    }

    #[test]
    fn argmax_orders_all_values_as_total_cmp_does() {
        let special = [
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::MIN_POSITIVE / 2.0,
            -f32::MIN_POSITIVE / 2.0,
            1.0,
            -1.0,
        ];
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        for _ in 0..2000 {
            let len = next() as usize % 70;
            let row: Vec<f32> = (0..len)
                .map(|_| special[next() as usize % special.len()])
                .collect();
            let expected = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32);
            assert_eq!(argmax(&row), expected, "{row:?}");
        }
    }

    #[test]
    fn top_k_one_is_greedy() {
        let mut s = Sampler::new(1.5, 1, 1.0, Some(7));
        assert!(s.is_greedy());
        assert!(!Sampler::new(1.5, 2, 1.0, None).is_greedy());
        for _ in 0..20 {
            assert_eq!(s.sample(&[0.0, 0.5, 0.4]), 1);
        }
    }

    #[test]
    fn top_k_never_returns_tokens_outside_the_k_best() {
        let mut s = Sampler::new(5.0, 2, 1.0, Some(3));
        for _ in 0..200 {
            let t = s.sample(&[1.0, 4.0, 3.9, 0.0, -2.0]);
            assert!(t == 1 || t == 2, "sampled {t}");
        }
    }

    #[test]
    fn largest_equals_the_head_of_a_full_sort() {
        use rand::{Rng, SeedableRng};
        for seed in 0..200 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            // Few distinct values, so that ties are common.
            let logits: Vec<f32> = (0..700)
                .map(|_| (rng.gen_range(-60..60) as f32) * 0.25)
                .collect();
            let mut sorted: Vec<usize> = (0..logits.len()).collect();
            sorted.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            for k in [1, 2, 20, 256, 257, 699, 700] {
                assert_eq!(largest(&logits, k), sorted[..k], "seed {seed}, k {k}");
            }
        }
    }

    #[test]
    fn largest_leaves_nan_out_and_takes_what_there_is() {
        let nan = f32::NAN;
        assert_eq!(largest(&[nan, 1.0, -nan, 3.0], 3), [3, 1]);
        assert_eq!(largest(&[f32::NEG_INFINITY, 0.0], 5), [1, 0]);
        assert!(largest(&[nan, nan], 2).is_empty());
        let mut s = Sampler::new(1.0, 2, 1.0, Some(5));
        assert!(s.sample(&[nan, nan]) < 2);
        for _ in 0..50 {
            assert_ne!(s.sample(&[nan, 1.0, 2.0]), 0);
        }
    }

    #[test]
    fn top_p_keeps_only_the_nucleus() {
        // Token 0 holds almost all of the mass, so top_p=0.5 keeps only it.
        let mut s = Sampler::new(1.0, 0, 0.5, Some(9));
        for _ in 0..50 {
            assert_eq!(s.sample(&[10.0, 0.0, 0.0, 0.0]), 0);
        }
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let logits = [0.3, 0.2, 0.1, 0.25, 0.15];
        let mut a = Sampler::new(1.0, 0, 1.0, Some(42));
        let mut b = Sampler::new(1.0, 0, 1.0, Some(42));
        let xs: Vec<u32> = (0..32).map(|_| a.sample(&logits)).collect();
        let ys: Vec<u32> = (0..32).map(|_| b.sample(&logits)).collect();
        assert_eq!(xs, ys);
    }

    #[test]
    fn sampler_top_k_and_top_p_match_exact_support_and_skip_nans() {
        // Large-vocab top-k, on both sides of `ONE_PASS_TOP_K`, and top-p.
        let mut logits = vec![-10.0f32; 2048];
        logits[77] = 8.0;
        logits[1500] = 7.5;
        logits[3] = 7.0;
        logits[999] = f32::NAN;

        let mut sk = Sampler::new(1.0, 2, 1.0, Some(11));
        for _ in 0..100 {
            let t = sk.sample(&logits);
            assert!(t == 77 || t == 1500, "top_k=2 picked {t}");
        }

        let mut sk_big = Sampler::new(1.0, 600, 0.9, Some(12));
        for _ in 0..100 {
            let t = sk_big.sample(&logits);
            assert!(
                t == 77 || t == 1500 || t == 3,
                "top_k=600 top_p=0.9 picked {t}"
            );
        }

        let mut sp = Sampler::new(0.7, 0, 0.9, Some(13));
        for _ in 0..100 {
            let t = sp.sample(&logits);
            assert!(t == 77 || t == 1500 || t == 3, "top_p=0.9 picked {t}");
        }

        // Degenerate top_p very close to 1 over uniform logits still covers full support.
        let uniform = vec![0.0f32; 64];
        let mut sp_near_one = Sampler::new(1.0, 0, 0.999_999, Some(14));
        for _ in 0..50 {
            let t = sp_near_one.sample(&uniform);
            assert!((t as usize) < uniform.len());
        }

        // Pure temperature path skips NaN and stays in bounds.
        let mut stemp = Sampler::new(0.5, 0, 1.0, Some(15));
        for _ in 0..100 {
            let t = stemp.sample(&logits);
            assert_ne!(t, 999);
            assert!((t as usize) < logits.len());
        }
    }

    /// `Sampler::sample` as develop had it before `largest` took over every
    /// `top_k`, word for word, to hold the seeded tokens against. The generator
    /// is a type parameter so that a test can choose the draw.
    struct Develop<R> {
        temperature: f32,
        top_k: usize,
        top_p: f32,
        rng: R,
    }

    impl<R: rand::Rng> Develop<R> {
        fn sample(&mut self, logits: &[f32]) -> u32 {
            if logits.is_empty() {
                return 0;
            }
            if self.temperature <= 0.0 || self.top_k == 1 {
                return argmax(logits);
            }

            // Candidates, highest logit first.
            let mut order = if (1..=256).contains(&self.top_k) {
                develop_largest(logits, self.top_k)
            } else {
                let mut all: Vec<usize> = (0..logits.len()).collect();
                all.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                if self.top_k > 0 {
                    all.truncate(self.top_k);
                }
                all
            };
            if order.is_empty() {
                // Every logit is NaN.
                return argmax(logits);
            }

            let max = logits[order[0]];
            let mut probs: Vec<f32> = order
                .iter()
                .map(|&i| ((logits[i] - max) / self.temperature).exp())
                .collect();
            let total: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= total);

            if self.top_p < 1.0 {
                let mut cumsum = 0.0;
                let mut keep = probs.len();
                for (i, p) in probs.iter().enumerate() {
                    cumsum += p;
                    if cumsum >= self.top_p {
                        keep = i + 1;
                        break;
                    }
                }
                order.truncate(keep);
                probs.truncate(keep);
            }

            let total: f32 = probs.iter().sum();
            let mut r = self.rng.gen::<f32>() * total;
            for (&idx, &p) in order.iter().zip(&probs) {
                if r < p {
                    return idx as u32;
                }
                r -= p;
            }
            order[order.len() - 1] as u32
        }
    }

    /// Develop's `largest`, word for word.
    fn develop_largest(logits: &[f32], k: usize) -> Vec<usize> {
        let mut best: Vec<usize> = Vec::with_capacity(k.min(logits.len()) + 1);
        let mut least = f32::NEG_INFINITY;
        for (i, &value) in logits.iter().enumerate() {
            let full = best.len() == k;
            if value.is_nan() || (full && value <= least) {
                continue;
            }
            let at = best.partition_point(|&j| logits[j] >= value);
            best.insert(at, i);
            best.truncate(k);
            if best.len() == k {
                least = logits[best[k - 1]];
            }
        }
        best
    }

    /// Rows of three shapes with no two logits equal, in a random order: a long
    /// tail, three tokens far above the rest, and a nearly flat row.
    fn sampler_rows(len: usize, rng: &mut rand::rngs::StdRng) -> [Vec<f32>; 3] {
        use rand::seq::SliceRandom;
        let mut row = |logit: &dyn Fn(usize) -> f32| {
            let mut logits: Vec<f32> = (0..len).map(logit).collect();
            logits.shuffle(rng);
            logits
        };
        [
            row(&|rank| 30.0 - 0.07 * rank as f32),
            row(&|rank| match rank {
                0..3 => 30.0 - rank as f32,
                _ => -0.001 * rank as f32,
            }),
            row(&|rank| 0.001 * rank as f32),
        ]
    }

    #[test]
    fn seeded_tokens_are_those_of_develop() {
        use rand::rngs::StdRng;
        use rand::seq::SliceRandom;
        use rand::SeedableRng;
        const LEN: usize = 1000;
        for seed in 0..16 {
            let mut rng = StdRng::seed_from_u64(1000 + seed);
            for (shape, row) in sampler_rows(LEN, &mut rng).into_iter().enumerate() {
                // The same row with NaNs of both signs and -inf dropped in.
                let mut broken = row.clone();
                let mut at: Vec<usize> = (0..LEN).collect();
                at.shuffle(&mut rng);
                for (n, &i) in at[..30].iter().enumerate() {
                    broken[i] = [f32::NAN, -f32::NAN, f32::NEG_INFINITY][n % 3];
                }
                let numbers: Vec<usize> = (0..LEN).filter(|&i| !broken[i].is_nan()).collect();
                let without_nan: Vec<f32> = numbers.iter().map(|&i| broken[i]).collect();

                for temperature in [0.7, 1.0, 5.0] {
                    for top_k in [0, 1, 40, 256, 257, LEN] {
                        for top_p in [0.1, 0.9, 1.0] {
                            let case = format!(
                                "seed {seed}, row {shape}, t {temperature}, k {top_k}, p {top_p}"
                            );
                            let new = || Sampler::new(temperature, top_k, top_p, Some(seed));
                            let old = || Develop {
                                temperature,
                                top_k,
                                top_p,
                                rng: StdRng::seed_from_u64(seed),
                            };

                            let (mut a, mut b) = (new(), old());
                            for turn in 0..8 {
                                assert_eq!(a.sample(&row), b.sample(&row), "{case}, turn {turn}");
                            }

                            // For these `top_k` develop sorted the whole row, which
                            // ranks a NaN above or below every number. It is left
                            // out now.
                            let sorted = top_k == 0 || top_k > 256;
                            let (mut a, mut b) = (new(), old());
                            for turn in 0..8 {
                                let expected = if sorted {
                                    numbers[b.sample(&without_nan) as usize] as u32
                                } else {
                                    b.sample(&broken)
                                };
                                assert_eq!(a.sample(&broken), expected, "{case}, turn {turn}, NaN");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_draw_past_the_head_takes_the_whole_list() {
        use rand::rngs::mock::StepRng;
        use rand::rngs::StdRng;
        use rand::seq::SliceRandom;
        use rand::{Rng, SeedableRng};
        // The largest draw below 1, which this generator gives, and a `top_p`
        // as close to 1.
        let last = 1.0 - f32::EPSILON / 2.0;
        let fixed = || StepRng::new(u64::MAX, 0);
        assert_eq!(fixed().gen::<f32>(), last);

        let mut past_the_head = 0;
        for seed in 0..32 {
            let step = 0.05 + 0.002 * seed as f32;
            let mut row: Vec<f32> = (0..1000).map(|rank| 30.0 - step * rank as f32).collect();
            row.shuffle(&mut StdRng::seed_from_u64(seed));
            let head = head_len(&row, 1.0);
            assert!(head < row.len(), "seed {seed}");

            for top_p in [last, 1.0] {
                if !draw(&row, &largest(&row, head), 1.0, top_p, last).1 {
                    past_the_head += 1;
                }
                let sampler = Sampler::new(1.0, 0, top_p, Some(seed));
                let mut develop = Develop {
                    temperature: 1.0,
                    top_k: 0,
                    top_p,
                    rng: fixed(),
                };
                assert_eq!(
                    sampler.token_at(&row, last),
                    develop.sample(&row),
                    "seed {seed}, top_p {top_p}"
                );
            }
        }
        assert!(past_the_head > 0, "no draw went past the head");
    }

    #[test]
    fn chat_prompt_matches_chatml() {
        assert_eq!(
            Tokenizer::chat_prompt(Some("Be brief."), "Hi"),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    /// A word-level tokenizer with ChatML special tokens: `<|im_start|>` 1,
    /// `<|im_end|>` 2, `system` 3, `user` 4, `assistant` 5, `Hi` 6,
    /// `Hello` 7, `Bye` 8, `Be` 9, `brief` 10, `.` 11.
    fn chatml_tokenizer() -> Result<Tokenizer, Box<dyn std::error::Error + Send + Sync>> {
        let words = [
            "<unk>",
            "<|im_start|>",
            "<|im_end|>",
            "system",
            "user",
            "assistant",
            "Hi",
            "Hello",
            "Bye",
            "Be",
            "brief",
            ".",
        ];
        let vocab: HashMap<String, u32> =
            (0u32..).zip(words).map(|(id, w)| (w.into(), id)).collect();
        let special = |id: u32| {
            serde_json::json!({
                "id": id, "content": words[id as usize], "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        };
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [special(1), special(2)],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
        });
        let hf: tokenizers::Tokenizer = json.to_string().parse()?;
        Ok(Tokenizer {
            id_to_token: vocab.iter().map(|(w, &id)| (id, w.clone())).collect(),
            vocab,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            has_bos: None,
            hf_tokenizer: Some(Arc::new(hf)),
            released_template: None,
            released_stop_strings: Vec::new(),
            released_eos_str: None,
            prepended_bos: None,
            add_bos_token: None,
        })
    }

    type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

    /// Writes `tokenizer` as `tokenizer.json`, and `config` as
    /// `tokenizer_config.json` when given, into a fresh temp dir, then loads it.
    fn load_with_config(
        tag: &str,
        tokenizer: &serde_json::Value,
        config: Option<&str>,
    ) -> Result<Tokenizer, Box<dyn std::error::Error + Send + Sync>> {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-tokenizer-{tag}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string())?;
        if let Some(config) = config {
            std::fs::write(dir.join("tokenizer_config.json"), config)?;
        }
        let loaded = Tokenizer::from_file(dir.join("tokenizer.json"));
        std::fs::remove_dir_all(&dir)?;
        loaded.map_err(Into::into)
    }

    /// A word-level Hugging Face tokenizer: `<|endoftext|>` 0,
    /// `<|im_start|>` 1, `<|im_end|>` 2, `Hi` 3.
    fn endoftext_chatml_json() -> serde_json::Value {
        let vocab =
            serde_json::json!({"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "Hi": 3});
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<|endoftext|>" }
        })
    }

    #[test]
    fn declared_bos_token_replaces_the_chatml_guess() -> TestResult {
        let json = endoftext_chatml_json();
        let guessed = load_with_config("bos-none", &json, None)?;
        assert!(guessed.hf_tokenizer.is_some());
        assert_eq!(guessed.bos_token_id, 1, "no config: <|im_start|> as before");
        for (tag, config, bos) in [
            ("bos-string", r#"{"bos_token": "<|endoftext|>"}"#, 0),
            (
                "bos-object",
                r#"{"bos_token": {"content": "<|endoftext|>", "special": true}}"#,
                0,
            ),
            ("bos-null", r#"{"bos_token": null}"#, 1),
            ("bos-unknown", r#"{"bos_token": "<s>"}"#, 1),
        ] {
            let tok = load_with_config(tag, &json, Some(config))?;
            assert_eq!(tok.bos_token_id, bos, "{config}");
            assert_eq!(tok.eos_token_id, 2, "{config}");
            assert_eq!(tok.pad_token_id, 0, "{config}");
            // The guessed <|im_start|> is no bos, so eos stands for an empty text.
            let prefix = if bos == 0 { 0 } else { 2 };
            assert_eq!(tok.prefix_token_id(), prefix, "{config}");
            // The Hugging Face encoder never reads bos_token_id.
            assert_eq!(tok.encode("Hi Hi")?, guessed.encode("Hi Hi")?, "{config}");
            assert_eq!(tok.encode("Hi Hi")?, [3, 3], "{config}");
        }
        Ok(())
    }

    #[test]
    fn fallback_reader_uses_the_declared_bos_token() -> TestResult {
        let json =
            serde_json::json!({ "model": { "vocab": endoftext_chatml_json()["model"]["vocab"] } });
        let guessed = load_with_config("fallback-none", &json, None)?;
        assert!(guessed.hf_tokenizer.is_none());
        assert_eq!(guessed.encode("Hi")?, [1, 3]);
        let declared = load_with_config(
            "fallback-declared",
            &json,
            Some(r#"{"bos_token": "<|endoftext|>"}"#),
        )?;
        assert_eq!(declared.encode("Hi")?, [0, 3]);
        assert_eq!(declared.decode(&[1, 3, 2])?, "<|im_start|>Hi");
        Ok(())
    }

    #[test]
    fn declared_eos_token_replaces_guess_and_gpt2_never_uses_id_2() -> TestResult {
        let vocab = serde_json::json!({
            "!": 0, "\"": 1, "#": 2, "Hi": 3,
            "<|endoftext|>": 4, "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>": 5
        });
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<|endoftext|>" }
        });

        let tok_str = load_with_config(
            "eos-string",
            &json,
            Some(r#"{"eos_token": "<|endoftext|>"}"#),
        )?;
        assert_eq!(tok_str.eos_token_id, 4);

        let tok_obj = load_with_config(
            "eos-object",
            &json,
            Some(
                r#"{"eos_token": {"content": "<\uFF5Cend\u2581of\u2581sentence\uFF5C>", "special": true}}"#,
            ),
        )?;
        assert_eq!(tok_obj.eos_token_id, 5);

        // Without tokenizer_config.json, `<|endoftext|>` is preferred over `#` at id 2.
        let tok_bare = load_with_config("eos-bare-gpt2", &json, None)?;
        assert_eq!(tok_bare.eos_token_id, 4);

        // Without tokenizer_config.json, config.json beside tokenizer.json supplies eos_token_id.
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-tokenizer-eos-from-config-json-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir)?;
        let vocab_no_known =
            serde_json::json!({"!": 0, "\"": 1, "#": 2, "Hi": 3, "<custom_eos>": 4});
        let json_no_known = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab_no_known, "unk_token": "<custom_eos>" }
        });
        std::fs::write(dir.join("tokenizer.json"), json_no_known.to_string())?;
        std::fs::write(dir.join("config.json"), r#"{"eos_token_id": [99, 4, 0]}"#)?;
        let result = Tokenizer::from_file(dir.join("tokenizer.json"));
        let _ = std::fs::remove_dir_all(&dir);
        let tok_cfg = result?;
        assert_eq!(tok_cfg.eos_token_id, 4);

        // Pack/text loader with config.json supplies eos_token_id when tokenizer_config.json
        // is missing or names a token absent from the vocabulary.
        let tok_pack_cfg = Tokenizer::from_json_text_with_config(
            Path::new("pack.ft.gguf"),
            &json_no_known.to_string(),
            None,
            Some(r#"{"eos_token_id": 4}"#),
        )?;
        assert_eq!(tok_pack_cfg.eos_token_id, 4);

        let tok_missing_eos = Tokenizer::from_json_text_with_config(
            Path::new("pack.ft.gguf"),
            &json_no_known.to_string(),
            Some(r#"{"eos_token": "<not_in_vocab>"}"#),
            Some(r#"{"eos_token_id": 4}"#),
        )?;
        assert_eq!(tok_missing_eos.eos_token_id, 4);

        // Without tokenizer_config.json, a known marker (<|im_end|>) takes precedence over
        // config.json eos_token_id, while an explicit eos_token overrides <|im_end|>.
        let vocab_chatml = serde_json::json!({
            "!": 0, "\"": 1, "#": 2, "Hi": 3, "<|endoftext|>": 4, "<|im_end|>": 5
        });
        let json_chatml = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null, "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab_chatml, "unk_token": "<|endoftext|>" }
        });
        let tok_chatml_no_cfg = Tokenizer::from_json_text_with_config(
            Path::new("chatml.json"),
            &json_chatml.to_string(),
            None,
            Some(r#"{"eos_token_id": [2, 0]}"#),
        )?;
        assert_eq!(tok_chatml_no_cfg.eos_token_id, 5);
        let tok_chatml_declared = Tokenizer::from_json_text_with_config(
            Path::new("chatml.json"),
            &json_chatml.to_string(),
            Some(r#"{"eos_token": "<|endoftext|>"}"#),
            Some(r#"{"eos_token_id": [2, 0]}"#),
        )?;
        assert_eq!(tok_chatml_declared.eos_token_id, 4);

        // `<|end|>` fallback works when no config or higher-precedence marker is present.
        let vocab_end = serde_json::json!({"!": 0, "\"": 1, "#": 2, "Hi": 3, "<|end|>": 4});
        let json_end = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null, "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab_end, "unk_token": "<|end|>" }
        });
        let tok_end = load_with_config("eos-phi-end", &json_end, None)?;
        assert_eq!(tok_end.eos_token_id, 4);

        // Pair-merges compatibility path respects declared eos_token too.
        let mut pair_json = byte_level_tokenizer_json();
        pair_json["model"]["vocab"]["ab"] = serde_json::json!(259);
        pair_json["model"]["vocab"]["<custom_eos>"] = serde_json::json!(260);
        pair_json["model"]["merges"] = serde_json::json!([["a", "b"]]);
        let tok_pair = Tokenizer::from_json_text(
            Path::new("pair-eos.json"),
            &pair_json.to_string(),
            Some(r#"{"eos_token": "<custom_eos>"}"#),
        )?;
        assert_eq!(tok_pair.eos_token_id, 260);

        // Plain fallback reader respects declared eos_token too.
        let plain = serde_json::json!({ "model": { "vocab": vocab } });
        let tok_plain = load_with_config(
            "eos-plain",
            &plain,
            Some(r#"{"eos_token": "<|endoftext|>"}"#),
        )?;
        assert_eq!(tok_plain.eos_token_id, 4);
        Ok(())
    }

    #[test]
    fn byte_level_tokenizer_loads_with_the_special_ids_the_loader_expects() -> TestResult {
        let tok = load_with_config("byte-level", &byte_level_tokenizer_json(), None)?;
        assert!(
            tok.hf_tokenizer.is_some(),
            "parsed by the Hugging Face reader"
        );
        assert_eq!(tok.vocab.len(), BYTE_LEVEL_VOCAB_SIZE);
        assert_eq!(
            (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id),
            (0, 1, 2)
        );
        // By hand: 'H' 72, 'i' 105, ' ' 32, '\n' 10, 'é' is C3 A9; each plus 3.
        assert_eq!(tok.encode("Hi \n")?, [75, 108, 35, 13]);
        assert_eq!(tok.encode("é")?, [0xC3 + 3, 0xA9 + 3]);
        assert_eq!(tok.vocab["Ġ"], 35, "GPT-2's character for the space byte");
        assert_eq!(
            tok.encode("<s></s>")?.len(),
            7,
            "specials in text stay bytes"
        );
        Ok(())
    }

    #[test]
    fn byte_level_tokenizer_maps_every_byte_and_round_trips() -> TestResult {
        let tok = load_with_config("byte-round-trip", &byte_level_tokenizer_json(), None)?;
        // U+0000..=U+007F are the single bytes 0..=127; U+0080..=U+00FF are
        // two bytes, C2 or C3 then 80..=BF, so together every byte occurs.
        for scalar in 0u32..=0xFF {
            let text = char::from_u32(scalar).ok_or("scalar")?.to_string();
            let expected: Vec<u32> = text.bytes().map(|b| u32::from(b) + 3).collect();
            assert_eq!(tok.encode(&text)?, expected, "U+{scalar:04X}");
            assert_eq!(tok.decode(&expected)?, text, "U+{scalar:04X}");
        }
        for text in [
            "plain ASCII.",
            "héllo → 世界\n\ttab",
            "  two spaces\r\n",
            "🦀<pad>",
        ] {
            assert_eq!(tok.decode(&tok.encode(text)?)?, text);
            assert_eq!(tok.encode(text)?.len(), text.len());
        }
        Ok(())
    }

    #[test]
    fn bpe_skips_pairs_a_merge_used_up_and_counts_what_the_corpus_yields() -> TestResult {
        // Words "aaaa" and " aab". Merging "a a" (4 times) turns "aaaa" into
        // "aa aa" and " aab" into " aa b", so (' ', a) and (a, b) drop to 0
        // with their queue entries left behind. The three count-1 pairs then
        // merge in id order (' ' 35, "aa" 259, 'b' 101), and " aa b" uses up
        // (aa, b) on the way. That is four merges, 263 tokens in all.
        let json = train_byte_level_bpe("aaaa aab", 263)?;
        assert_eq!(
            json["model"]["merges"],
            serde_json::json!(["a a", "Ġ aa", "aa aa", "Ġaa b"])
        );
        assert_eq!(
            train_byte_level_bpe("aaaa aab", 264).err().as_deref(),
            Some("the corpus yields 263 tokens, fewer than 264")
        );
        Ok(())
    }

    #[test]
    fn bpe_learns_the_most_frequent_pairs_first() -> TestResult {
        // The words are "ab" once and " ab" twice: (a, b) occurs 3 times and
        // (' ', a) twice, so "a b" merges first, then " " with "ab".
        let json = train_byte_level_bpe("ab ab ab", 261)?;
        assert_eq!(json["model"]["merges"], serde_json::json!(["a b", "Ġ ab"]));
        assert_eq!(json["model"]["vocab"]["ab"], 259);
        assert_eq!(json["model"]["vocab"]["Ġab"], 260);
        let tok = load_with_config("bpe-merges", &json, None)?;
        assert_eq!(tok.encode("ab ab")?, [259, 260]);
        assert_eq!(
            train_byte_level_bpe("ab ab ab", 262).err().as_deref(),
            Some("the corpus yields 261 tokens, fewer than 262")
        );
        Ok(())
    }

    /// Three lines with a tab, a blank line, leading spaces and non-ASCII
    /// UTF-8. Repeated three times, every pair inside "the", " the", " sat"
    /// and " on" occurs 6 or 12 times, so these words become single tokens
    /// within the first 9 merges; most other pairs occur 3 times.
    const BPE_LINES: &str =
        "the cat sat on the mat.\n\tthe dog sat on the log.\n\n  naïve café, 世界\n";

    #[test]
    fn bpe_extends_the_byte_ids_and_round_trips_any_text() -> TestResult {
        let corpus = BPE_LINES.repeat(3);
        let json = train_byte_level_bpe(&corpus, 280)?;
        let tok = load_with_config("bpe-round-trip", &json, None)?;
        assert_eq!(tok.vocab.len(), 280);
        assert_eq!(
            (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id),
            (0, 1, 2)
        );
        for (token, id) in byte_level_tokens().iter().zip(0u32..) {
            assert_eq!(tok.vocab[token], id, "{token:?}");
        }
        let words = ["the", "Ġsat", "Ġon", "Ġthe"].map(|word| tok.vocab[word]);
        assert_eq!(tok.encode("the sat on the")?, words);
        for text in [
            corpus.as_str(),
            "\n",
            "\t\t tabs and  spaces \r\n\n",
            "unseen: 🦀 Ωμέγα <s></s><pad>",
            "\u{0}\u{7f}\u{80}\u{ff}",
        ] {
            assert_eq!(tok.decode(&tok.encode(text)?)?, text, "{text:?}");
        }
        Ok(())
    }

    #[test]
    fn bpe_training_is_deterministic() -> TestResult {
        let corpus = BPE_LINES.repeat(3);
        let first = train_byte_level_bpe(&corpus, 280)?.to_string();
        for _ in 0..3 {
            assert_eq!(train_byte_level_bpe(&corpus, 280)?.to_string(), first);
        }
        Ok(())
    }

    #[test]
    fn broken_tokenizer_config_is_an_error() {
        let err = load_with_config("config-broken", &endoftext_chatml_json(), Some("{"))
            .err()
            .map(|e| e.to_string());
        assert!(
            err.as_deref()
                .is_some_and(|e| e.contains("tokenizer_config.json")),
            "{err:?}"
        );
    }

    #[test]
    fn a_failing_encoder_is_an_error_not_the_plain_reader() -> TestResult {
        // A WordLevel model whose `unk_token` is missing from its vocabulary
        // fails on any word it does not know.
        let json = serde_json::json!({
            "model": { "type": "WordLevel", "vocab": {"Hi": 0, "<s>": 1}, "unk_token": "<unk>" }
        });
        let tok = load_with_config("encoder-fails", &json, None)?;
        assert!(tok.hf_tokenizer.is_some());
        assert_eq!(tok.encode_continuation("Hi")?, [0]);
        for err in [tok.encode("Bye"), tok.encode_continuation("Bye")] {
            let err = err.err().ok_or("an unknown word encoded")?;
            assert!(
                err.starts_with("tokenizer cannot encode the text: "),
                "{err}"
            );
            assert!(err.contains("[UNK]"), "{err}");
        }
        let chat = tok.encode_chat(None, "Hi").err().ok_or("chat encoded")?;
        assert!(chat.starts_with("tokenizer cannot encode"), "{chat}");
        Ok(())
    }

    #[test]
    fn a_typed_model_the_hugging_face_reader_refuses_is_an_error() {
        // A vocabulary the plain reader could use, under a model type the
        // Hugging Face reader does not know.
        let json = serde_json::json!({ "model": { "type": "NoSuchModel", "vocab": {"Hi": 0} } });
        let err = load_with_config("typed-refused", &json, None)
            .err()
            .map(|e| e.to_string());
        assert!(
            err.as_deref().is_some_and(|e| e.contains("tokenizer.json")
                && e.contains("cannot load the NoSuchModel tokenizer")),
            "{err:?}"
        );
    }

    /// A byte-level BPE `tokenizer.json` laid out as Qwen3's is: an NFC
    /// normalizer, a regex split then `ByteLevel` pre-tokenizer, three added
    /// special tokens outside `model.vocab`, and `merges` as `["left", "right"]`
    /// pairs when `pairs` is set, else as "left right" strings (the Qwen2.5
    /// layout). Ids: the 256 bytes 0..=255, `hi` 256, `Ġhi` 257, the first two
    /// bytes of U+4E16 258, all three 259; `<|endoftext|>` 260,
    /// `<|im_start|>` 261, `<|im_end|>` 262.
    fn qwen3_style_json(pairs: bool) -> serde_json::Value {
        let chars = byte_level_chars();
        let byte = |b: usize| chars[b].to_string();
        let first_two = format!("{}{}", byte(0xE4), byte(0xB8));
        let all_three = format!("{first_two}{}", byte(0x96));
        let merges = [
            ("h".to_owned(), "i".to_owned()),
            ("Ġ".to_owned(), "hi".to_owned()),
            (byte(0xE4), byte(0xB8)),
            (first_two.clone(), byte(0x96)),
        ];
        let merges: Vec<serde_json::Value> = merges
            .iter()
            .map(|(left, right)| {
                if pairs {
                    serde_json::json!([left, right])
                } else {
                    serde_json::json!(format!("{left} {right}"))
                }
            })
            .collect();
        let tokens: Vec<String> = chars
            .iter()
            .map(char::to_string)
            .chain(["hi".to_owned(), "Ġhi".to_owned(), first_two, all_three])
            .collect();
        let vocab: serde_json::Map<String, serde_json::Value> = tokens
            .into_iter()
            .zip(0u32..)
            .map(|(token, id)| (token, id.into()))
            .collect();
        let special = |id: u32, content: &str| {
            serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        };
        let byte_level = serde_json::json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
            "use_regex": false
        });
        let split = serde_json::json!({
            "type": "Split",
            "pattern": { "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+" },
            "behavior": "Isolated",
            "invert": false
        });
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                special(260, "<|endoftext|>"),
                special(261, "<|im_start|>"),
                special(262, "<|im_end|>")
            ],
            "normalizer": { "type": "NFC" },
            "pre_tokenizer": { "type": "Sequence", "pretokenizers": [split, byte_level] },
            "post_processor": byte_level,
            "decoder": byte_level,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": "", "end_of_word_suffix": "",
                "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": vocab, "merges": merges
            }
        })
    }

    #[test]
    fn merges_as_pairs_load_and_round_trip() -> TestResult {
        let tok = load_with_config("pair-merges", &qwen3_style_json(true), None)?;
        assert!(
            tok.hf_tokenizer.is_some(),
            "read by the Hugging Face reader"
        );
        assert_eq!(
            tok.vocab.len(),
            263,
            "260 vocabulary entries, 3 added tokens"
        );
        assert_eq!((tok.bos_token_id, tok.eos_token_id), (261, 262));
        // By hand: 'H' 72, 'i' 105, " hi" is one merged token, '世' is E4 B8 96
        // and '界' is E7 95 8C, 'é' is C3 A9, '\n' 10.
        assert_eq!(tok.encode("Hi hi")?, [72, 105, 257]);
        assert_eq!(tok.encode("hi")?, [256]);
        assert_eq!(tok.encode("世界")?, [259, 0xE7, 0x95, 0x8C]);
        assert_eq!(tok.encode("é")?, [0xC3, 0xA9]);
        assert_eq!(
            tok.encode("<|im_start|>user\n")?,
            [261, 117, 115, 101, 114, 10]
        );
        assert_eq!(tok.encode("a<|im_end|>")?, [97, 262]);
        for text in [
            "Hi hi",
            "世界 hello 你好",
            "héllo → 🦀\n\ttab",
            "  two  spaces\r\n",
        ] {
            assert_eq!(tok.decode(&tok.encode(text)?)?, text);
        }
        // Special tokens are in the ids and dropped on decode.
        let chat = tok.encode("<|im_start|>你好<|im_end|>")?;
        assert_eq!((chat.first(), chat.last()), (Some(&261), Some(&262)));
        assert_eq!(tok.decode(&chat)?, "你好");
        Ok(())
    }

    #[test]
    fn merges_as_strings_still_load_and_match_the_pair_form() -> TestResult {
        let strings = load_with_config("string-merges", &qwen3_style_json(false), None)?;
        let pairs = load_with_config("pair-merges-match", &qwen3_style_json(true), None)?;
        assert!(strings.hf_tokenizer.is_some());
        assert_eq!(strings.vocab, pairs.vocab);
        assert_eq!(strings.encode("Hi hi")?, [72, 105, 257]);
        for text in [
            "Hi hi",
            "世界 hello 你好",
            "<|im_start|>user\n你好<|im_end|>",
        ] {
            let ids = strings.encode(text)?;
            assert_eq!(ids, pairs.encode(text)?, "{text}");
            assert_eq!(strings.decode(&ids)?, pairs.decode(&ids)?, "{text}");
        }
        Ok(())
    }

    #[test]
    fn a_merge_pair_that_is_not_two_strings_is_an_error() {
        let mut json = qwen3_style_json(true);
        json["model"]["merges"][0] = serde_json::json!(["h", "i", "x"]);
        let err = load_with_config("bad-pair", &json, None)
            .err()
            .map(|e| e.to_string());
        assert!(
            err.as_deref()
                .is_some_and(|e| e.contains("cannot load the BPE tokenizer")),
            "{err:?}"
        );
    }

    #[test]
    fn one_turn_conversation_encodes_like_encode_chat(
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let tok = chatml_tokenizer()?;
        for system in [None, Some("Be brief.")] {
            assert_eq!(
                tok.encode_conversation(system, &["Hi"])?,
                tok.encode_chat(system, "Hi")?
            );
        }
        assert_eq!(tok.encode_chat(None, "Hi")?, [1, 4, 6, 2, 1, 5]);
        Ok(())
    }

    #[test]
    fn two_turn_conversation_is_the_turns_in_chatml(
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let tok = chatml_tokenizer()?;
        let turns = ["Hi", "Hello", "Bye"];
        let user_hi = [1, 4, 6, 2];
        let assistant_hello = [1, 5, 7, 2];
        let user_bye = [1, 4, 8, 2];
        let header = [1, 5];
        let without_system = [&user_hi[..], &assistant_hello, &user_bye, &header].concat();
        assert_eq!(tok.encode_conversation(None, &turns)?, without_system);
        let system = [1, 3, 9, 10, 11, 2];
        assert_eq!(
            tok.encode_conversation(Some("Be brief."), &turns)?,
            [&system[..], &without_system].concat()
        );
        Ok(())
    }

    #[test]
    fn chatml_tokens_follow_the_byte_ids_as_single_special_ids() -> TestResult {
        let json = with_chatml_tokens(byte_level_tokenizer_json())?;
        let tok = load_with_config("byte-chatml", &json, None)?;
        assert_eq!(tok.vocab.len(), BYTE_LEVEL_VOCAB_SIZE + 2);
        assert_eq!(tok.vocab[CHATML_START_TOKEN], 259);
        assert_eq!(tok.vocab[CHATML_END_TOKEN], 260);
        // Also in model.vocab, where the Hugging Face loader looks for the
        // id the file gives an added token (it warns when it finds none).
        assert_eq!(json["model"]["vocab"][CHATML_START_TOKEN], 259);
        assert_eq!(json["model"]["vocab"][CHATML_END_TOKEN], 260);
        assert_eq!(tok.eos_token_id, 260, "the closing token ends a reply");
        // By hand: 'a' 97 and 'b' 98 plus 3, '\n' 10 plus 3.
        assert_eq!(
            tok.encode("a<|im_end|>\n<|im_start|>b")?,
            [100, 260, 13, 259, 101]
        );
        assert_eq!(tok.decode(&[100, 260, 259, 101])?, "ab");
        // The same ids as `chat` builds a prompt with.
        assert_eq!(
            tok.encode_chat(None, "a")?,
            [
                &[259u32][..],
                &"user\n"
                    .bytes()
                    .map(|b| u32::from(b) + 3)
                    .collect::<Vec<_>>(),
                &[100, 260, 13, 259],
                &"assistant\n"
                    .bytes()
                    .map(|b| u32::from(b) + 3)
                    .collect::<Vec<_>>(),
            ]
            .concat()
        );
        Ok(())
    }

    #[test]
    fn chatml_tokens_take_the_last_two_ids_of_a_bpe_vocabulary() -> TestResult {
        let json = with_chatml_tokens(train_byte_level_bpe("ab ab ab", 261)?)?;
        let tok = load_with_config("bpe-chatml", &json, None)?;
        assert_eq!(tok.vocab.len(), 263);
        assert_eq!(tok.vocab[CHATML_START_TOKEN], 261);
        assert_eq!(tok.vocab[CHATML_END_TOKEN], 262);
        // "ab" 259, " ab" 260 as in `bpe_learns_the_most_frequent_pairs_first`.
        assert_eq!(tok.encode("ab ab<|im_start|>")?, [259, 260, 261]);
        assert_eq!(tok.decode(&tok.encode("ab ab<|im_end|>ab")?)?, "ab abab");
        Ok(())
    }

    #[test]
    fn chatml_tokens_are_not_added_twice() -> TestResult {
        let once = with_chatml_tokens(byte_level_tokenizer_json())?;
        let error = with_chatml_tokens(once)
            .err()
            .ok_or("a second call fails")?;
        assert!(error.contains("already has"), "{error}");
        Ok(())
    }

    /// A byte-level tokenizer (byte `b` is id `b + 3`) with `specials` as
    /// added tokens from id 259. `<s>` and `</s>` are added tokens too unless
    /// `llama3`, which has neither. With `bos`, a post-processor puts it in
    /// front, as the published Llama 3.2 and Mistral v0.3 files do.
    fn templated(specials: &[&str], llama3: bool, bos: Option<&str>) -> Result<Tokenizer, String> {
        let mut json = byte_level_tokenizer_json();
        let vocab = json["model"]["vocab"]
            .as_object_mut()
            .ok_or("no model.vocab map")?;
        let mut names: Vec<(u64, &str)> = (259..).zip(specials.iter().copied()).collect();
        if llama3 {
            for (old, new) in [("<s>", "x1"), ("</s>", "x2")] {
                let id = vocab.remove(old).ok_or("no special token")?;
                vocab.insert(new.to_string(), id);
            }
        } else {
            names.extend([(1, "<s>"), (2, "</s>")]);
        }
        let mut added = Vec::new();
        for &(id, content) in &names {
            vocab.insert(content.to_string(), id.into());
            added.push(serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }));
        }
        let bos_id = bos.and_then(|token| vocab.get(token).cloned());
        json["added_tokens"] = serde_json::Value::Array(added);
        if let (Some(bos), Some(id)) = (bos, bos_id) {
            let sequence = |name: &str| serde_json::json!({"Sequence": {"id": name, "type_id": 0}});
            let special = serde_json::json!({"SpecialToken": {"id": bos, "type_id": 0}});
            json["post_processor"] = serde_json::json!({
                "type": "TemplateProcessing",
                "single": [special, sequence("A")],
                "pair": [special, sequence("A"), special, sequence("B")],
                "special_tokens": {(bos): {"id": bos, "ids": [id], "tokens": [bos]}}
            });
        }
        Tokenizer::from_json_text(Path::new("tokenizer.json"), &json.to_string(), None)
    }

    const LLAMA3_SPECIALS: [&str; 4] = [
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ];

    #[test]
    fn a_templated_prompt_starts_with_exactly_one_bos() -> Result<(), String> {
        let zephyr = ["<|user|>", "<|assistant|>"];
        let mistral = ["[INST]", "[/INST]"];
        let cases: [(&[&str], bool, &str, ChatTemplate); 3] = [
            (
                &LLAMA3_SPECIALS,
                true,
                "<|begin_of_text|>",
                ChatTemplate::Llama3,
            ),
            (&zephyr, false, "<s>", ChatTemplate::Zephyr),
            (&mistral, false, "<s>", ChatTemplate::Mistral),
        ];
        for (specials, llama3, bos, template) in cases {
            for post in [Some(bos), None] {
                let tokenizer = templated(specials, llama3, post)?;
                assert_eq!(tokenizer.chat_template(), Some(template));
                let ids = tokenizer.encode_conversation(Some("s"), &["u", "a", "v"])?;
                let bos = tokenizer.vocab[bos];
                assert_eq!(tokenizer.bos_token_id, bos, "{template:?} {post:?}");
                assert_eq!(ids.first(), Some(&bos), "{template:?} {post:?}");
                let count = ids.iter().filter(|&&id| id == bos).count();
                assert_eq!(count, 1, "{template:?} {post:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_llama3_tokenizer_ends_a_turn_at_eot_not_at_a_text_token() -> Result<(), String> {
        let tokenizer = templated(&LLAMA3_SPECIALS, true, None)?;
        assert_eq!(tokenizer.eos_token_id, tokenizer.vocab["<|eot_id|>"]);
        assert_eq!(
            tokenizer.chat_stop_token_id(),
            tokenizer.vocab["<|eot_id|>"]
        );
        Ok(())
    }

    #[test]
    fn chatml_ids_are_the_ids_of_the_conversation_prompt() -> Result<(), String> {
        let tokenizer = templated(&["<|im_start|>", "<|im_end|>"], false, Some("<s>"))?;
        let ids = tokenizer.encode_conversation(Some("s"), &["u"])?;
        let prompt = Tokenizer::conversation_prompt(Some("s"), &["u"]);
        assert_eq!(ids, tokenizer.encode(&prompt)?);
        Ok(())
    }

    #[test]
    fn a_mistral_reply_follows_the_prompt_as_in_the_conversation() -> Result<(), String> {
        let tokenizer = templated(&["[INST]", "[/INST]"], false, Some("<s>"))?;
        let (mut row, reply) = tokenizer.encode_exchange_in_context(&[("user", "u")], "yo")?;
        row.extend(reply);
        // The next prompt of a running conversation starts with these ids.
        let next = tokenizer.encode_conversation(None, &["u", "yo", "v"])?;
        assert_eq!(next.get(..row.len()), Some(row.as_slice()));
        Ok(())
    }

    #[test]
    fn phi3_markers_are_not_taken_for_zephyr() -> Result<(), String> {
        let tokenizer = templated(&["<|user|>", "<|assistant|>", "<|end|>"], false, None)?;
        assert_eq!(tokenizer.chat_template(), None);
        assert_eq!(tokenizer.chat_template_or_chatml(), ChatTemplate::ChatMl);
        Ok(())
    }

    #[test]
    fn chat_template_formats_llama3_zephyr_and_mistral() {
        let llama3 =
            ChatTemplate::Llama3.format_conversation(Some("Be brief."), &["Hi", "Hey", "Bye"]);
        assert_eq!(
            llama3,
            "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\nHey<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        let zephyr = ChatTemplate::Zephyr.format_conversation(Some("Sys"), &["Hi"]);
        assert_eq!(
            zephyr,
            "<|system|>\nSys</s>\n<|user|>\nHi</s>\n<|assistant|>\n"
        );
        let mistral = ChatTemplate::Mistral.format_conversation(Some("Sys"), &["Hi", "Hey", "Bye"]);
        assert_eq!(mistral, "[INST] Hi[/INST] Hey</s>[INST] Sys\n\nBye[/INST]");
        let one = ChatTemplate::Mistral.format_conversation(None, &["Hi"]);
        assert_eq!(one, "[INST] Hi[/INST]");
        assert_eq!(ChatTemplate::Llama3.stop_token(), "<|eot_id|>");
        assert_eq!(ChatTemplate::Zephyr.stop_token(), "</s>");
        assert_eq!(ChatTemplate::Mistral.stop_token(), "</s>");
        for template in [
            ChatTemplate::ChatMl,
            ChatTemplate::Llama3,
            ChatTemplate::Zephyr,
            ChatTemplate::Mistral,
        ] {
            assert_eq!(ChatTemplate::from_slug(template.slug()), Some(template));
            assert!(!template.jinja().is_empty());
        }
        assert_eq!(ChatTemplate::from_slug("none"), None);
    }

    #[test]
    fn chat_template_detects_tokenizer_special_tokens() -> Result<(), String> {
        let detect = |specials: &[&str], llama3| -> Result<_, String> {
            Ok(templated(specials, llama3, None)?.chat_template())
        };
        assert_eq!(
            detect(&["<|im_start|>", "<|im_end|>"], false)?,
            Some(ChatTemplate::ChatMl)
        );
        assert_eq!(detect(&LLAMA3_SPECIALS, true)?, Some(ChatTemplate::Llama3));
        assert_eq!(
            detect(&["<|user|>", "<|assistant|>"], false)?,
            Some(ChatTemplate::Zephyr)
        );
        assert_eq!(
            detect(&["[INST]", "[/INST]"], false)?,
            Some(ChatTemplate::Mistral)
        );
        assert_eq!(detect(&[], false)?, None);
        Ok(())
    }

    // Token id 1 stands in for a missing BOS token, and it can be a text token.
    #[test]
    fn llama3_markers_without_a_bos_token_select_no_template() -> Result<(), String> {
        let tokenizer = templated(&LLAMA3_SPECIALS[1..], true, None)?;
        assert_eq!(tokenizer.chat_template(), None);
        Ok(())
    }

    // Such a marker is written as its bytes, so the template would reach the
    // model as text and a reply would never end.
    #[test]
    fn markers_that_are_only_listed_in_the_vocabulary_select_no_template() -> Result<(), String> {
        for markers in [
            &LLAMA3_SPECIALS[..],
            &["<|user|>", "<|assistant|>"],
            &["[INST]", "[/INST]"],
        ] {
            let mut json = byte_level_tokenizer_json();
            for (id, marker) in (259u32..).zip(markers) {
                json["model"]["vocab"][*marker] = id.into();
            }
            let tokenizer =
                Tokenizer::from_json_text(Path::new("tokenizer.json"), &json.to_string(), None)?;
            assert_eq!(tokenizer.chat_template(), None, "{markers:?}");
        }
        // The plain reader splits at white space and cannot write a marker
        // beside other text.
        let plain = r#"{"model":{"vocab":{"<s>":1,"</s>":2,"[INST]":3,"[/INST]":4,"u":5}}}"#;
        let tokenizer = Tokenizer::from_json_text(Path::new("tokenizer.json"), plain, None)?;
        assert_eq!(tokenizer.chat_template(), None);
        Ok(())
    }

    #[test]
    fn released_jinja_template_preserves_model_default_system_message() -> Result<(), String> {
        let json = byte_level_tokenizer_json();
        let cfg = serde_json::json!({
            "bos_token": "<|im_start|>",
            "eos_token": "<|im_end|>",
            "chat_template": "{%- if messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        });
        let tok = Tokenizer::from_json_text(
            Path::new("tokenizer.json"),
            &json.to_string(),
            Some(&cfg.to_string()),
        )?;
        assert!(tok.has_released_chat_template());
        assert!(tok.has_any_chat_template());
        let Some(rendered) = tok.render_released_messages(&[("user", "Hi")])? else {
            return Err("expected rendered prompt".into());
        };
        assert_eq!(
            rendered,
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        let ids = tok.encode_conversation(None, &["Hi"])?;
        assert_eq!(ids, tok.encode_continuation(&rendered)?);
        let Some(custom) =
            tok.render_released_messages(&[("developer", "Be brief."), ("user", "Hi")])?
        else {
            return Err("expected rendered prompt".into());
        };
        assert!(custom.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"));
        Ok(())
    }

    #[test]
    fn released_jinja_template_handles_phi_stop_tokens_and_add_bos_token() -> Result<(), String> {
        let tok_phi = templated(&["<|user|>", "<|assistant|>", "<|end|>"], false, None)?;
        assert_eq!(tok_phi.chat_template(), None);
        let mut json = byte_level_tokenizer_json();
        for (id, marker) in (259u32..).zip(["<|user|>", "<|assistant|>", "<|end|>"]) {
            json["model"]["vocab"][marker] = id.into();
            let Some(added) = json["added_tokens"].as_array_mut() else {
                return Err("added_tokens must be an array".into());
            };
            added.push(serde_json::json!({
                "id": id,
                "content": marker,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
        let phi_cfg = serde_json::json!({
            "bos_token": "<s>",
            "eos_token": "<|end|>",
            "add_bos_token": true,
            "chat_template": "{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}<|end|>\n{% endfor %}<|assistant|>\n"
        });
        let tok = Tokenizer::from_json_text(
            Path::new("tokenizer.json"),
            &json.to_string(),
            Some(&phi_cfg.to_string()),
        )?;
        assert!(tok.has_released_chat_template());
        let end_id = tok.vocab["<|end|>"];
        assert!(tok.released_chat_stop_tokens().contains(&end_id));
        let ids = tok.encode_conversation(None, &["Hi"])?;
        assert_eq!(
            ids.first(),
            Some(&tok.bos_token_id),
            "add_bos_token=true should prepend BOS once"
        );
        assert_ne!(
            ids.get(1),
            Some(&tok.bos_token_id),
            "BOS must not be duplicated"
        );
        Ok(())
    }

    #[test]
    fn released_template_developer_role_and_eos_stop_token_and_bos_postprocessor(
    ) -> Result<(), String> {
        let mut json = byte_level_tokenizer_json();
        json["model"]["vocab"]["<end_of_turn>"] = 259.into();
        let Some(added) = json["added_tokens"].as_array_mut() else {
            return Err("added_tokens must be an array".into());
        };
        added.push(serde_json::json!({
            "id": 259,
            "content": "<end_of_turn>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
        // Add a TemplateProcessing post-processor that prepends BOS (`<s>` = 1).
        json["post_processor"] = serde_json::json!({
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}}
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}
            }
        });

        // 1. A default prompt mentioning "software developer" must still map
        //    the `developer` role to `system`, and `{{ eos_token }}` adds
        //    `<end_of_turn>` to stop tokens.
        let cfg = serde_json::json!({
            "bos_token": "<s>",
            "eos_token": "<end_of_turn>",
            "chat_template": "{% if messages[0]['role'] != 'system' %}[SYS]You are a helpful software developer.[/SYS]{% endif %}{% for m in messages %}[{{ m.role }}]{{ m.content }}{{ eos_token }}{% endfor %}[assistant]"
        });
        let tok = Tokenizer::from_json_text(
            Path::new("tokenizer.json"),
            &json.to_string(),
            Some(&cfg.to_string()),
        )?;
        let rendered = tok
            .render_released_messages(&[("developer", "Be brief."), ("user", "Hi")])?
            .ok_or("expected rendered prompt")?;
        assert!(
            rendered.starts_with("[system]Be brief.<end_of_turn>"),
            "{rendered}"
        );
        assert!(
            tok.released_chat_stop_tokens().contains(&259),
            "expected eos_token id 259 in stop tokens: {:?}",
            tok.released_chat_stop_tokens()
        );
        // When `add_bos_token` is omitted, the tokenizer post-processor adds BOS once.
        let ids = tok.encode_conversation(None, &["Hi"])?;
        assert_eq!(ids.first(), Some(&1));
        assert_ne!(ids.get(1), Some(&1));

        // 2. Fallback add_bos_token=false (as from GGUF metadata) suppresses BOS.
        let tok_no_bos = Tokenizer::from_json_text_with_templates(
            Path::new("tokenizer.json"),
            &json.to_string(),
            Some(&cfg.to_string()),
            None,
            None,
            Some(false),
        )?;
        let ids_no_bos = tok_no_bos.encode_conversation(None, &["Hi"])?;
        assert_ne!(ids_no_bos.first(), Some(&1));

        // 3. A template that checks `m.role == 'developer'` keeps the role intact.
        let dev_cfg = serde_json::json!({
            "chat_template": "{% for m in messages %}{% if m.role == 'developer' %}[DEV]{{ m.content }}[/DEV]{% else %}[{{ m.role }}]{{ m.content }}{% endif %}{% endfor %}"
        });
        let tok_dev = Tokenizer::from_json_text(
            Path::new("tokenizer.json"),
            &json.to_string(),
            Some(&dev_cfg.to_string()),
        )?;
        let dev_rendered = tok_dev
            .render_released_messages(&[("developer", "Rules"), ("user", "Hi")])?
            .ok_or("expected rendered prompt")?;
        assert_eq!(dev_rendered, "[DEV]Rules[/DEV][user]Hi");
        Ok(())
    }

    #[test]
    fn saved_truncation_in_tokenizer_json_is_disabled_on_load() -> TestResult {
        let mut json = byte_level_tokenizer_json();
        json["truncation"] = serde_json::json!({
            "direction": "Right",
            "max_length": 4,
            "strategy": "LongestFirst",
            "stride": 0
        });
        let tok = Tokenizer::from_json_text(Path::new("trunc.json"), &json.to_string(), None)?;
        assert_eq!(tok.encode("abcdefgh")?.len(), 8);
        assert_eq!(tok.encode_continuation("abcdefgh")?.len(), 8);

        // Also check the pair-merges compatibility path (Qwen3-style merges).
        let mut pair_json = json;
        pair_json["model"]["vocab"]["ab"] = serde_json::json!(259);
        pair_json["model"]["merges"] = serde_json::json!([["a", "b"]]);
        let pair_tok =
            Tokenizer::from_json_text(Path::new("pair_trunc.json"), &pair_json.to_string(), None)?;
        assert_eq!(pair_tok.encode("abcdefgh")?.len(), 7);
        assert_eq!(pair_tok.encode_continuation("abcdefgh")?.len(), 7);
        Ok(())
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum TestJinjaVal {
        Str(String),
        Int(i64),
        Bool(bool),
    }

    impl TestJinjaVal {
        fn truthy(&self) -> bool {
            match self {
                Self::Str(s) => !s.is_empty(),
                Self::Int(n) => *n != 0,
                Self::Bool(b) => *b,
            }
        }
    }

    enum TestJinjaTok {
        Text(String),
        Expr(String),
        Tag(String),
    }

    enum TestJinjaNode {
        Text(String),
        Expr(String),
        For {
            var: String,
            body: Vec<Self>,
        },
        If {
            branches: Vec<(String, Vec<Self>)>,
            else_body: Vec<Self>,
        },
        SetNs {
            name: String,
            fields: Vec<(String, String)>,
        },
        SetAttr {
            obj: String,
            field: String,
            expr: String,
        },
    }

    struct TestJinjaEnv<'a> {
        bos_token: &'a str,
        messages: &'a [(&'a str, &'a str)],
        add_generation_prompt: bool,
        loop_var: Option<(&'a str, (&'a str, &'a str), i64)>,
        namespaces: HashMap<String, HashMap<String, TestJinjaVal>>,
    }

    fn find_jinja_close(src: &str, open_end: usize, close: &str) -> Result<usize, String> {
        let bytes = src.as_bytes();
        let close_bytes = close.as_bytes();
        let mut i = open_end;
        let mut in_single = false;
        while i + close_bytes.len() <= bytes.len() {
            if in_single {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\'' {
                    in_single = false;
                }
                i += 1;
                continue;
            }
            if bytes[i] == b'\'' {
                in_single = true;
                i += 1;
                continue;
            }
            if &bytes[i..i + close_bytes.len()] == close_bytes {
                return Ok(i);
            }
            i += 1;
        }
        Err(format!("unclosed Jinja delimiter {close} in {src}"))
    }

    fn lex_test_jinja(src: &str) -> Result<Vec<TestJinjaTok>, String> {
        let mut tokens = Vec::new();
        let mut rest = src;
        let mut trim_next = false;
        while !rest.is_empty() {
            let next_expr = rest.find("{{");
            let next_tag = rest.find("{%");
            let next = match (next_expr, next_tag) {
                (Some(a), Some(b)) => Some((a.min(b), a < b)),
                (Some(a), None) => Some((a, true)),
                (None, Some(b)) => Some((b, false)),
                (None, None) => None,
            };
            let Some((pos, is_expr)) = next else {
                let text = if trim_next { rest.trim_start() } else { rest };
                if !text.is_empty() {
                    tokens.push(TestJinjaTok::Text(text.to_string()));
                }
                break;
            };
            let close = if is_expr { "}}" } else { "%}" };
            let end = find_jinja_close(rest, pos + 2, close)?;
            let inner = &rest[pos + 2..end];
            let trim_prev = inner.starts_with('-');
            let trim_after = inner.ends_with('-');
            let mut prefix = &rest[..pos];
            if trim_next {
                prefix = prefix.trim_start();
            }
            if trim_prev {
                prefix = prefix.trim_end();
            }
            if !prefix.is_empty() {
                tokens.push(TestJinjaTok::Text(prefix.to_string()));
            }
            let trimmed = inner.strip_prefix('-').unwrap_or(inner);
            let body = trimmed
                .strip_suffix('-')
                .unwrap_or(trimmed)
                .trim()
                .to_string();
            tokens.push(if is_expr {
                TestJinjaTok::Expr(body)
            } else {
                TestJinjaTok::Tag(body)
            });
            trim_next = trim_after;
            rest = &rest[end + 2..];
        }
        Ok(tokens)
    }

    fn split_top_level<'a>(expr: &'a str, sep: &str) -> Vec<&'a str> {
        let mut parts = Vec::new();
        let bytes = expr.as_bytes();
        let sep_bytes = sep.as_bytes();
        let mut in_single = false;
        let mut depth = 0usize;
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if in_single {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\'' {
                    in_single = false;
                }
                i += 1;
                continue;
            }
            match bytes[i] {
                b'\'' => {
                    in_single = true;
                    i += 1;
                }
                b'(' | b'[' => {
                    depth += 1;
                    i += 1;
                }
                b')' | b']' => {
                    depth = depth.saturating_sub(1);
                    i += 1;
                }
                _ if depth == 0
                    && i + sep_bytes.len() <= bytes.len()
                    && &bytes[i..i + sep_bytes.len()] == sep_bytes =>
                {
                    parts.push(expr[start..i].trim());
                    i += sep_bytes.len();
                    start = i;
                }
                _ => i += 1,
            }
        }
        parts.push(expr[start..].trim());
        parts
    }

    fn parse_test_jinja_block(
        tokens: &[TestJinjaTok],
        pos: &mut usize,
        stop_tags: &[&str],
    ) -> Result<(Vec<TestJinjaNode>, Option<String>), String> {
        let mut nodes = Vec::new();
        while *pos < tokens.len() {
            match &tokens[*pos] {
                TestJinjaTok::Text(t) => {
                    nodes.push(TestJinjaNode::Text(t.clone()));
                    *pos += 1;
                }
                TestJinjaTok::Expr(e) => {
                    nodes.push(TestJinjaNode::Expr(e.clone()));
                    *pos += 1;
                }
                TestJinjaTok::Tag(tag) => {
                    if stop_tags
                        .iter()
                        .any(|s| tag == *s || tag.starts_with(&format!("{s} ")))
                    {
                        let found = tag.clone();
                        *pos += 1;
                        return Ok((nodes, Some(found)));
                    }
                    if let Some(rest) = tag.strip_prefix("for ") {
                        let var = rest
                            .strip_suffix(" in messages")
                            .ok_or_else(|| format!("unsupported for tag: {tag}"))?
                            .trim()
                            .to_string();
                        *pos += 1;
                        let (body, end) = parse_test_jinja_block(tokens, pos, &["endfor"])?;
                        if end.as_deref() != Some("endfor") {
                            return Err("missing endfor".to_string());
                        }
                        nodes.push(TestJinjaNode::For { var, body });
                    } else if let Some(cond) = tag.strip_prefix("if ") {
                        *pos += 1;
                        let mut branches = Vec::new();
                        let mut cur_cond = cond.trim().to_string();
                        let mut else_body = Vec::new();
                        loop {
                            let (body, stop) =
                                parse_test_jinja_block(tokens, pos, &["elif", "else", "endif"])?;
                            let Some(stop) = stop else {
                                return Err("missing endif".to_string());
                            };
                            branches.push((cur_cond, body));
                            if stop == "endif" {
                                break;
                            } else if stop == "else" {
                                let (eb, end) = parse_test_jinja_block(tokens, pos, &["endif"])?;
                                if end.as_deref() != Some("endif") {
                                    return Err("missing endif after else".to_string());
                                }
                                else_body = eb;
                                break;
                            } else if let Some(next_cond) = stop.strip_prefix("elif ") {
                                cur_cond = next_cond.trim().to_string();
                            } else {
                                return Err(format!("unexpected tag in if: {stop}"));
                            }
                        }
                        nodes.push(TestJinjaNode::If {
                            branches,
                            else_body,
                        });
                    } else if let Some(rest) = tag.strip_prefix("set ") {
                        let (lhs, rhs) = rest
                            .split_once('=')
                            .ok_or_else(|| format!("malformed set tag: {tag}"))?;
                        let lhs = lhs.trim();
                        let rhs = rhs.trim();
                        if let Some(inner) = rhs
                            .strip_prefix("namespace(")
                            .and_then(|s| s.strip_suffix(')'))
                        {
                            let mut fields = Vec::new();
                            for item in split_top_level(inner, ",") {
                                let (k, v) = item
                                    .split_once('=')
                                    .ok_or_else(|| format!("malformed namespace field: {item}"))?;
                                fields.push((k.trim().to_string(), v.trim().to_string()));
                            }
                            nodes.push(TestJinjaNode::SetNs {
                                name: lhs.to_string(),
                                fields,
                            });
                        } else if let Some((obj, field)) = lhs.split_once('.') {
                            nodes.push(TestJinjaNode::SetAttr {
                                obj: obj.trim().to_string(),
                                field: field.trim().to_string(),
                                expr: rhs.to_string(),
                            });
                        } else {
                            return Err(format!("unsupported set target: {tag}"));
                        }
                        *pos += 1;
                    } else {
                        return Err(format!("unsupported Jinja tag: {tag}"));
                    }
                }
            }
        }
        Ok((nodes, None))
    }

    fn eval_test_jinja_expr(expr: &str, env: &TestJinjaEnv<'_>) -> Result<TestJinjaVal, String> {
        let expr = expr.trim();
        let and_parts = split_top_level(expr, " and ");
        if and_parts.len() > 1 {
            for part in and_parts {
                if !eval_test_jinja_expr(part, env)?.truthy() {
                    return Ok(TestJinjaVal::Bool(false));
                }
            }
            return Ok(TestJinjaVal::Bool(true));
        }
        let eq_parts = split_top_level(expr, " == ");
        if eq_parts.len() == 2 {
            return Ok(TestJinjaVal::Bool(
                eval_test_jinja_expr(eq_parts[0], env)? == eval_test_jinja_expr(eq_parts[1], env)?,
            ));
        }
        let add_parts = split_top_level(expr, " + ");
        if add_parts.len() > 1 {
            let mut out = String::new();
            for part in add_parts {
                match eval_test_jinja_expr(part, env)? {
                    TestJinjaVal::Str(s) => out.push_str(&s),
                    other => return Err(format!("expected string in +, got {other:?}")),
                }
            }
            return Ok(TestJinjaVal::Str(out));
        }
        if let Some(inner) = expr.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
            let mut out = String::new();
            let mut chars = inner.chars();
            while let Some(c) = chars.next() {
                if c == '\\' {
                    match chars.next() {
                        Some('n') => out.push('\n'),
                        Some('t') => out.push('\t'),
                        Some('r') => out.push('\r'),
                        Some('\\') => out.push('\\'),
                        Some('\'') => out.push('\''),
                        other => return Err(format!("unsupported escape \\{other:?}")),
                    }
                } else {
                    out.push(c);
                }
            }
            return Ok(TestJinjaVal::Str(out));
        }
        if expr == "true" {
            return Ok(TestJinjaVal::Bool(true));
        }
        if expr == "false" {
            return Ok(TestJinjaVal::Bool(false));
        }
        if let Ok(n) = expr.parse::<i64>() {
            return Ok(TestJinjaVal::Int(n));
        }
        if expr == "bos_token" {
            return Ok(TestJinjaVal::Str(env.bos_token.to_string()));
        }
        if expr == "add_generation_prompt" {
            return Ok(TestJinjaVal::Bool(env.add_generation_prompt));
        }
        if expr == "loop.index0" {
            let (_, _, idx) = env
                .loop_var
                .ok_or_else(|| "loop.index0 outside loop".to_string())?;
            return Ok(TestJinjaVal::Int(idx));
        }
        if let Some((var, key)) = expr
            .split_once("['")
            .and_then(|(v, rest)| rest.strip_suffix("']").map(|k| (v.trim(), k)))
        {
            let (loop_name, (role, content), _) = env
                .loop_var
                .ok_or_else(|| format!("subscript {expr} outside loop"))?;
            if var != loop_name {
                return Err(format!("unknown loop variable {var}"));
            }
            return match key {
                "role" => Ok(TestJinjaVal::Str(role.to_string())),
                "content" => Ok(TestJinjaVal::Str(content.to_string())),
                _ => Err(format!("unknown message key {key}")),
            };
        }
        if let Some((obj, field)) = expr.split_once('.') {
            return env
                .namespaces
                .get(obj.trim())
                .and_then(|m| m.get(field.trim()))
                .cloned()
                .ok_or_else(|| format!("unknown namespace field {expr}"));
        }
        Err(format!("unsupported Jinja expression: {expr}"))
    }

    fn eval_test_jinja_nodes<'a>(
        nodes: &'a [TestJinjaNode],
        env: &mut TestJinjaEnv<'a>,
        out: &mut String,
    ) -> Result<(), String> {
        for node in nodes {
            match node {
                TestJinjaNode::Text(t) => out.push_str(t),
                TestJinjaNode::Expr(e) => match eval_test_jinja_expr(e, env)? {
                    TestJinjaVal::Str(s) => out.push_str(&s),
                    TestJinjaVal::Int(n) => out.push_str(&n.to_string()),
                    TestJinjaVal::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                },
                TestJinjaNode::For { var, body } => {
                    let prev = env.loop_var;
                    for (idx, &msg) in env.messages.iter().enumerate() {
                        env.loop_var = Some((var.as_str(), msg, idx as i64));
                        eval_test_jinja_nodes(body, env, out)?;
                    }
                    env.loop_var = prev;
                }
                TestJinjaNode::If {
                    branches,
                    else_body,
                } => {
                    let mut matched = false;
                    for (cond, body) in branches {
                        if eval_test_jinja_expr(cond, env)?.truthy() {
                            eval_test_jinja_nodes(body, env, out)?;
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        eval_test_jinja_nodes(else_body, env, out)?;
                    }
                }
                TestJinjaNode::SetNs { name, fields } => {
                    let mut map = HashMap::new();
                    for (k, v) in fields {
                        map.insert(k.clone(), eval_test_jinja_expr(v, env)?);
                    }
                    env.namespaces.insert(name.clone(), map);
                }
                TestJinjaNode::SetAttr { obj, field, expr } => {
                    let val = eval_test_jinja_expr(expr, env)?;
                    env.namespaces
                        .get_mut(obj)
                        .ok_or_else(|| format!("unknown namespace {obj}"))?
                        .insert(field.clone(), val);
                }
            }
        }
        Ok(())
    }

    fn render_exported_jinja(
        src: &str,
        bos_token: &str,
        messages: &[(&str, &str)],
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let tokens = lex_test_jinja(src)?;
        let mut pos = 0;
        let (nodes, extra) = parse_test_jinja_block(&tokens, &mut pos, &[])?;
        if let Some(tag) = extra {
            return Err(format!("unexpected closing tag {tag}"));
        }
        let mut env = TestJinjaEnv {
            bos_token,
            messages,
            add_generation_prompt,
            loop_var: None,
            namespaces: HashMap::new(),
        };
        let mut out = String::new();
        eval_test_jinja_nodes(&nodes, &mut env, &mut out)?;
        Ok(out)
    }

    #[test]
    fn exported_jinja_templates_match_encode_templated_token_ids() -> Result<(), String> {
        let cases: &[(&[&str], bool, Option<&str>, ChatTemplate)] = &[
            (
                &["<|im_start|>", "<|im_end|>"],
                false,
                None,
                ChatTemplate::ChatMl,
            ),
            (&LLAMA3_SPECIALS, true, None, ChatTemplate::Llama3),
            (
                &LLAMA3_SPECIALS,
                true,
                Some("<|begin_of_text|>"),
                ChatTemplate::Llama3,
            ),
            (
                &["<|user|>", "<|assistant|>"],
                false,
                None,
                ChatTemplate::Zephyr,
            ),
            (
                &["<|user|>", "<|assistant|>"],
                false,
                Some("<s>"),
                ChatTemplate::Zephyr,
            ),
            (&["[INST]", "[/INST]"], false, None, ChatTemplate::Mistral),
            (
                &["[INST]", "[/INST]"],
                false,
                Some("<s>"),
                ChatTemplate::Mistral,
            ),
        ];
        let conversations: &[&[(&str, &str)]] = &[
            &[("user", "Hi")],
            &[("system", "Be brief."), ("user", "Hi")],
            &[
                ("system", "Rule one."),
                ("system", "Rule two."),
                ("user", "Hi"),
                ("assistant", "Hey"),
                ("user", "Bye"),
            ],
        ];
        for &(specials, llama3, post_bos, template) in cases {
            let tok = templated(specials, llama3, post_bos)?;
            assert_eq!(tok.chat_template(), Some(template));
            let bos_token = tok
                .id_to_token
                .get(&tok.bos_token_id)
                .ok_or("missing bos token string")?;
            // The engine that reads a merged model back.
            let (engine, _) =
                crate::chat_template::ChatTemplate::from_texts(Some(template.jinja()), None, None)
                    .map_err(|e| format!("cannot parse the {template:?} template: {e}"))?
                    .ok_or_else(|| format!("no engine template for {template:?}"))?;
            let engine = engine.with_tokens(vec![(
                "bos_token".to_string(),
                crate::chat_template::Value::str(bos_token),
            )]);
            for &msgs in conversations {
                let rendered = render_exported_jinja(template.jinja(), bos_token, msgs, true)?;
                let jinja_ids = tok.encode_continuation(&rendered)?;
                let templated_ids =
                    tok.encode_templated(template, &template.format_messages(msgs))?;
                assert_eq!(
                    jinja_ids, templated_ids,
                    "token id mismatch for {template:?} (post_bos={post_bos:?}, msgs={msgs:?}); rendered={rendered:?}"
                );
                let list = msgs
                    .iter()
                    .map(|&(role, content)| {
                        crate::chat_template::Value::dict([
                            ("role", crate::chat_template::Value::str(role)),
                            ("content", crate::chat_template::Value::str(content)),
                        ])
                    })
                    .collect();
                // `render` sets `add_generation_prompt` to true.
                let engine_rendered = engine
                    .render(crate::chat_template::Value::list(list), None, Vec::new())
                    .map_err(|e| {
                        format!(
                            "cannot render {template:?} (post_bos={post_bos:?}, msgs={msgs:?}): {e}"
                        )
                    })?;
                assert_eq!(
                    engine_rendered, rendered,
                    "engine text mismatch for {template:?} (post_bos={post_bos:?}, msgs={msgs:?}); engine={engine_rendered:?} interpreter={rendered:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn unparseable_chat_template_warns_and_leaves_tokenizer_usable() -> TestResult {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-tokenizer-bad-tpl-{}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::create_dir_all(&dir)?;
        let mut json = byte_level_tokenizer_json();
        json["model"]["vocab"]["<|im_start|>"] = serde_json::json!(259);
        json["model"]["vocab"]["<|im_end|>"] = serde_json::json!(260);
        std::fs::write(dir.join("tokenizer.json"), json.to_string())?;

        // 1. Broken chat_template in tokenizer_config.json leaves Tokenizer::from_file usable.
        let bad_cfg = serde_json::json!({
            "bos_token": "<|im_start|>",
            "eos_token": "<|im_end|>",
            "chat_template": "{{ 1 + }}"
        });
        std::fs::write(dir.join("tokenizer_config.json"), bad_cfg.to_string())?;
        let tok_cfg = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        assert!(!tok_cfg.has_released_chat_template());
        assert_eq!(tok_cfg.chat_template(), Some(ChatTemplate::ChatMl));
        let ids = tok_cfg.encode("hello")?;
        assert!(!ids.is_empty());
        assert_eq!(tok_cfg.decode(&ids)?, "hello");

        // 2. Broken standalone chat_template.jinja also leaves Tokenizer::from_file usable.
        std::fs::write(dir.join("chat_template.jinja"), "{% if %}")?;
        let tok_jinja = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        assert!(!tok_jinja.has_released_chat_template());
        assert_eq!(tok_jinja.decode(&tok_jinja.encode("hello")?)?, "hello");

        // 3. Invalid UTF-8 chat_template.jinja also warns and falls back cleanly.
        let jinja_path = dir.join("chat_template.jinja");
        std::fs::write(&jinja_path, [0xff_u8, 0xfe_u8])?;
        let tok_utf8 = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        assert!(!tok_utf8.has_released_chat_template());
        assert_eq!(tok_utf8.chat_template(), Some(ChatTemplate::ChatMl));
        assert_eq!(tok_utf8.decode(&tok_utf8.encode("hello")?)?, "hello");

        // 4. Unreadable chat_template.jinja (mode 000) warns and falls back cleanly.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(&jinja_path, "{{ messages[0].content }}")?;
            std::fs::set_permissions(&jinja_path, std::fs::Permissions::from_mode(0o000))?;
            let unreadable = std::fs::read_to_string(&jinja_path).is_err();
            let res = Tokenizer::from_file(dir.join("tokenizer.json"));
            std::fs::set_permissions(&jinja_path, std::fs::Permissions::from_mode(0o644))?;
            if unreadable {
                let tok_perm = res?;
                assert!(!tok_perm.has_released_chat_template());
                assert_eq!(tok_perm.chat_template(), Some(ChatTemplate::ChatMl));
                assert_eq!(tok_perm.decode(&tok_perm.encode("hello")?)?, "hello");
            }
        }

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn sample_top_matches_whole_row_sampling() {
        let l = [-1.0_f32, 2.5, 4.0, 3.2, 0.5, 1.0];
        let mut o: Vec<_> = (0..6u32).map(|i| (i, l[i as usize])).collect();
        o.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (t, k, p, n) in [(0.0_f32, 0, 1.0, 1), (0.8, 3, 0.9, 3), (1.0, 0, 1.0, 2)] {
            let tot = l.iter().map(|&x| ((x - o[0].1) / t.max(1e-6)).exp()).sum();
            let (entries, total) = (o[..n].to_vec(), tot);
            let row = TopRow { entries, total };
            let mut a = Sampler::new(t, k, p, Some(7));
            let mut b = Sampler::new(t, k, p, Some(7));
            for _ in 0..8 {
                let got = a.sample_top(&row, 6).unwrap_or_else(|| a.sample(&l));
                assert_eq!(got, b.sample(&l));
            }
        }
    }

    #[test]
    fn chatml_template_with_bos_postprocessor_keeps_bos_with_pack_flag() -> TestResult {
        // ChatML vocabulary with `<|im_start|>` (259) and `<s>` (1), where the
        // post-processor prepends `<s>` (1), `tokenizer_config.json` ships a
        // ChatML chat_template and omits both `bos_token` and `add_bos_token`.
        let mut json = byte_level_tokenizer_json();
        json["model"]["vocab"]["<|im_start|>"] = 259.into();
        json["model"]["vocab"]["<|im_end|>"] = 260.into();
        let Some(added) = json["added_tokens"].as_array_mut() else {
            return Err("added_tokens must be an array".into());
        };
        for (id, content) in [(259, "<|im_start|>"), (260, "<|im_end|>")] {
            added.push(serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
        json["post_processor"] = serde_json::json!({
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}}
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}
            }
        });
        let cfg = serde_json::json!({
            "eos_token": "<|im_end|>",
            "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"
        });
        let tok_dir = Tokenizer::from_json_text(
            Path::new("tokenizer.json"),
            &json.to_string(),
            Some(&cfg.to_string()),
        )?;
        let tok_pack = Tokenizer::from_json_text_with_templates(
            Path::new("tokenizer.json"),
            &json.to_string(),
            Some(&cfg.to_string()),
            None,
            None,
            Some(true),
        )?;
        let dir_ids = tok_dir.encode_conversation(None, &["Hi"])?;
        let pack_ids = tok_pack.encode_conversation(None, &["Hi"])?;
        assert_eq!(dir_ids.first(), Some(&1), "directory adds <s>: {dir_ids:?}");
        assert_eq!(
            pack_ids, dir_ids,
            "pack with add_bos_token=true must keep the same BOS as the directory"
        );
        Ok(())
    }
}
