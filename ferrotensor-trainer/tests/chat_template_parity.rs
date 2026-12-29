//! Independent Jinja2 + HuggingFace `tokenizers` reference parity tests and
//! regression checks for shipped chat templates across SFT, DPO, and multi-turn
//! conversations.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_loader::tokenizer::{
    byte_level_tokenizer_json, with_chatml_tokens, BYTE_LEVEL_FIRST_BYTE_ID,
};
use ferrotensor_loader::{ChatTemplate, Tokenizer};
use ferrotensor_trainer::data::{
    append_chat_row, build_preference_pair, render_sft_row, ChatLoss, ChatMessage, ChatRole,
    ChatRow, Dataset, TextDataset,
};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct FixtureFile {
    cases: Vec<FixtureCase>,
}

#[derive(Deserialize)]
struct FixtureCase {
    name: String,
    tokenizer_json: serde_json::Value,
    tokenizer_config: serde_json::Value,
    exchange: FixtureExchange,
    conversation: Option<FixtureConversation>,
}

#[derive(Deserialize)]
struct FixtureExchange {
    system: Option<String>,
    prompt: String,
    response: String,
    prompt_ids: Vec<u32>,
    reply_ids: Vec<u32>,
}

#[derive(Deserialize)]
struct FixtureConversation {
    messages: Vec<FixtureMsg>,
    tokens: Vec<u32>,
    loss_mask: Vec<u8>,
}

#[derive(Deserialize)]
struct FixtureMsg {
    role: String,
    content: String,
}

fn load_fixture() -> FixtureFile {
    let raw = include_str!("fixtures/chat_template_reference.json");
    serde_json::from_str(raw).expect("parse chat_template_reference.json")
}

fn to_chat_messages(msgs: &[FixtureMsg]) -> Vec<ChatMessage> {
    msgs.iter()
        .map(|m| ChatMessage {
            role: match m.role.as_str() {
                "system" => ChatRole::System,
                "user" => ChatRole::User,
                "assistant" => ChatRole::Assistant,
                other => panic!("unexpected role {other}"),
            },
            content: m.content.clone(),
        })
        .collect()
}

fn make_tokenizer_with_template(template: &str, extra_specials: &[&str]) -> Tokenizer {
    let mut tok_json = byte_level_tokenizer_json();
    let vocab = tok_json["model"]["vocab"].as_object_mut().unwrap();
    let mut added = Vec::new();
    let mut next_id = 259u64;
    for &sp in extra_specials {
        let id = if let Some(existing) = vocab.get(sp) {
            existing.as_u64().unwrap()
        } else {
            let id = next_id;
            next_id += 1;
            vocab.insert(sp.to_string(), id.into());
            id
        };
        added.push(serde_json::json!({
            "id": id,
            "content": sp,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    tok_json["added_tokens"] = serde_json::Value::Array(added);
    let cfg = serde_json::json!({
        "bos_token": "<s>",
        "eos_token": "</s>",
        "add_bos_token": false,
        "chat_template": template
    });
    Tokenizer::from_json_text(
        Path::new("test.json"),
        &tok_json.to_string(),
        Some(&cfg.to_string()),
    )
    .expect("load tokenizer")
}

#[test]
fn independent_reference_fixture_matches_sft_dpo_and_conversations() {
    let fixture = load_fixture();
    assert!(!fixture.cases.is_empty());
    for case in &fixture.cases {
        let tok = Tokenizer::from_json_text(
            Path::new(&format!("{}.json", case.name)),
            &case.tokenizer_json.to_string(),
            Some(&case.tokenizer_config.to_string()),
        )
        .unwrap_or_else(|e| panic!("{}: failed to load tokenizer: {e}", case.name));

        // 1. SFT single exchange (`render_sft_row`)
        let (got_prompt, got_reply) = render_sft_row(
            &tok,
            &case.exchange.prompt,
            &case.exchange.response,
            case.exchange.system.as_deref(),
        )
        .unwrap_or_else(|e| panic!("{}: render_sft_row failed: {e}", case.name));
        assert_eq!(
            got_prompt, case.exchange.prompt_ids,
            "{}: SFT prompt_ids mismatch",
            case.name
        );
        assert_eq!(
            got_reply, case.exchange.reply_ids,
            "{}: SFT reply_ids mismatch",
            case.name
        );

        // 2. DPO (`build_preference_pair`) uses actual context for chosen & rejected
        let pair = build_preference_pair(
            &tok,
            &case.exchange.prompt,
            &case.exchange.response,
            "no",
            case.exchange.system.as_deref(),
            true,
            512,
        )
        .unwrap_or_else(|e| panic!("{}: build_preference_pair failed: {e}", case.name))
        .expect("pair fits");
        let mut expected_chosen = case.exchange.prompt_ids.clone();
        expected_chosen.extend(&case.exchange.reply_ids);
        assert_eq!(
            pair.chosen.input_ids,
            expected_chosen[..expected_chosen.len() - 1],
            "{}: DPO chosen input_ids mismatch",
            case.name
        );
        assert_eq!(
            pair.chosen.target_ids,
            expected_chosen[1..],
            "{}: DPO chosen target_ids mismatch",
            case.name
        );

        // 3. Multi-turn Conversation (`append_chat_row` with Response and All loss)
        if let Some(conv) = &case.conversation {
            let msgs = to_chat_messages(&conv.messages);
            let row = ChatRow::Conversation(msgs.clone());

            let (mut tokens, mut mask) = (Vec::new(), Vec::new());
            append_chat_row(&tok, &row, ChatLoss::Response, &mut tokens, &mut mask)
                .unwrap_or_else(|e| panic!("{}: append_chat_row(Response) failed: {e}", case.name));
            assert_eq!(
                tokens, conv.tokens,
                "{}: conversation tokens mismatch",
                case.name
            );
            assert_eq!(
                mask, conv.loss_mask,
                "{}: conversation loss_mask mismatch",
                case.name
            );

            // All-token loss (`ChatLoss::All`) must produce identical tokens and all-ones mask.
            let (mut all_tokens, mut all_mask) = (Vec::new(), Vec::new());
            append_chat_row(&tok, &row, ChatLoss::All, &mut all_tokens, &mut all_mask)
                .unwrap_or_else(|e| panic!("{}: append_chat_row(All) failed: {e}", case.name));
            assert_eq!(
                all_tokens, conv.tokens,
                "{}: conversation(All) tokens mismatch",
                case.name
            );
            assert_eq!(
                all_mask,
                vec![1u8; conv.tokens.len()],
                "{}: conversation(All) mask must be all ones",
                case.name
            );
        }
    }
}

#[test]
fn messages_length_prefix_template_does_not_drop_conversation_or_supervise_user() {
    // Template starting with {{ messages|length }} must not discard conversation tokens.
    let tok_len = make_tokenizer_with_template(
        "{{ messages|length }}{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% if m['role'] == 'assistant' %}<|end|>{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
        &["<|user|>", "<|assistant|>", "<|end|>"],
    );
    let row = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "yo".into(),
        },
    ]);
    let (mut tokens, mut mask) = (Vec::new(), Vec::new());
    append_chat_row(&tok_len, &row, ChatLoss::Response, &mut tokens, &mut mask).unwrap();
    assert!(
        !tokens.is_empty(),
        "conversation must not be truncated to 0"
    );
    let sup_text = tok_len
        .decode(
            &tokens
                .iter()
                .zip(&mask)
                .filter_map(|(&id, &m)| (m == 1).then_some(id))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    assert_eq!(sup_text, "yo", "only assistant reply should be supervised");
    assert_eq!(
        tokens
            .iter()
            .zip(&mask)
            .filter(|&(&id, &m)| m == 1 && id == 261)
            .count(),
        1,
        "closing <|end|> must be supervised"
    );

    // Template adding 'X' only when messages|length == 1 must never supervise user text,
    // and single-exchange SFT keeps the prompt as `chat` writes it while extracting the reply.
    let tok_one = make_tokenizer_with_template(
        "{% if messages|length == 1 %}X{% endif %}{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% if m['role'] == 'assistant' %}<|end|>{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
        &["<|user|>", "<|assistant|>", "<|end|>"],
    );
    let (mut t2, mut m2) = (Vec::new(), Vec::new());
    append_chat_row(&tok_one, &row, ChatLoss::Response, &mut t2, &mut m2).unwrap();
    let sup2 = tok_one
        .decode(
            &t2.iter()
                .zip(&m2)
                .filter_map(|(&id, &m)| (m == 1).then_some(id))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    assert_eq!(sup2, "yo", "user text 'hi' must NEVER be supervised");
    let (sft_prompt, sft_reply) = render_sft_row(&tok_one, "hi", "yo", None).unwrap();
    assert_eq!(
        sft_prompt,
        tok_one.encode_chat(None, "hi").unwrap(),
        "SFT prompt must stay identical to what `chat` writes"
    );
    assert_eq!(tok_one.decode(&sft_reply).unwrap(), "yo");
    assert_eq!(sft_reply.last(), Some(&261));

    // When a template emits no trackable assistant turn and mutates the prefix, refuse cleanly.
    let tok_unextractable = make_tokenizer_with_template(
        "{% if messages|length == 1 %}X{% endif %}<|user|>{{ messages[0]['content'] }}{% if messages|length > 1 %}<|assistant|>{{ messages[1]['content'] }}<|end|>{% endif %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
        &["<|user|>", "<|assistant|>", "<|end|>"],
    );
    assert!(
        render_sft_row(&tok_unextractable, "hi", "yo", None).is_err(),
        "untrackable prefix mutation must return Err"
    );
}

#[test]
fn assistant_trim_context_dependence_errors_and_newline_stop_are_honored() {
    // Template applying trim to assistant content trims " yo " -> "yo".
    let tok_trim = make_tokenizer_with_template(
        "{% for m in messages %}{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}{% else %}<|assistant|>{{ m['content'] | trim }}<|end|>{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
        &["<|user|>", "<|assistant|>", "<|end|>"],
    );
    let (_, reply) = render_sft_row(&tok_trim, "hi", " yo ", None).unwrap();
    assert_eq!(tok_trim.decode(&reply).unwrap(), "yo");
    assert_eq!(reply.last(), Some(&261));

    // Template requiring >= 2 messages works when [system, user] is passed.
    let tok_two = make_tokenizer_with_template(
        "{% if messages|length < 2 %}{{ raise_exception('need system and user') }}{% endif %}{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
        &["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"],
    );
    let (p, r) = render_sft_row(&tok_two, "hi", "yo", Some("sys")).unwrap();
    assert!(!p.is_empty());
    assert_eq!(tok_two.decode(&r).unwrap(), "yo");
    assert_eq!(r.last(), Some(&262));

    // Template rejecting closing assistant turn returns Err (never falls back silently).
    let tok_reject = make_tokenizer_with_template(
        "{% if messages[-1]['role'] == 'assistant' %}{{ raise_exception('no assistant close') }}{% endif %}{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
        &["<|user|>", "<|assistant|>"],
    );
    let err = render_sft_row(&tok_reject, "hi", "yo", None)
        .expect_err("template refusing closing assistant turn must return Err");
    assert!(
        err.contains("no assistant close"),
        "expected template error message, got: {err}"
    );

    // Newline-only turn terminator keeps '\n' and does not invent '</s>', even when
    // the reply ends with `</think>` or is empty and special tokens appear in the template.
    let tok_nl = make_tokenizer_with_template(
        "{% for m in messages %}{% if m['role'] == 'user' %}User: {{ m['content'] }}\n{% else %}<|assistant|>{{ m['content'] }}\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}{# <think></think> #}",
        &["<|assistant|>", "<think>", "</think>"],
    );
    let (_, nl_reply) = render_sft_row(&tok_nl, "hi", "yo", None).unwrap();
    assert_eq!(
        tok_nl.decode(&nl_reply).unwrap(),
        "yo\n",
        "newline turn terminator must be preserved"
    );
    assert_ne!(
        nl_reply.last(),
        Some(&tok_nl.eos_token_id),
        "must not invent eos_token_id when newline terminates the turn"
    );
    let (_, think_reply) = render_sft_row(&tok_nl, "hi", "<think>a</think>", None).unwrap();
    assert_eq!(
        think_reply.last(),
        Some(&(u32::from(b'\n') + 3)),
        "</think> must not be treated as a stop token that strips trailing newline"
    );
    let (_, empty_reply) = render_sft_row(&tok_nl, "hi", "", None).unwrap();
    assert_eq!(
        empty_reply,
        vec![u32::from(b'\n') + 3],
        "<|assistant|> must not strip the terminating newline of an empty reply"
    );
    let nl_conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "yo".into(),
        },
    ]);
    let (mut nl_t, mut nl_m) = (Vec::new(), Vec::new());
    append_chat_row(&tok_nl, &nl_conv, ChatLoss::Response, &mut nl_t, &mut nl_m).unwrap();
    let nl_sup: Vec<u32> = nl_t
        .iter()
        .zip(&nl_m)
        .filter_map(|(&id, &m)| (m == 1).then_some(id))
        .collect();
    assert_eq!(
        tok_nl.decode(&nl_sup).unwrap(),
        "yo\n",
        "newline turn terminator must remain supervised in Conversation rows"
    );

    // Template that closes a turn only when another follows must append a stop token.
    let tok_no_close = make_tokenizer_with_template(
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% if not loop.last %}</s>{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
        &["<|user|>", "<|assistant|>", "</s>"],
    );
    let (_, closed_reply) = render_sft_row(&tok_no_close, "hi", "yo", None).unwrap();
    assert_eq!(
        closed_reply.last(),
        Some(&2),
        "must append stop token when assistant turn writes no turn-end marker"
    );
    assert_eq!(tok_no_close.decode(&closed_reply).unwrap(), "yo");
}

#[test]
fn bos_post_processor_with_language_marker_or_eos_is_detected_and_deduped() {
    // Post-processor prepending [<s>, <en>] (and optionally appending </s>).
    for append_eos in [false, true] {
        let mut tok_json = with_chatml_tokens(byte_level_tokenizer_json()).unwrap();
        let vocab = tok_json["model"]["vocab"].as_object_mut().unwrap();
        vocab.insert("<en>".to_string(), 261u64.into());
        let added = tok_json["added_tokens"].as_array_mut().unwrap();
        added.push(serde_json::json!({
            "id": 1, "content": "<s>", "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }));
        added.push(serde_json::json!({
            "id": 2, "content": "</s>", "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }));
        added.push(serde_json::json!({
            "id": 261, "content": "<en>", "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }));
        let mut single = vec![
            serde_json::json!({"SpecialToken": {"id": "<s>", "type_id": 0}}),
            serde_json::json!({"SpecialToken": {"id": "<en>", "type_id": 0}}),
            serde_json::json!({"Sequence": {"id": "A", "type_id": 0}}),
        ];
        if append_eos {
            single.push(serde_json::json!({"SpecialToken": {"id": "</s>", "type_id": 0}}));
        }
        tok_json["post_processor"] = serde_json::json!({
            "type": "TemplateProcessing",
            "single": single,
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}}
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
                "<en>": {"id": "<en>", "ids": [261], "tokens": ["<en>"]}
            }
        });
        let tok =
            Tokenizer::from_json_text(Path::new("lang.json"), &tok_json.to_string(), None).unwrap();
        assert_eq!(
            tok.prepended_bos_token(),
            Some((1, "<s>")),
            "append_eos={append_eos}: must detect prepended BOS even with <en> language marker"
        );
        // [<s>, <en>, <s>, ...] must deduplicate the second BOS while keeping [<s>, <en>, ...].
        let ids = tok.encode_released_prompt("<s>hi").unwrap();
        assert_eq!(
            &ids[..2],
            &[1, 261],
            "append_eos={append_eos}: BOS must stay before <en>"
        );
        assert_eq!(
            ids.iter().filter(|&&id| id == 1).count(),
            1,
            "append_eos={append_eos}: duplicate BOS after <en> must be removed"
        );

        // Released template with add_bos_token=None and trailing post-processor EOS:
        // SFT reply_ids must not leak the trailing (0,0) `</s>`, and Conversation masking must succeed.
        let rel_cfg = serde_json::json!({
            "bos_token": "<s>",
            "eos_token": "<|im_end|>",
            "chat_template": "{{ bos_token }}{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        });
        let rel_tok = Tokenizer::from_json_text(
            Path::new("lang-rel.json"),
            &tok_json.to_string(),
            Some(&rel_cfg.to_string()),
        )
        .unwrap();
        let (sp, sr) = render_sft_row(&rel_tok, "hi", "yo", None).unwrap();
        assert_eq!(&sp[..2], &[1, 261]);
        assert_eq!(
            sr.last(),
            Some(&260),
            "append_eos={append_eos}: SFT reply must end on <|im_end|>, not leaked post-processor </s>"
        );
        assert!(
            !sr.contains(&2),
            "append_eos={append_eos}: trailing post-processor </s> must not leak into reply_ids"
        );
        let conv = ChatRow::Conversation(vec![
            ChatMessage {
                role: ChatRole::User,
                content: "hi".into(),
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "yo".into(),
            },
        ]);
        let (mut ct, mut cm) = (Vec::new(), Vec::new());
        append_chat_row(&rel_tok, &conv, ChatLoss::Response, &mut ct, &mut cm).unwrap();
        if append_eos {
            assert_eq!(ct.last(), Some(&2));
            assert_eq!(
                cm.last(),
                Some(&0),
                "trailing post-processor </s> must stay unsupervised"
            );
        }
        let sup: Vec<u32> = ct
            .iter()
            .zip(&cm)
            .filter_map(|(&id, &m)| (m == 1).then_some(id))
            .collect();
        assert_eq!(sup, sr);
    }
}

#[test]
fn real_published_templates_loop_header_reasoning_generation_and_system_work() {
    // 1. Real TinyLlama-1.1B-Chat-v1.0 & OLMo-2-1124-7B-Instruct (`loop.last and add_generation_prompt` inside `for`).
    let tinyllama_tpl = "{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '<|user|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'system' %}\n{{ '<|system|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'assistant' %}\n{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}";
    let olmo2_tpl = "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>\n' + message['content'] + '\n' }}{% elif message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '\n' }}{% elif message['role'] == 'assistant' %}{% if not loop.last %}{{ '<|assistant|>\n'  + message['content'] + eos_token + '\n' }}{% else %}{{ '<|assistant|>\n'  + message['content'] + eos_token }}{% endif %}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}{% endfor %}";
    for (name, tpl, stop_tok) in [
        ("TinyLlama", tinyllama_tpl, "</s>"),
        ("OLMo-2", olmo2_tpl, "</s>"),
    ] {
        let tok = make_tokenizer_with_template(
            tpl,
            &["<|system|>", "<|user|>", "<|assistant|>", stop_tok],
        );
        let row = ChatRow::Conversation(vec![
            ChatMessage {
                role: ChatRole::User,
                content: "hi".into(),
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "yo".into(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: "a".into(),
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "b".into(),
            },
        ]);
        let (mut ids, mut mask) = (Vec::new(), Vec::new());
        append_chat_row(&tok, &row, ChatLoss::Response, &mut ids, &mut mask).unwrap();
        let asst_id = tok.encode_continuation("<|assistant|>").unwrap()[0];
        assert!(
            ids.iter()
                .zip(&mask)
                .all(|(&id, &m)| id != asst_id || m == 0),
            "{name}: <|assistant|> header must have loss_mask == 0"
        );
        let sup: Vec<u32> = ids
            .iter()
            .zip(&mask)
            .filter_map(|(&id, &m)| (m == 1).then_some(id))
            .collect();
        assert_eq!(
            tok.decode(&sup).unwrap(),
            "yob",
            "{name}: only reply text + stop token supervised"
        );
        assert_eq!(
            sup.iter().filter(|&&id| id == 2).count(),
            2,
            "{name}: both closing stop tokens supervised"
        );
        let (p, r) = render_sft_row(&tok, "hi", "yo", None).unwrap();
        assert!(
            p.contains(&asst_id),
            "{name}: SFT prompt includes assistant header"
        );
        assert_eq!(tok.decode(&r).unwrap(), "yo");
        assert_eq!(r.last(), Some(&2));
    }

    // 2. Real DeepSeek-R1-Distill-Qwen (plain + <think> SFT, DPO, and multi-turn).
    let ds_r1_tpl = "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{% set content = message['content'] %}{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor -%}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜><think>\n'}}{% endif %}";
    let ds_r1 = make_tokenizer_with_template(
        ds_r1_tpl,
        &[
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜end▁of▁sentence｜>",
            "<think>",
            "</think>",
        ],
    );
    let (p_plain, r_plain) = render_sft_row(&ds_r1, "2+2?", "4", Some("Be brief.")).unwrap();
    assert!(!p_plain.is_empty());
    assert_eq!(ds_r1.decode(&r_plain).unwrap(), "4");
    let (_, r_think) = render_sft_row(&ds_r1, "2+2?", "<think>\n2+2=4\n</think>\n4", None).unwrap();
    assert_eq!(ds_r1.decode(&r_think).unwrap(), "\n4");
    assert!(
        build_preference_pair(&ds_r1, "2+2?", "4", "5", Some("Be brief."), true, 256)
            .unwrap()
            .is_some()
    );
    let ds_conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "yo".into(),
        },
        ChatMessage {
            role: ChatRole::User,
            content: "2+2?".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "<think>\nstep\n</think>\n4".into(),
        },
    ]);
    let (mut ds_t, mut ds_m) = (Vec::new(), Vec::new());
    append_chat_row(&ds_r1, &ds_conv, ChatLoss::Response, &mut ds_t, &mut ds_m).unwrap();
    let ds_sup: Vec<u32> = ds_t
        .iter()
        .zip(&ds_m)
        .filter_map(|(&id, &m)| (m == 1).then_some(id))
        .collect();
    assert_eq!(ds_r1.decode(&ds_sup).unwrap(), "yo\n4");

    // 3. Real Mistral-7B-Instruct-v0.3 with `system` in SFT and DPO keeps `system` in prompt.
    let mistral_v03_tpl = "{%- if messages[0][\"role\"] == \"system\" %}{%- set system_message = messages[0][\"content\"] %}{%- set loop_messages = messages[1:] %}{%- else %}{%- set loop_messages = messages %}{%- endif %}{{- bos_token }}{%- for message in loop_messages %}{%- if message[\"role\"] == \"user\" %}{%- if loop.last and system_message is defined %}{{- \"[INST] \" + system_message + \"\\n\\n\" + message[\"content\"] + \"[/INST]\" }}{%- else %}{{- \"[INST] \" + message[\"content\"] + \"[/INST]\" }}{%- endif %}{%- elif message[\"role\"] == \"assistant\" %}{{- \" \" + message[\"content\"]|trim + eos_token }}{%- endif %}{%- endfor %}";
    let mistral = make_tokenizer_with_template(mistral_v03_tpl, &["<s>", "</s>"]);
    let (mp, mr) = render_sft_row(&mistral, "hi", "yo", Some("Be brief.")).unwrap();
    assert_eq!(
        mistral.decode(&mp).unwrap(),
        "[INST] Be brief.\n\nhi[/INST]"
    );
    assert_eq!(mistral.decode(&mr).unwrap(), " yo");
    assert_eq!(mr.last(), Some(&2));
    assert!(
        build_preference_pair(&mistral, "hi", "yo", "no", Some("Be brief."), true, 256)
            .unwrap()
            .is_some()
    );

    // 4. Real Qwen3.5-0.8B reasoning SFT produces ONE `<think>` block, and multi-turn masks cleanly.
    let qwen35_tpl = "{%- macro render_content(content) %}{{- content }}{%- endmacro %}{%- set ns = namespace(last_query_index=messages|length - 1) %}{%- for message in messages[::-1] %}{%- set index = (messages|length - 1) - loop.index0 %}{%- if message.role == 'user' %}{%- set ns.last_query_index = index %}{%- break %}{%- endif %}{%- endfor %}{%- for message in messages %}{%- set content = render_content(message.content)|trim %}{%- if message.role == 'user' %}{{- '<|im_start|>user\n' + content + '<|im_end|>\n' }}{%- elif message.role == 'assistant' %}{%- set reasoning_content = '' %}{%- if '</think>' in content %}{%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}{%- set content = content.split('</think>')[-1].lstrip('\n') %}{%- endif %}{%- set reasoning_content = reasoning_content|trim %}{%- if loop.index0 > ns.last_query_index %}{{- '<|im_start|>assistant\n<think>\n' + reasoning_content + '\n</think>\n\n' + content + '<|im_end|>\n' }}{%- else %}{{- '<|im_start|>assistant\n' + content + '<|im_end|>\n' }}{%- endif %}{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is defined and enable_thinking is true %}{{- '<think>\n' }}{%- else %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}";
    let qwen35 = make_tokenizer_with_template(
        qwen35_tpl,
        &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
    );
    let think_id = qwen35.encode_continuation("<think>").unwrap()[0];
    let (q35_p, q35_r) =
        render_sft_row(&qwen35, "2+2?", "<think>\nstep\n</think>\n\n4", None).unwrap();
    let q35_full = [q35_p.clone(), q35_r.clone()].concat();
    assert_eq!(
        q35_full.iter().filter(|&&id| id == think_id).count(),
        1,
        "Qwen3.5 reasoning SFT must emit exactly ONE <think> block"
    );
    assert_eq!(qwen35.decode(&q35_r).unwrap(), "step\n\n\n4");
    let (_, q35_plain_r) = render_sft_row(&qwen35, "2+2?", "4", None).unwrap();
    assert_eq!(qwen35.decode(&q35_plain_r).unwrap(), "4");
    let q35_conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "ans1".into(),
        },
        ChatMessage {
            role: ChatRole::User,
            content: "2+2?".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "<think>\nstep\n</think>\n\n4".into(),
        },
    ]);
    let (mut q35_t, mut q35_m) = (Vec::new(), Vec::new());
    append_chat_row(
        &qwen35,
        &q35_conv,
        ChatLoss::Response,
        &mut q35_t,
        &mut q35_m,
    )
    .unwrap();
    let q35_sup: Vec<u32> = q35_t
        .iter()
        .zip(&q35_m)
        .filter_map(|(&id, &m)| (m == 1).then_some(id))
        .collect();
    assert_eq!(qwen35.decode(&q35_sup).unwrap(), "ans1step\n\n\n4");

    // 5. Real Qwen3.8-27B `{% generation %}...{% endgeneration %}` spans + multi-turn.
    let qwen38_tpl = "{%- for message in messages %}{%- if message.role == 'user' %}{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}{%- elif message.role == 'assistant' %}{{- '<|im_start|>assistant\n' }}{%- generation %}{{- '<think>\n\n</think>\n\n' + message.content + '<|im_end|>' }}{%- endgeneration %}{{- '\n' }}{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}";
    let qwen38 = make_tokenizer_with_template(
        qwen38_tpl,
        &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
    );
    let q38_conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "yo".into(),
        },
        ChatMessage {
            role: ChatRole::User,
            content: "next".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "ok".into(),
        },
    ]);
    let (mut q38_t, mut q38_m) = (Vec::new(), Vec::new());
    append_chat_row(
        &qwen38,
        &q38_conv,
        ChatLoss::Response,
        &mut q38_t,
        &mut q38_m,
    )
    .unwrap();
    let q38_think = qwen38.encode_continuation("<think>").unwrap()[0];
    assert_eq!(
        q38_t
            .iter()
            .zip(&q38_m)
            .filter(|&(&id, &m)| id == q38_think && m == 1)
            .count(),
        2,
        "Qwen3.8 generation block must supervise <think> through <|im_end|> on every turn"
    );
}

#[test]
fn bpe_straddle_phi3_rstrip_trim_offsets_spaces_macro_spans_and_extra_keys() {
    // 1. Macro iterating `messages` must not corrupt SpanTracker.
    let macro_tpl = "{%- macro count_msgs(ms) %}{%- for m in ms %}{{ m['role'] }}{%- endfor %}{%- endmacro %}{%- set _ = count_msgs(messages) %}{%- for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% if m['role'] == 'assistant' %}<|end|>{% endif %}{%- endfor %}{%- if add_generation_prompt %}<|assistant|>{%- endif %}";
    let tok_macro =
        make_tokenizer_with_template(macro_tpl, &["<|user|>", "<|assistant|>", "<|end|>"]);
    let conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "yo".into(),
        },
    ]);
    let (mut mt, mut mm) = (Vec::new(), Vec::new());
    append_chat_row(&tok_macro, &conv, ChatLoss::Response, &mut mt, &mut mm).unwrap();
    let msup: Vec<u32> = mt
        .iter()
        .zip(&mm)
        .filter_map(|(&id, &m)| (m == 1).then_some(id))
        .collect();
    assert_eq!(tok_macro.decode(&msup).unwrap(), "yo");

    // 2. Phi-3 `rstrip: true` `<|end|>` + `ByteLevel` `trim_offsets: true` indentation spaces.
    let mut phi_json = byte_level_tokenizer_json();
    let vocab = phi_json["model"]["vocab"].as_object_mut().unwrap();
    vocab.insert("<|user|>".into(), 259u64.into());
    vocab.insert("<|assistant|>".into(), 260u64.into());
    vocab.insert("<|end|>".into(), 261u64.into());
    vocab.insert("ĠĠ".into(), 262u64.into());
    vocab.insert("ĠĠĠĠ".into(), 263u64.into());
    phi_json["model"]["merges"] = serde_json::json!(["Ġ Ġ", "ĠĠ ĠĠ"]);
    phi_json["post_processor"] = serde_json::json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true
    });
    phi_json["added_tokens"] = serde_json::json!([
        {"id": 259, "content": "<|user|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 260, "content": "<|assistant|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 261, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": true, "normalized": false, "special": true}
    ]);
    let phi_cfg = serde_json::json!({
        "bos_token": "<s>",
        "eos_token": "</s>",
        "add_bos_token": false,
        "chat_template": "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
    });
    let phi_tok = Tokenizer::from_json_text(
        Path::new("phi-rstrip.json"),
        &phi_json.to_string(),
        Some(&phi_cfg.to_string()),
    )
    .unwrap();
    let phi_conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "code".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "    \nx".into(),
        },
        ChatMessage {
            role: ChatRole::User,
            content: "more".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "    y".into(),
        },
    ]);
    let (mut pt, mut pm) = (Vec::new(), Vec::new());
    append_chat_row(&phi_tok, &phi_conv, ChatLoss::Response, &mut pt, &mut pm).unwrap();
    assert_eq!(
        pt.iter()
            .zip(&pm)
            .filter(|&(&id, &m)| id == 261 && m == 1)
            .count(),
        2,
        "Phi-3 rstrip:true <|end|> must be supervised on every turn, not only the last"
    );
    assert_eq!(
        pt.iter()
            .zip(&pm)
            .filter(|&(&id, &m)| id == 263 && m == 1)
            .count(),
        1,
        "trim_offsets:true 4-space indentation token inside reply 1 must be supervised"
    );
    assert_eq!(
        pt.iter()
            .zip(&pm)
            .filter(|&(&id, &m)| id == 262 && m == 1)
            .count(),
        1,
        "trim_offsets:true 2-space indentation token inside reply 2 must be supervised"
    );
    let phi_sup: Vec<u32> = pt
        .iter()
        .zip(&pm)
        .filter_map(|(&id, &m)| (m == 1).then_some(id))
        .collect();
    assert_eq!(
        phi_tok.decode(&phi_sup).unwrap(),
        "    \nx    y",
        "every leading indentation space inside replies must be preserved in supervised tokens"
    );

    // Header trailing space under trim_offsets:true stays mask=0 while reply leading space is mask=1.
    let space_hdr_cfg = serde_json::json!({
        "bos_token": "<s>", "eos_token": "</s>", "add_bos_token": false,
        "chat_template": "{% for m in messages %}{% if m['role'] == 'user' %}User: {{ m['content'] }}\n{% else %}Assistant: {{ m['content'] }}\n{% endif %}{% endfor %}{% if add_generation_prompt %}Assistant: {% endif %}"
    });
    let space_hdr_tok = Tokenizer::from_json_text(
        Path::new("space-hdr.json"),
        &phi_json.to_string(),
        Some(&space_hdr_cfg.to_string()),
    )
    .unwrap();
    let space_conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: " yo".into(),
        },
    ]);
    let (mut st, mut sm) = (Vec::new(), Vec::new());
    append_chat_row(
        &space_hdr_tok,
        &space_conv,
        ChatLoss::Response,
        &mut st,
        &mut sm,
    )
    .unwrap();
    let space_sup: Vec<u32> = st
        .iter()
        .zip(&sm)
        .filter_map(|(&id, &m)| (m == 1).then_some(id))
        .collect();
    assert_eq!(
        space_hdr_tok.decode(&space_sup).unwrap(),
        " yo\n",
        "header trailing space must stay unsupervised while reply leading space is supervised"
    );

    // 3. BPE cross-border merge: `\n\n` at reply_start is supervised; non-whitespace merge returns Err.
    let mut bpe_json = byte_level_tokenizer_json();
    bpe_json["pre_tokenizer"]["use_regex"] = serde_json::json!(false);
    let vocab = bpe_json["model"]["vocab"].as_object_mut().unwrap();
    vocab.insert("ĊĊ".into(), 259u64.into()); // "\n\n"
    vocab.insert(":y".into(), 260u64.into());
    bpe_json["model"]["merges"] = serde_json::json!(["Ċ Ċ", ": y"]);
    let nl_cfg = serde_json::json!({
        "bos_token": "<s>",
        "eos_token": "</s>",
        "add_bos_token": false,
        "chat_template": "{% for m in messages %}{{ m['role'] }}\n{{ m['content'] }}</s>\n{% endfor %}{% if add_generation_prompt %}assistant\n{% endif %}"
    });
    let bpe_tok = Tokenizer::from_json_text(
        Path::new("bpe-nl.json"),
        &bpe_json.to_string(),
        Some(&nl_cfg.to_string()),
    )
    .unwrap();
    let nl_conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "\nyo".into(),
        },
    ]);
    let (mut bt, mut bm) = (Vec::new(), Vec::new());
    append_chat_row(&bpe_tok, &nl_conv, ChatLoss::Response, &mut bt, &mut bm).unwrap();
    assert!(
        bt.iter().zip(&bm).any(|(&id, &m)| id == 259 && m == 1),
        "whitespace BPE merge \\n\\n at reply_start must be supervised, never dropped"
    );

    let non_ws_cfg = serde_json::json!({
        "bos_token": "<s>",
        "eos_token": "</s>",
        "add_bos_token": false,
        "chat_template": "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}</s>\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
    });
    let non_ws_tok = Tokenizer::from_json_text(
        Path::new("bpe-nonws.json"),
        &bpe_json.to_string(),
        Some(&non_ws_cfg.to_string()),
    )
    .unwrap();
    let non_ws_conv = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "yo".into(),
        },
    ]);
    let (mut nt, mut nm) = (Vec::new(), Vec::new());
    assert!(
        append_chat_row(
            &non_ws_tok,
            &non_ws_conv,
            ChatLoss::Response,
            &mut nt,
            &mut nm
        )
        .is_err(),
        "non-whitespace BPE merge across reply_start must return Err"
    );

    // 4. SFT JSONL row with extra `messages` key beside `prompt` + `response` still loads cleanly.
    let tmp = std::env::temp_dir().join(format!(
        "ferrotensor-chat-jsonl-extra-{}.jsonl",
        std::process::id()
    ));
    std::fs::write(
        &tmp,
        "{\"prompt\":\"hi\",\"response\":\"yo\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n",
    )
    .unwrap();
    let ds = TextDataset::from_jsonl_sft(&tmp, &tok_macro, true, 128).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(ds.len(), 1);
}

#[test]
fn all_28_published_templates_train_and_mask_cleanly() {
    #[derive(Deserialize)]
    struct PublishedTemplate {
        name: String,
        bos_token: Option<String>,
        eos_token: Option<String>,
        add_bos_token: Option<bool>,
        chat_template: String,
    }

    let raw = include_str!("../../ferrotensor-loader/tests/data/published_templates.jsonl");
    let entries: Vec<PublishedTemplate> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("parse published template entry"))
        .collect();
    assert_eq!(entries.len(), 28, "expected all 28 published templates");

    let known_specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|eom_id|>",
        "<|eot|>",
        "<|eom|>",
        "<|startoftext|>",
        "<|user|>",
        "<|assistant|>",
        "<|system|>",
        "<|end|>",
        "<|im_sep|>",
        "<|return|>",
        "<|start|>",
        "<|message|>",
        "<|channel|>",
        "<|constrain|>",
        "<|call|>",
        "<start_of_turn>",
        "<end_of_turn>",
        "<bos>",
        "<eos>",
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
        "[INST]",
        "[/INST]",
        "[BOS]",
        "[EOS]",
        "]~!b[",
        "[e~[",
        "<|end_of_role|>",
        "<|start_of_role|>",
        "[gMASK]",
        "<sop>",
        "<|observation|>",
    ];

    for entry in &entries {
        let mut tok_json = byte_level_tokenizer_json();
        let vocab = tok_json["model"]["vocab"].as_object_mut().unwrap();
        let mut added = Vec::new();
        let mut next_id = 259u64;
        let mut add_tok = |sp: &str| {
            if sp.is_empty()
                || added
                    .iter()
                    .any(|a: &serde_json::Value| a["content"].as_str() == Some(sp))
            {
                return;
            }
            let id = if let Some(existing) = vocab.get(sp) {
                existing.as_u64().unwrap()
            } else {
                let id = next_id;
                next_id += 1;
                vocab.insert(sp.to_string(), id.into());
                id
            };
            added.push(serde_json::json!({
                "id": id, "content": sp, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }));
        };
        if let Some(b) = &entry.bos_token {
            add_tok(b);
        }
        if let Some(e) = &entry.eos_token {
            add_tok(e);
        }
        for sp in known_specials {
            if entry.chat_template.contains(sp) {
                add_tok(sp);
            }
        }
        tok_json["added_tokens"] = serde_json::Value::Array(added);
        let cfg = serde_json::json!({
            "bos_token": entry.bos_token,
            "eos_token": entry.eos_token,
            "add_bos_token": entry.add_bos_token,
            "chat_template": entry.chat_template,
        });
        let tok = Tokenizer::from_json_text(
            Path::new(&format!("{}.json", entry.name)),
            &tok_json.to_string(),
            Some(&cfg.to_string()),
        )
        .unwrap_or_else(|e| panic!("{}: tokenizer load failed: {e}", entry.name));

        let (pp, pr) = render_sft_row(&tok, "hi", "yo", None)
            .unwrap_or_else(|e| panic!("{}: plain SFT failed: {e}", entry.name));
        let (sp, sr) = render_sft_row(&tok, "hi", "yo", Some("Be brief."))
            .unwrap_or_else(|e| panic!("{}: system SFT failed: {e}", entry.name));
        let (tp, tr) = render_sft_row(&tok, "2+2?", "<think>\n2+2=4\n</think>\n\n4", None)
            .unwrap_or_else(|e| panic!("{}: reasoning SFT failed: {e}", entry.name));
        assert!(
            build_preference_pair(&tok, "hi", "yo", "no", Some("Be brief."), true, 1024)
                .unwrap_or_else(|e| panic!("{}: DPO failed: {e}", entry.name))
                .is_some()
        );
        let conv = ChatRow::Conversation(vec![
            ChatMessage {
                role: ChatRole::User,
                content: "hi".into(),
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "yo".into(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: "next".into(),
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "ok".into(),
            },
        ]);
        let (mut ct, mut cm) = (Vec::new(), Vec::new());
        append_chat_row(&tok, &conv, ChatLoss::Response, &mut ct, &mut cm)
            .unwrap_or_else(|e| panic!("{}: conversation failed: {e}", entry.name));

        assert!(tok.decode(&pp).unwrap().contains("hi"), "{}", entry.name);
        assert!(tok.decode(&pr).unwrap().contains("yo"), "{}", entry.name);
        assert!(!tok.decode(&pr).unwrap().contains("hi"), "{}", entry.name);
        assert!(
            tok.decode(&sp).unwrap().contains("Be brief."),
            "{}",
            entry.name
        );
        assert!(tok.decode(&sr).unwrap().contains("yo"), "{}", entry.name);
        assert!(tok.decode(&tr).unwrap().contains('4'), "{}", entry.name);
        assert!(!tok.decode(&tr).unwrap().contains("2+2?"), "{}", entry.name);
        assert!(!tp.is_empty(), "{}", entry.name);
        let sup: Vec<u32> = ct
            .iter()
            .zip(&cm)
            .filter_map(|(&id, &m)| (m == 1).then_some(id))
            .collect();
        let sup_txt = tok.decode(&sup).unwrap();
        assert!(
            sup_txt.contains("yo") && sup_txt.contains("ok"),
            "{}: {sup_txt:?}",
            entry.name
        );
        assert!(
            !sup_txt.contains("hi") && !sup_txt.contains("next"),
            "{}: {sup_txt:?}",
            entry.name
        );

        // Template-specific boundary invariants:
        if entry.name == "MiniMaxAI_MiniMax-M2" {
            let eos_id = tok.encode_continuation("[e~[").unwrap()[0];
            assert_eq!(
                pr.last(),
                Some(&eos_id),
                "MiniMax-M2 must strip trailing \\n after literal [e~["
            );
            assert_eq!(
                sup.last(),
                Some(&eos_id),
                "MiniMax-M2 conversation must not supervise trailing \\n after [e~["
            );
        }
        if entry.name == "muse" {
            let eot_id = tok.encode_continuation("<|eot|>").unwrap()[0];
            let chat_p = tok.encode_chat(None, "hi").unwrap();
            assert_eq!(
                pp, chat_p,
                "muse SFT prompt must match chat (including <|start|>assistant header)"
            );
            assert_eq!(
                pr.last(),
                Some(&eot_id),
                "muse must end on <|eot|> without appending a spurious <|end_of_text|>"
            );
            assert_eq!(
                sup.iter().filter(|&&id| id == eot_id).count(),
                2,
                "muse conversation must supervise <|eot|> on both turns"
            );
        }
        if entry.name == "Qwen_Qwen3.5-0.8B" {
            let think_id = tok.encode_continuation("<think>").unwrap()[0];
            let full = [tp, tr].concat();
            assert_eq!(
                full.iter().filter(|&&id| id == think_id).count(),
                1,
                "Qwen3.5-0.8B reasoning SFT must emit exactly ONE <think> block"
            );
        }
    }
}

#[test]
fn shipped_template_slug_stop_markers_chatml_bos_and_literal_conversations() {
    let bytes = |s: &str| -> Vec<u32> {
        s.bytes()
            .map(|b| u32::from(b) + BYTE_LEVEL_FIRST_BYTE_ID)
            .collect()
    };

    // 1. Stop marker recognition across all closing markers (including `<|eot|>` and literal EOS).
    for marker in [
        "<|EOT|>",
        "<|eot|>",
        "<|end_of_turn|>",
        "<|end_of_text|>",
        "<｜end▁of▁sentence｜>",
        "<|end|>",
        "<end_of_turn>",
    ] {
        let tok = make_tokenizer_with_template(
            &format!("{{% for m in messages %}}{{{{ m['content'] }}}}{marker}{{% endfor %}}"),
            &[marker],
        );
        assert!(
            tok.released_chat_stop_tokens().contains(&259),
            "released_chat_stop_tokens must include {marker}"
        );
    }

    // 2. ChatML with BOS post-processor exports `{{ bos_token }}` and matches single-BOS decode.
    let mut bos_json = with_chatml_tokens(byte_level_tokenizer_json()).unwrap();
    bos_json["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": 1, "content": "<s>", "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }));
    bos_json["post_processor"] = serde_json::json!({
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}
    });
    let bos_tok =
        Tokenizer::from_json_text(Path::new("bos-chatml.json"), &bos_json.to_string(), None)
            .unwrap();
    assert_eq!(bos_tok.prepended_bos_token(), Some((1, "<s>")));
    assert_eq!(bos_tok.training_chat_template_slug(), "chatml");
    assert_eq!(
        ChatTemplate::ChatMl.jinja_with_bos(false),
        ChatTemplate::ChatMl.jinja()
    );
    let trained = bos_tok
        .encode_templated(
            ChatTemplate::ChatMl,
            &ChatTemplate::ChatMl.format_conversation(None, &["Hi"]),
        )
        .unwrap();
    let rendered = ferrotensor_loader::chat_template::ChatTemplate::parse(
        ChatTemplate::ChatMl.jinja_with_bos(true),
    )
    .unwrap()
    .with_tokens(vec![(
        "bos_token".to_string(),
        ferrotensor_loader::chat_template::Value::str("<s>"),
    )])
    .render(
        ferrotensor_loader::chat_template::Value::list(vec![
            ferrotensor_loader::chat_template::Value::dict([
                (
                    "role",
                    ferrotensor_loader::chat_template::Value::str("user"),
                ),
                (
                    "content",
                    ferrotensor_loader::chat_template::Value::str("Hi"),
                ),
            ]),
        ]),
        None,
        Vec::new(),
    )
    .unwrap();
    assert_eq!(bos_tok.encode_continuation(&rendered).unwrap(), trained);
    assert_eq!(bos_tok.encode_released_prompt(&rendered).unwrap(), trained);

    // 3. Literal token expectations for default-system ChatML, Phi-3, and DeepSeek-Coder conversations.
    let chatml_json = with_chatml_tokens(byte_level_tokenizer_json()).unwrap();
    let smol_cfg = serde_json::json!({
        "bos_token": "<s>",
        "eos_token": "<|im_end|>",
        "chat_template": "{% if messages[0]['role'] != 'system' %}<|im_start|>system\nDefault.<|im_end|>\n{% endif %}{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    });
    let smol = Tokenizer::from_json_text(
        Path::new("smol.json"),
        &chatml_json.to_string(),
        Some(&smol_cfg.to_string()),
    )
    .unwrap();
    let row = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "u".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "a".into(),
        },
    ]);
    let (mut tokens, mut mask) = (Vec::new(), Vec::new());
    append_chat_row(&smol, &row, ChatLoss::Response, &mut tokens, &mut mask).unwrap();
    let expected_prompt = [
        vec![259],
        bytes("system\nDefault."),
        vec![260],
        bytes("\n"),
        vec![259],
        bytes("user\nu"),
        vec![260],
        bytes("\n"),
        vec![259],
        bytes("assistant\n"),
    ]
    .concat();
    let expected_reply = [bytes("a"), vec![260]].concat();
    assert_eq!(
        tokens,
        [expected_prompt.clone(), expected_reply.clone()].concat()
    );
    assert_eq!(
        mask,
        [
            vec![0; expected_prompt.len()],
            vec![1; expected_reply.len()]
        ]
        .concat()
    );

    let phi = make_tokenizer_with_template(
        "{% for m in messages %}{% if m['role'] == 'user' %}<|user|>\n{{ m['content'] }}<|end|>\n{% elif m['role'] == 'assistant' %}<|assistant|>\n{{ m['content'] }}<|end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% else %}{{ eos_token }}{% endif %}",
        &["<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>"],
    );
    assert_eq!(phi.chat_template(), None);
    assert_eq!(phi.training_chat_template_slug(), "model");
    assert_eq!(phi.encode_reply("yo").unwrap().last(), Some(&261));
    let multi = ChatRow::Conversation(vec![
        ChatMessage {
            role: ChatRole::User,
            content: "hi".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "yo".into(),
        },
        ChatMessage {
            role: ChatRole::User,
            content: "a".into(),
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: "b".into(),
        },
    ]);
    let (mut phi_tokens, mut phi_mask) = (Vec::new(), Vec::new());
    append_chat_row(
        &phi,
        &multi,
        ChatLoss::Response,
        &mut phi_tokens,
        &mut phi_mask,
    )
    .unwrap();
    let phi_sup: Vec<u32> = phi_tokens
        .iter()
        .zip(&phi_mask)
        .filter_map(|(&id, &m)| (m == 1).then_some(id))
        .collect();
    assert_eq!(
        phi_sup,
        [bytes("yo"), vec![261], bytes("b"), vec![261]].concat()
    );
    assert!(!phi_tokens.contains(&262));

    let ds = make_tokenizer_with_template(
        "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}### Instruction:\n{{ m['content'] }}\n{% else %}### Response:\n{{ m['content'] }}\n<|EOT|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}### Response:{% endif %}",
        &["<|EOT|>"],
    );
    assert_eq!(ds.encode_reply("yo").unwrap().last(), Some(&259));
    let (mut ds_tokens, mut ds_mask) = (Vec::new(), Vec::new());
    append_chat_row(
        &ds,
        &multi,
        ChatLoss::Response,
        &mut ds_tokens,
        &mut ds_mask,
    )
    .unwrap();
    let ds_sup: Vec<u32> = ds_tokens
        .iter()
        .zip(&ds_mask)
        .filter_map(|(&id, &m)| (m == 1).then_some(id))
        .collect();
    assert_eq!(
        ds_sup,
        [bytes("\nyo\n"), vec![259], bytes("\nb\n"), vec![259]].concat()
    );
}
