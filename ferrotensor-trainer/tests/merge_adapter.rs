//! `merge_adapter` on the tiny Llama-style model: what is copied, what is
//! changed and by how much, what is refused, and (with a GPU) that the
//! merged model computes the logits of base plus adapter.
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test merge_adapter
//! cargo test -p ferrotensor-trainer --test merge_adapter -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

use common::*;
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::checkpoint::{LoraCheckpoint, LoraMetadata};
use ferrotensor_trainer::merge::{merge_adapter, MERGED_WEIGHTS_FILE};
use ferrotensor_trainer::peft::PEFT_TARGET_MODULES;
use std::collections::HashMap;
use std::path::Path;

const RANK: usize = 2;
const ALPHA: f32 = 6.0;
const SCALE: f32 = ALPHA / RANK as f32;

fn metadata() -> LoraMetadata {
    LoraMetadata {
        rank: RANK,
        alpha: ALPHA,
        target_modules: Vec::new(),
        trained_modules: None,
        pissa_base: None,
        chat_template: None,
    }
}

/// An adapter with random A and B on `(module, out, in)`.
fn adapter(modules: &[(String, usize, usize)]) -> LoraCheckpoint {
    let mut tensors = HashMap::new();
    for (seed, (module, out, inp)) in modules.iter().enumerate() {
        let seed = 100 + 2 * seed as u64;
        tensors.insert(
            format!("{module}.lora_A.weight"),
            (vec![*inp, RANK], pseudo_random(inp * RANK, seed, 0.5)),
        );
        tensors.insert(
            format!("{module}.lora_B.weight"),
            (vec![RANK, *out], pseudo_random(RANK * out, seed + 1, 0.5)),
        );
    }
    LoraCheckpoint {
        tensors,
        metadata: Some(metadata()),
    }
}

/// `SCALE * (A B)^T` as `[out, in]`, summed in the order of the formula.
fn expected_delta(ckpt: &LoraCheckpoint, module: &str) -> Vec<f32> {
    let (a_shape, a) = &ckpt.tensors[&format!("{module}.lora_A.weight")];
    let (b_shape, b) = &ckpt.tensors[&format!("{module}.lora_B.weight")];
    let (inp, out) = (a_shape[0], b_shape[1]);
    let mut delta = vec![0.0; out * inp];
    for o in 0..out {
        for i in 0..inp {
            let dot: f32 = (0..RANK).map(|r| a[i * RANK + r] * b[r * out + o]).sum();
            delta[o * inp + i] = SCALE * dot;
        }
    }
    delta
}

fn weights(dir: &Path) -> WeightsContext {
    let mut w = WeightsContext::new();
    w.load_model_dir(dir).expect("load weights");
    w
}

fn raw(w: &WeightsContext, name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    w.read_bytes(name, |bytes, _| out = bytes.to_vec())
        .expect("read tensor");
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn merge_changes_adapted_weights_by_the_delta_and_copies_the_rest() {
    let base_dir = TempDir::new("merge-base");
    write_tiny_llama(base_dir.path());
    let out = TempDir::new("merge-out");
    let kv = HIDDEN / HEADS * KV_HEADS;
    let mut modules = Vec::new();
    for l in 0..LAYERS {
        modules.push((format!("model.layers.{l}.self_attn.q_proj"), HIDDEN, HIDDEN));
        modules.push((format!("model.layers.{l}.self_attn.v_proj"), kv, HIDDEN));
        // The name adapters had before Llama blocks used Hugging Face names.
        modules.push((
            format!("model.layers.{l}.feed_forward.down_proj"),
            HIDDEN,
            FFN,
        ));
    }
    // tie_word_embeddings is true in the tiny model.
    modules.push(("lm_head".to_string(), VOCAB, HIDDEN));
    let ckpt = adapter(&modules);

    let report = merge_adapter(base_dir.path(), &ckpt, out.path()).expect("merge");
    let base = weights(base_dir.path());
    let merged = weights(out.path());
    let base_count = base.tensor_names().count();
    assert_eq!(report.weights, out.path().join(MERGED_WEIGHTS_FILE));
    assert_eq!(report.merged, 3 * LAYERS + 1);
    assert_eq!(report.copied, base_count - 3 * LAYERS);
    assert_eq!(merged.tensor_names().count(), base_count + 1);

    let adapted: HashMap<String, String> = modules
        .iter()
        .map(|(m, _, _)| {
            let target = m.replace(".feed_forward.", ".mlp.");
            let source = if m == "lm_head" {
                "model.embed_tokens.weight".to_string()
            } else {
                format!("{target}.weight")
            };
            (format!("{target}.weight"), source)
        })
        .collect();
    for name in base.tensor_names() {
        if !adapted.contains_key(name) {
            assert_eq!(raw(&merged, name), raw(&base, name), "{name} is not copied");
        }
    }
    for (module, _, _) in &modules {
        let target = format!("{}.weight", module.replace(".feed_forward.", ".mlp."));
        let (before, shape) = base.read_f32_tensor(&adapted[&target]).unwrap();
        let (after, merged_shape) = merged.read_f32_tensor(&target).unwrap();
        assert_eq!(merged_shape, shape, "{target}");
        let diff: Vec<f32> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
        // f32 sums of two products of values below 1, added to weights
        // below 1: rounding stays far below 1e-5.
        let err = max_abs_diff(&diff, &expected_delta(&ckpt, module));
        assert!(err < 1e-5, "{target}: off by {err}");
    }

    let config = |dir: &Path| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
    };
    let mut expected_config = config(base_dir.path());
    expected_config["tie_word_embeddings"] = serde_json::Value::Bool(false);
    assert_eq!(config(out.path()), expected_config);
    ModelLoader::load_config(out.path().join("config.json")).expect("the config loads");
}

#[test]
fn f16_weights_stay_f16() {
    let base_dir = TempDir::new("merge-f16");
    std::fs::write(base_dir.path().join("config.json"), "{}").unwrap();
    let f16_bytes = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect()
    };
    let w = f16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let norm = f16_bytes(&[0.5, 0.25]);
    let views = HashMap::from([
        (
            "w.weight".to_string(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::F16, vec![2, 3], &w).unwrap(),
        ),
        (
            "norm.weight".to_string(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::F16, vec![2], &norm).unwrap(),
        ),
    ]);
    std::fs::write(
        base_dir.path().join("model.safetensors"),
        safetensors::tensor::serialize(views, &None).unwrap(),
    )
    .unwrap();
    // A B = [[1, 2], [3, 4], [4, 6]] and scale 0.5, so by hand
    // W' = W + 0.5 * (A B)^T = [[1.5, 3.5, 5], [5, 7, 9]], exact in f16.
    let ckpt = LoraCheckpoint {
        tensors: HashMap::from([
            (
                "w.lora_A.weight".to_string(),
                (vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            ),
            (
                "w.lora_B.weight".to_string(),
                (vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
            ),
        ]),
        metadata: Some(LoraMetadata {
            rank: 2,
            alpha: 1.0,
            ..metadata()
        }),
    };
    let out = TempDir::new("merge-f16-out");
    let report = merge_adapter(base_dir.path(), &ckpt, out.path()).expect("merge");
    assert_eq!((report.merged, report.copied), (1, 1));

    let merged = weights(out.path());
    let meta = merged.get_tensor_metadata("w.weight").unwrap();
    assert_eq!(meta.dtype, safetensors::Dtype::F16);
    assert_eq!(
        raw(&merged, "w.weight"),
        f16_bytes(&[1.5, 3.5, 5.0, 5.0, 7.0, 9.0])
    );
    assert_eq!(raw(&merged, "norm.weight"), norm);
}

#[test]
fn mismatches_and_quantized_bases_are_refused_before_writing() {
    let base_dir = TempDir::new("merge-refuse");
    write_tiny_llama(base_dir.path());
    let tmp = TempDir::new("merge-refuse-out");
    let out = tmp.path().join("merged");
    let err = |ckpt: &LoraCheckpoint, model: &Path, out: &Path| {
        merge_adapter(model, ckpt, out).unwrap_err().to_string()
    };
    let q = |out: usize, inp: usize| {
        adapter(&[("model.layers.0.self_attn.q_proj".to_string(), out, inp)])
    };

    let e = err(&q(HIDDEN, HIDDEN), base_dir.path(), base_dir.path());
    assert!(e.contains("is not empty"), "{e}");

    let e = err(&q(HIDDEN, FFN), base_dir.path(), &out);
    assert!(
        e.contains("model.layers.0.self_attn.q_proj.lora_A.weight"),
        "{e}"
    );
    assert!(e.contains(&format!("[{HIDDEN}, {HIDDEN}]")), "{e}");

    let missing = adapter(&[(
        "model.layers.0.self_attn.x_proj".to_string(),
        HIDDEN,
        HIDDEN,
    )]);
    let e = err(&missing, base_dir.path(), &out);
    assert!(
        e.contains("no tensor model.layers.0.self_attn.x_proj.weight"),
        "{e}"
    );

    let mut wrong_rank = q(HIDDEN, HIDDEN);
    wrong_rank.metadata = Some(LoraMetadata {
        rank: 4,
        ..metadata()
    });
    let e = err(&wrong_rank, base_dir.path(), &out);
    assert!(e.contains("metadata says 4"), "{e}");

    let mut trained = q(HIDDEN, HIDDEN);
    trained.metadata = Some(LoraMetadata::trained_weights("attn"));
    let e = err(&trained, base_dir.path(), &out);
    assert!(e.contains("not a LoRA adapter"), "{e}");

    let config_path = base_dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    config["quantization_config"] = serde_json::json!({ "load_in_4bit": true });
    std::fs::write(&config_path, config.to_string()).unwrap();
    let e = err(&q(HIDDEN, HIDDEN), base_dir.path(), &out);
    assert!(e.contains("quantized"), "{e}");

    let non_string_dir = TempDir::new("merge-refuse-non-string");
    std::fs::write(
        non_string_dir.path().join("config.json"),
        r#"{"model_type": 123}"#,
    )
    .unwrap();
    let e = err(&q(HIDDEN, HIDDEN), non_string_dir.path(), &out);
    assert!(e.contains("model_type must be a string"), "{e}");
    assert!(e.contains("123"), "{e}");

    let unlisted_dir = TempDir::new("merge-refuse-unlisted");
    std::fs::write(
        unlisted_dir.path().join("config.json"),
        r#"{"model_type": "made_up_type"}"#,
    )
    .unwrap();
    let e = err(&q(HIDDEN, HIDDEN), unlisted_dir.path(), &out);
    assert!(e.contains("unsupported model_type"), "{e}");
    assert!(e.contains("made_up_type"), "{e}");

    assert!(!out.exists(), "nothing is written on error");
}

fn build(gpu: &Gpu, dir: &Path, lora: Option<LoRaConfig>) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let w = weights(dir);
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &w, config);
    match lora {
        Some(lora) => builder.with_lora(lora),
        None => builder,
    }
    .build()
    .expect("build")
}

#[test]
fn merge_writes_training_chat_template_only_when_missing_and_preserves_existing_byte_for_byte() {
    let base_dir = TempDir::new("merge-chat-tpl-base");
    write_tiny_llama(base_dir.path());
    // 1. Base without any chat_template receives the adapter's training template.
    std::fs::write(
        base_dir.path().join("tokenizer_config.json"),
        r#"{"bos_token": "<s>"}"#,
    )
    .unwrap();
    let mut ckpt = adapter(&[("model.layers.0.self_attn.q_proj".into(), HIDDEN, HIDDEN)]);
    ckpt.metadata.as_mut().unwrap().chat_template = Some("chatml".to_string());

    let out_bare = TempDir::new("merge-chat-tpl-bare-out");
    merge_adapter(base_dir.path(), &ckpt, out_bare.path()).expect("merge bare");
    let cfg_bare: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_bare.path().join("tokenizer_config.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(cfg_bare["bos_token"], "<s>");
    assert_eq!(
        cfg_bare["chat_template"],
        ferrotensor_loader::ChatTemplate::ChatMl.jinja()
    );

    let mut llama3_ckpt = adapter(&[("model.layers.0.self_attn.q_proj".into(), HIDDEN, HIDDEN)]);
    llama3_ckpt.metadata.as_mut().unwrap().chat_template = Some("llama3".to_string());
    let out_bare_llama3 = TempDir::new("merge-chat-tpl-bare-llama3-out");
    merge_adapter(base_dir.path(), &llama3_ckpt, out_bare_llama3.path()).expect("merge llama3");
    let cfg_llama3: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_bare_llama3.path().join("tokenizer_config.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cfg_llama3["chat_template"],
        ferrotensor_loader::ChatTemplate::Llama3.jinja()
    );
    assert!(cfg_llama3["chat_template"]
        .as_str()
        .unwrap()
        .starts_with("{{ bos_token }}"));

    // 2. Base with a string chat_template of another kind and chat_template.jinja keeps both byte for byte.
    let string_cfg_bytes =
        b"{\n  \"bos_token\":  \"<s>\",\n  \"chat_template\": \"{% for m in messages %}<|user|>{{ m['content'] }}{% endfor %}\"\n}\n";
    let jinja_bytes = b"{% for m in messages %}<|user|>{{ m['content'] }}{% endfor %}\n";
    std::fs::write(
        base_dir.path().join("tokenizer_config.json"),
        string_cfg_bytes,
    )
    .unwrap();
    std::fs::write(base_dir.path().join("chat_template.jinja"), jinja_bytes).unwrap();
    let out_string = TempDir::new("merge-chat-tpl-string-out");
    merge_adapter(base_dir.path(), &ckpt, out_string.path()).expect("merge string");
    assert_eq!(
        std::fs::read(out_string.path().join("tokenizer_config.json")).unwrap(),
        string_cfg_bytes
    );
    assert_eq!(
        std::fs::read(out_string.path().join("chat_template.jinja")).unwrap(),
        jinja_bytes
    );
    std::fs::remove_file(base_dir.path().join("chat_template.jinja")).unwrap();

    // 3. Base whose tokenizer_config.json carries a list chat_template keeps it byte for byte.
    let list_cfg_bytes = br#"{
  "bos_token": "<s>",
  "chat_template": [
    {"name": "default", "template": "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"},
    {"name": "tool_use", "template": "{{ tools }}"}
  ]
}
"#;
    std::fs::write(
        base_dir.path().join("tokenizer_config.json"),
        list_cfg_bytes,
    )
    .unwrap();
    let out_list = TempDir::new("merge-chat-tpl-list-out");
    merge_adapter(base_dir.path(), &ckpt, out_list.path()).expect("merge list");
    assert_eq!(
        std::fs::read(out_list.path().join("tokenizer_config.json")).unwrap(),
        list_cfg_bytes
    );

    // 4. Base that ships only chat_template.json keeps both tokenizer_config.json and chat_template.json byte for byte.
    let no_key_cfg_bytes = b"{  \"bos_token\": \"<s>\"  }\n";
    let tpl_json_bytes =
        b"{\n  \"chat_template\": \"{{ bos_token }}{{ messages[0]['content'] }}\"\n}\n";
    std::fs::write(
        base_dir.path().join("tokenizer_config.json"),
        no_key_cfg_bytes,
    )
    .unwrap();
    std::fs::write(base_dir.path().join("chat_template.json"), tpl_json_bytes).unwrap();
    let out_json = TempDir::new("merge-chat-tpl-json-out");
    merge_adapter(base_dir.path(), &ckpt, out_json.path()).expect("merge json");
    assert_eq!(
        std::fs::read(out_json.path().join("tokenizer_config.json")).unwrap(),
        no_key_cfg_bytes
    );
    assert_eq!(
        std::fs::read(out_json.path().join("chat_template.json")).unwrap(),
        tpl_json_bytes
    );

    // 5. Empty chat_template.json still falls through to detect a template in tokenizer_config.json.
    let empty_tpl_json = b"{}\n";
    std::fs::write(
        base_dir.path().join("tokenizer_config.json"),
        string_cfg_bytes,
    )
    .unwrap();
    std::fs::write(base_dir.path().join("chat_template.json"), empty_tpl_json).unwrap();
    let out_fallthrough = TempDir::new("merge-chat-tpl-fallthrough-out");
    merge_adapter(base_dir.path(), &ckpt, out_fallthrough.path()).expect("merge fallthrough");
    assert_eq!(
        std::fs::read(out_fallthrough.path().join("tokenizer_config.json")).unwrap(),
        string_cfg_bytes
    );
    assert_eq!(
        std::fs::read(out_fallthrough.path().join("chat_template.json")).unwrap(),
        empty_tpl_json
    );
}

#[test]
#[ignore = "needs a GPU"]
fn merged_model_gives_the_logits_of_base_plus_adapter() {
    let base_dir = TempDir::new("merge-gpu");
    write_tiny_llama(base_dir.path());
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: RANK,
        alpha: ALPHA,
        target_modules: PEFT_TARGET_MODULES.iter().map(|t| t.to_string()).collect(),
    };
    let model = build(&gpu, base_dir.path(), Some(lora));
    let (_, params) = sorted_lora_params(&model);
    let mut t = trainer(&gpu, model, 1e-2);
    let seq = pattern_sequence();
    for _ in 0..5 {
        t.train_step(&seq[..seq.len() - 1], &seq[1..], &params)
            .expect("step");
    }
    let mut tensors = HashMap::new();
    for (name, tensor) in t.model.named_lora_params() {
        let values = host(&gpu, &tensor);
        if name.contains("lora_B") {
            assert!(values.iter().any(|v| *v != 0.0), "{name} is still zero");
        }
        tensors.insert(name, (tensor.data.shape.clone(), values));
    }
    let ckpt = LoraCheckpoint {
        tensors,
        metadata: Some(metadata()),
    };

    let ids: Vec<u32> = (0..12).map(|i| ((i * 5 + 2) % VOCAB) as u32).collect();
    let logits = |model: &Lfm2Model| host(&gpu, &model.forward(&gpu.engine, &ids, 0, None, None));
    let with_adapter = logits(&t.model);
    let base = logits(&build(&gpu, base_dir.path(), None));

    let out = TempDir::new("merge-gpu-out");
    merge_adapter(base_dir.path(), &ckpt, out.path()).expect("merge");
    let merged = logits(&build(&gpu, out.path(), None));

    // Everything is f32: x (W + s A B) and x W + s (x A) B differ only in
    // the order of f32 operations, about 1e-7 relative per op over a few
    // hundred terms on logits of order 1.
    let err = max_abs_diff(&merged, &with_adapter);
    let effect = max_abs_diff(&base, &with_adapter);
    assert!(err < 1e-4, "merged vs base + adapter: {err}");
    assert!(
        effect > 1e-2,
        "the adapter changes the logits by only {effect}"
    );
}

#[test]
fn merge_writes_chatml_with_bos_for_bos_postprocessor_and_preserves_all_base_templates() {
    let base_dir = TempDir::new("merge-chat-tpl-bos-base");
    write_tiny_llama(base_dir.path());
    let mut ckpt = adapter(&[(
        "model.layers.0.self_attn.q_proj".to_string(),
        HIDDEN,
        HIDDEN,
    )]);
    ckpt.metadata.as_mut().unwrap().chat_template = Some("chatml".to_string());

    // 1. Bare ChatML tokenizer with a BOS post-processor writes `{{ bos_token }}` ChatML + `bos_token`.
    let mut tok_json = ferrotensor_loader::tokenizer::with_chatml_tokens(
        ferrotensor_loader::tokenizer::byte_level_tokenizer_json(),
    )
    .expect("chatml tok");
    tok_json["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": 1, "content": "<s>", "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }));
    tok_json["post_processor"] = serde_json::json!({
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
    std::fs::write(base_dir.path().join("tokenizer.json"), tok_json.to_string()).unwrap();

    let out_bos = TempDir::new("merge-chat-tpl-bos-out");
    merge_adapter(base_dir.path(), &ckpt, out_bos.path()).expect("merge bos");
    let merged_cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_bos.path().join("tokenizer_config.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        merged_cfg["chat_template"],
        ferrotensor_loader::ChatTemplate::ChatMl.jinja_with_bos(true)
    );
    assert_eq!(merged_cfg["bos_token"], "<s>");
    let reloaded = ferrotensor_loader::Tokenizer::from_file(out_bos.path().join("tokenizer.json"))
        .expect("reload merged tokenizer");
    let rendered = reloaded
        .render_released_messages(&[("user", "Hi")])
        .expect("render")
        .expect("released");
    assert!(rendered.starts_with("<s><|im_start|>"));
    // External reader (no special tokens added) matches training tokens.
    let trained = ferrotensor_loader::Tokenizer::from_file(base_dir.path().join("tokenizer.json"))
        .unwrap()
        .encode_chat(None, "Hi")
        .unwrap();
    assert_eq!(reloaded.encode_continuation(&rendered).unwrap(), trained);
    assert_eq!(reloaded.encode_chat(None, "Hi").unwrap(), trained);

    // 2. List chat_template without `default` entry (e.g. `tool_use` only) is preserved byte-for-byte.
    let tool_only_cfg = r#"{"chat_template": [{"name": "tool_use", "template": "{{ tools }}"}]}"#;
    std::fs::write(base_dir.path().join("tokenizer_config.json"), tool_only_cfg).unwrap();
    let out_nodef = TempDir::new("merge-chat-tpl-nodef-out");
    merge_adapter(base_dir.path(), &ckpt, out_nodef.path()).expect("merge no-default list");
    let merged_raw = std::fs::read(out_nodef.path().join("tokenizer_config.json")).unwrap();
    assert_eq!(
        merged_raw,
        tool_only_cfg.as_bytes(),
        "tool_use-only chat_template list must be preserved byte-for-byte"
    );

    // 3. Non-UTF-8 chat_template.jinja is preserved byte-for-byte without overwriting tokenizer_config.json.
    let base_raw_cfg = r#"{"bos_token": "<s>"}"#;
    std::fs::write(base_dir.path().join("tokenizer_config.json"), base_raw_cfg).unwrap();
    let non_utf8_bytes: &[u8] = &[0xFF, 0xFE, 0x80, b'x', b'\n'];
    std::fs::write(base_dir.path().join("chat_template.jinja"), non_utf8_bytes).unwrap();
    let out_non_utf8 = TempDir::new("merge-chat-tpl-non-utf8-out");
    merge_adapter(base_dir.path(), &ckpt, out_non_utf8.path()).expect("merge non-utf8 jinja");
    assert_eq!(
        std::fs::read(out_non_utf8.path().join("chat_template.jinja")).unwrap(),
        non_utf8_bytes,
        "non-UTF-8 chat_template.jinja must be copied byte-for-byte"
    );
    assert_eq!(
        std::fs::read(out_non_utf8.path().join("tokenizer_config.json")).unwrap(),
        base_raw_cfg.as_bytes(),
        "tokenizer_config.json must stay untouched when chat_template.jinja exists"
    );
    std::fs::remove_file(base_dir.path().join("chat_template.jinja")).unwrap();

    // 4. Broken chat_template.json is preserved byte-for-byte without overwriting tokenizer_config.json.
    let broken_json_bytes = b"{not valid json";
    std::fs::write(
        base_dir.path().join("chat_template.json"),
        broken_json_bytes,
    )
    .unwrap();
    let out_broken = TempDir::new("merge-chat-tpl-broken-json-out");
    merge_adapter(base_dir.path(), &ckpt, out_broken.path())
        .expect("merge broken chat_template.json");
    assert_eq!(
        std::fs::read(out_broken.path().join("chat_template.json")).unwrap(),
        broken_json_bytes,
        "broken chat_template.json must be copied byte-for-byte"
    );
    assert_eq!(
        std::fs::read(out_broken.path().join("tokenizer_config.json")).unwrap(),
        base_raw_cfg.as_bytes(),
        "tokenizer_config.json must stay untouched when chat_template.json exists"
    );
    std::fs::remove_file(base_dir.path().join("chat_template.json")).unwrap();

    // 5. Blank chat_template.jinja counts as no file in merge: writes trained template and drops blank file.
    std::fs::write(base_dir.path().join("chat_template.jinja"), "   \n").unwrap();
    let out_blank = TempDir::new("merge-chat-tpl-blank-jinja-out");
    merge_adapter(base_dir.path(), &ckpt, out_blank.path()).expect("merge blank jinja");
    assert!(!out_blank.path().join("chat_template.jinja").exists());
    let blank_cfg =
        std::fs::read_to_string(out_blank.path().join("tokenizer_config.json")).unwrap();
    assert!(blank_cfg.contains("<|im_start|>"), "{blank_cfg}");
    std::fs::remove_file(base_dir.path().join("chat_template.jinja")).unwrap();
}

#[test]
fn c1_b1_chat_template_json_preserved_across_export_pack_and_merge() {
    let base_dir = TempDir::new("c1-b1-chat-template-json");
    write_tiny_llama(base_dir.path());
    let mut cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(base_dir.path().join("config.json")).unwrap(),
    )
    .unwrap();
    cfg["max_position_embeddings"] = serde_json::json!(128);
    std::fs::write(base_dir.path().join("config.json"), cfg.to_string()).unwrap();
    let bl = serde_json::json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true
    });
    let mut vocab = serde_json::Map::new();
    for id in 0..(VOCAB - 2) {
        vocab.insert(format!("t{id}"), serde_json::json!(id));
    }
    vocab.insert("<|im_start|>".to_string(), serde_json::json!(VOCAB - 2));
    vocab.insert("<|im_end|>".to_string(), serde_json::json!(VOCAB - 1));
    let tok_json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
        "pre_tokenizer": bl, "post_processor": bl, "decoder": bl,
        "added_tokens": [
            {"id": VOCAB - 2, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": VOCAB - 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": []}
    });
    std::fs::write(base_dir.path().join("tokenizer.json"), tok_json.to_string()).unwrap();
    std::fs::write(
        base_dir.path().join("tokenizer_config.json"),
        r#"{"eos_token": "<|im_end|>"}"#,
    )
    .unwrap();
    std::fs::write(
        base_dir.path().join("chat_template.json"),
        r#"{"chat_template": "ONLY_JSON_TEMPLATE:{{ messages[0]['content'] }}"}"#,
    )
    .unwrap();

    // Loader ignores chat_template.json and trains with built-in ChatML.
    let loader_tok =
        ferrotensor_loader::Tokenizer::from_file(base_dir.path().join("tokenizer.json")).unwrap();
    assert!(!loader_tok.has_released_chat_template());

    // 1. Without a trained template, export-gguf preserves chat_template.json as develop did.
    let out_base = base_dir.path().join("base.gguf");
    let base_report = ferrotensor_trainer::gguf::export_gguf(
        base_dir.path(),
        "c1-base",
        None,
        &out_base,
        ferrotensor_trainer::gguf::GgufPrecision::F16,
    )
    .unwrap();
    assert!(
        base_report.has_chat_template,
        "export-gguf must preserve chat_template.json when no trained template is recorded"
    );
    let base_text = String::from_utf8_lossy(&std::fs::read(&out_base).unwrap()).into_owned();
    assert!(
        base_text.contains("ONLY_JSON_TEMPLATE"),
        "base GGUF must carry chat_template.json text"
    );

    // 2. pack preserves chat_template.json in its GGUF header as develop did.
    let out_pack = base_dir.path().join("base.ft.gguf");
    ferrotensor_trainer::gguf::pack(base_dir.path(), "c1-pack", None, &out_pack).unwrap();
    let pack_text = String::from_utf8_lossy(&std::fs::read(&out_pack).unwrap()).into_owned();
    assert!(
        pack_text.contains("ONLY_JSON_TEMPLATE"),
        "pack GGUF header must carry chat_template.json text"
    );

    // 3. merge followed by export-gguf keeps the template instead of writing a template-less GGUF.
    let mut ckpt = adapter(&[(
        "model.layers.0.self_attn.q_proj".to_string(),
        HIDDEN,
        HIDDEN,
    )]);
    ckpt.metadata.as_mut().unwrap().chat_template = Some("chatml".to_string());
    let merged_dir = TempDir::new("c1-b1-merged");
    merge_adapter(base_dir.path(), &ckpt, merged_dir.path()).unwrap();
    let out_merged_gguf = base_dir.path().join("merged.gguf");
    let merged_report = ferrotensor_trainer::gguf::export_gguf(
        merged_dir.path(),
        "c1-merged",
        None,
        &out_merged_gguf,
        ferrotensor_trainer::gguf::GgufPrecision::F16,
    )
    .unwrap();
    assert!(
        merged_report.has_chat_template,
        "merge followed by export-gguf must keep a chat template"
    );
    let merged_text =
        String::from_utf8_lossy(&std::fs::read(&out_merged_gguf).unwrap()).into_owned();
    assert!(
        merged_text.contains("ONLY_JSON_TEMPLATE"),
        "merge + export-gguf must carry preserved chat_template.json text"
    );

    // 4. export-gguf --lora with a ChatML-trained adapter exports the trained ChatML template.
    let out_lora = base_dir.path().join("lora.gguf");
    let lora_report = ferrotensor_trainer::gguf::export_gguf(
        base_dir.path(),
        "c1-lora",
        Some(&ckpt),
        &out_lora,
        ferrotensor_trainer::gguf::GgufPrecision::F16,
    )
    .unwrap();
    assert!(lora_report.has_chat_template);
    let lora_text = String::from_utf8_lossy(&std::fs::read(&out_lora).unwrap()).into_owned();
    assert!(
        !lora_text.contains("ONLY_JSON_TEMPLATE"),
        "GGUF with trained adapter must write the trained template instead of unused chat_template.json"
    );
    assert!(
        lora_text.contains("<|im_start|>assistant"),
        "GGUF with trained ChatML adapter must export the trained ChatML template"
    );

    for (tag, body, want) in [
        (
            "bare-list",
            r#"[{"name":"other","template":"OTHER"},{"name":"default","template":"BARE_LIST_DEFAULT"}]"#,
            "BARE_LIST_DEFAULT",
        ),
        ("obj-default", r#"{"default":"OBJ_DEFAULT"}"#, "OBJ_DEFAULT"),
        (
            "nested-default",
            r#"{"chat_template":{"default":"NESTED_DEFAULT"}}"#,
            "NESTED_DEFAULT",
        ),
    ] {
        std::fs::write(base_dir.path().join("chat_template.json"), body).unwrap();
        let out_f = base_dir.path().join(format!("{tag}.gguf"));
        let rep = ferrotensor_trainer::gguf::export_gguf(
            base_dir.path(),
            tag,
            None,
            &out_f,
            ferrotensor_trainer::gguf::GgufPrecision::F16,
        )
        .unwrap();
        assert!(
            rep.has_chat_template
                && String::from_utf8_lossy(&std::fs::read(&out_f).unwrap()).contains(want),
            "{tag}"
        );
    }
    std::fs::write(
        base_dir.path().join("chat_template.json"),
        "{not valid json",
    )
    .unwrap();
    let err = ferrotensor_trainer::gguf::export_gguf(
        base_dir.path(),
        "broken-json",
        None,
        &base_dir.path().join("broken.gguf"),
        ferrotensor_trainer::gguf::GgufPrecision::F16,
    )
    .expect_err("broken chat_template.json must pass parse error on");
    assert!(err.to_string().contains("chat_template.json"), "{err}");
}
