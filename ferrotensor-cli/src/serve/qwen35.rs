//! Qwen3.5 and Qwen3 with experts in `ferrotensor serve`. These models run over the cache in
//! pages only, so there is no way of one request at a time to fall back to.

use super::many::{self, Served};
use super::tools::ModelTemplate;
use super::{model_name, Defaults, ServeArgs, Template};
use crate::model_id::{resolve_model, ModelSource};
use crate::{unmet, Device, KernelTiming, ModelArgs, Prompt, Result};
use ferrotensor_backend::{wgpu::PowerPreference, ComputeEngine, WgpuContext};
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, Q4Selection};
use ferrotensor_graph::paged::PagedModel;
use ferrotensor_graph::qwen35::Qwen35Model;
use ferrotensor_loader::qwen35_config::{load_qwen35_config, QWEN35_MODEL_TYPES};
use ferrotensor_loader::{Lfm2Config, Tokenizer};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The directory of `model` when its `config.json` names a model of these families. Whatever
/// cannot be read is left to the loading of the other families, which says what is wrong.
pub(super) fn detect(model: &Path) -> Option<PathBuf> {
    let dir = resolve_model(model).ok()?;
    let text = std::fs::read(dir.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_slice(&text).ok()?;
    let kind = config.get("model_type")?.as_str()?;
    QWEN35_MODEL_TYPES.contains(&kind).then_some(dir)
}

/// A loaded model and what the server needs beside it.
pub(super) struct Loaded {
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
    tokenizer: Tokenizer,
    config: Lfm2Config,
    model: Qwen35Model,
    q4: bool,
}

impl Loaded {
    /// Loads the model in `dir` with the weights that `args` asks for.
    ///
    /// # Errors
    /// When a file is missing or cannot be read, and what the builder refuses.
    pub(super) async fn open(args: &ModelArgs, dir: PathBuf) -> Result<Self> {
        let path = dir.join("config.json");
        let (mut config, text) = load_qwen35_config(&path)
            .map_err(|e| unmet(format!("cannot read {}: {e}", path.display())))?;
        let source = ModelSource::Dir(dir.clone());
        source.check_not_pre_quantized(&config)?;
        source.add_end_tokens(&mut config);
        let tokenizer = source.tokenizer()?;
        if !tokenizer.has_released_chat_template() {
            return Err(unmet(format!(
                "{} has no chat template (chat_template.jinja or tokenizer_config.json)",
                dir.display()
            )));
        }
        let weights = source.into_weights()?;
        let (power, fallback) = match args.device {
            Device::Auto | Device::Gpu => (PowerPreference::HighPerformance, false),
            Device::Cpu => (PowerPreference::LowPower, true),
        };
        let ctx = WgpuContext::try_new_with_timing(power, fallback, KernelTiming::Off).await?;
        let ctx = Arc::new(ctx);
        let engine = Arc::new(ComputeEngine::new(&ctx));
        let (layers, hidden, vocab) = (
            config.num_hidden_layers,
            config.hidden_size,
            config.vocab_size,
        );
        eprintln!("device: {}", ctx.adapter_info());
        eprintln!(
            "model:  {} ({layers} layers, hidden {hidden}, vocab {vocab})",
            dir.display()
        );
        let q4 = args.q4_selection();
        if let Some(Q4Selection {
            modules,
            skip,
            group,
        }) = &q4
        {
            let skip = match &skip[..] {
                [] => "none".to_owned(),
                skip => skip.join(","),
            };
            let (modules, group) = (modules.join(","), group.size());
            eprintln!("weights: 4-bit {modules} (skip {skip}) in groups of {group}, other linear weights f16, routers and steering projections f32");
        }
        if args.q8_weights {
            eprintln!("weights: 8-bit (groups of 32) for the linear weights, lm_head included, but for the steering projections in f32");
        }
        let model = ctx.catch_errors(|| {
            let mut builder =
                Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config.clone())
                    .with_f16_weights(!args.f32_weights)
                    .with_q8_weights(args.q8_weights);
            if let Some(q4) = q4.clone() {
                builder = builder.with_q4_selection(q4);
            }
            builder.build_qwen35(&text)
        })?;
        Ok(Self {
            model: model.map_err(|e| unmet(e.to_string()))?,
            ctx,
            engine,
            tokenizer,
            config,
            q4: q4.is_some(),
        })
    }

    /// The model for the server, whose conversations have at most `max_context` tokens where
    /// the checkpoint does not say how long they may be.
    pub(super) fn served(&self, max_context: usize) -> Served<'_> {
        let prompt = Prompt::for_model_chat(&self.tokenizer, &self.config, Vec::new());
        Served {
            ctx: &self.ctx,
            engine: &self.engine,
            tokenizer: &self.tokenizer,
            template: None,
            tags: None,
            model: &self.model,
            single: None,
            vocab: self.config.vocab_size,
            context: self.model.max_positions().unwrap_or(max_context),
            stop: prompt.stop,
            q4: self.q4,
            opening: if self.model.state_shapes().is_empty() {
                0
            } else {
                opening_tokens(&self.tokenizer).unwrap_or_else(|e| {
                    eprintln!("note:   each turn of a chat reads the one before again: {e}");
                    0
                })
            },
            beside_replies: many::BESIDE_REPLIES,
        }
    }
}

/// How many tokens at the end of a prompt the prompt of the next turn does not have there: the
/// templates of Qwen3.5 open a thought for the reply and leave it out of earlier turns.
///
/// # Errors
/// When the template does not print such a chat.
fn opening_tokens(tokenizer: &Tokenizer) -> std::result::Result<usize, String> {
    let turns = [("user", "hi"), ("assistant", "hi"), ("user", "hi")];
    let prompt = |turns: &[_]| {
        let ids = tokenizer.encode_released_messages(turns)?;
        ids.ok_or_else(|| "the model has no chat template".to_owned())
    };
    let (first, next) = (prompt(&turns[..1])?, prompt(&turns)?);
    let both = first.iter().zip(&next).take_while(|(a, b)| a == b);
    Ok(first.len() - both.count())
}

/// Runs the server for the model in `dir` until the process ends.
///
/// # Errors
/// [`crate::Unmet`] for a flag that these models do not support and when the GPU memory does
/// not hold the pages; the usual loading errors otherwise.
pub(super) async fn run(args: ServeArgs, dir: PathBuf, listener: TcpListener) -> Result<()> {
    if args.lora.is_some() {
        return Err(unmet(
            "--lora is not supported for Qwen3.5 and Qwen3 with experts",
        ));
    }
    let loaded = Loaded::open(&args.model, dir).await?;
    let template = ModelTemplate::new(loaded.tokenizer.clone());
    eprintln!("chat template: model");
    eprintln!("{}", template.tools_line());
    let mut defaults = Defaults::from_args(&args.sampling, args.max_tokens_cap);
    defaults.template = Template::Model(Arc::new(template));
    let (served, name) = (
        loaded.served(args.max_context),
        model_name(&args.model.model),
    );
    match many::run(&args, &served, &name, defaults, listener)? {
        Some((_, _, reason)) => Err(unmet(reason)),
        None => Ok(()),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A tokenizer with one token for each byte, and a template that writes `earlier` in front of
    /// each earlier reply and `opening` in front of the next one. The line end of a template's last
    /// line is not printed, so something stands behind it.
    fn with_template(earlier: &str, opening: &str) -> Tokenizer {
        let json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json().to_string();
        let template = format!(
            "{{% for m in messages %}}<{{{{ m.role }}}}>{{% if m.role == 'assistant' %}}{earlier}{{% endif %}}{{{{ m.content }}}}{{% endfor %}}<assistant>{opening}{{{{ '' }}}}"
        );
        let origin = Path::new("t");
        Tokenizer::from_json_text_with_templates(origin, &json, None, Some(&template), None, None)
            .unwrap()
    }

    #[test]
    fn the_opening_of_a_reply_is_what_the_next_turn_leaves_out() {
        let thought = "<think>\n\n</think>\n\n";
        let opening = |earlier, opening| opening_tokens(&with_template(earlier, opening));
        assert_eq!(opening("", thought), Ok(thought.len()));
        assert_eq!(opening("", "<think>\n"), Ok(8));
        assert_eq!((opening(thought, thought), opening("", "")), (Ok(0), Ok(0)));
        let refused = opening("{{ raise_exception('no second turn') }}", thought);
        assert!(refused.unwrap_err().contains("no second turn"));
    }
}
