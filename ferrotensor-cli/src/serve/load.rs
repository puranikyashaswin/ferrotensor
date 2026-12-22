//! Loads the model of a server of many conversations, with its chat format and the
//! settings it is released with.

use super::format::ChatFormat;
use super::{Activations, ServeArgs};
use crate::{
    adapter_metadata, build_model, load_base, loaded_line, model_id, open_device, restore_adapter,
    unmet, Result,
};
use ferrotensor_backend::{ComputeEngine, KernelTiming, WgpuContext};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse_draft::DraftedMuse;
use ferrotensor_graph::muse_stages::MuseStages;
use ferrotensor_graph::paged::{PagedModel, Place};
use ferrotensor_loader::chat_template::ChatTemplate;
use ferrotensor_loader::draft_config::load_draft_config;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::{Lfm2Config, Tokenizer, WeightsContext};
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

/// A model that is ready to answer.
pub(super) struct Served {
    pub(super) model: Box<dyn PagedModel>,
    pub(super) ctx: Arc<WgpuContext>,
    pub(super) engine: Arc<ComputeEngine>,
    pub(super) tokenizer: Arc<Tokenizer>,
    /// The chat format, or `None` for plain ChatML.
    pub(super) format: Option<ChatFormat>,
    /// The ids that end a reply.
    pub(super) stop: Vec<u32>,
    pub(super) config: Lfm2Config,
    pub(super) released: Released,
}

/// What `generation_config.json` says of the sampling a model is meant for.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub(super) struct Released {
    pub(super) temperature: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) top_p: Option<f32>,
    #[serde(default)]
    eos_token_id: Option<Ids>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
enum Ids {
    One(u32),
    Several(Vec<u32>),
}

impl Released {
    fn of(dir: &Path) -> Result<Self> {
        let path = dir.join("generation_config.json");
        match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| unmet(format!("{}: {e}", path.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(unmet(format!("{}: {e}", path.display()))),
        }
    }
}

/// The text of the chat template in `dir`, wherever the release keeps it.
fn template_source(dir: &Path) -> String {
    ["chat_template.jinja", "tokenizer_config.json"]
        .into_iter()
        .find_map(|name| std::fs::read_to_string(dir.join(name)).ok())
        .unwrap_or_default()
}

/// Whether `dir` holds a Muse Glimmer model.
fn is_muse(dir: &Path) -> bool {
    #[derive(Deserialize)]
    struct Kind {
        model_type: Option<String>,
    }
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Kind>(&bytes).ok())
        .is_some_and(|kind| kind.model_type.as_deref() == Some("muse_glimmer"))
}

/// Loads the model that `args` name.
///
/// # Errors
/// [`Unmet`](crate::Unmet) with a sentence that says why a model cannot be served.
pub(super) async fn load(args: &ServeArgs) -> Result<Served> {
    let dir = model_id::resolve_model(&args.model.model).ok();
    let muse = dir.as_deref().filter(|dir| is_muse(dir));
    let (model, ctx, engine, tokenizer, config) = match muse {
        Some(dir) => load_muse(args, dir).await?,
        None => load_llama(args).await?,
    };
    let (released, template) = match dir.as_deref().filter(|dir| dir.is_dir()) {
        Some(dir) => (Released::of(dir)?, ChatTemplate::from_dir(dir)?),
        None => (Released::default(), None),
    };
    let token = |token: &str| tokenizer.vocab.get(token).copied();
    let source = dir.as_deref().map(template_source).unwrap_or_default();
    let format = template.map(|t| ChatFormat::new(t, &source, &tokenizer));
    let chatml = token("<|im_start|>").and(token("<|im_end|>"));
    if format.is_none() && chatml.is_none() {
        return Err(unmet(
            "the model has no chat template (chat_template.jinja, or one in tokenizer_config.json) and its tokenizer has no <|im_start|> and <|im_end|> tokens for ChatML",
        ));
    }
    let mut stop = config.eos_token_ids.clone();
    match &released.eos_token_id {
        Some(Ids::One(id)) => stop.push(*id),
        Some(Ids::Several(ids)) => stop.extend(ids),
        None => {}
    }
    stop.extend(token("<|endoftext|>"));
    // It closes a turn of ChatML even when the config names another token.
    stop.extend(chatml.filter(|_| format.is_none() || source.contains("<|im_end|>")));
    // The tokenizer only guesses its end token, by the usual names or as id 2.
    if stop.is_empty() {
        stop.push(tokenizer.eos_token_id);
    }
    stop.sort_unstable();
    stop.dedup();
    Ok(Served {
        model,
        ctx,
        engine,
        tokenizer: Arc::new(tokenizer),
        format,
        stop,
        config,
        released,
    })
}

type Loaded = (
    Box<dyn PagedModel>,
    Arc<WgpuContext>,
    Arc<ComputeEngine>,
    Tokenizer,
    Lfm2Config,
);

/// A model of the Llama, Mistral, Qwen2, Qwen3 or GPT-2 family, with an adapter if one
/// is given.
async fn load_llama(args: &ServeArgs) -> Result<Loaded> {
    if args.activations != Activations::Full {
        return Err(unmet("--activations is supported for Muse Glimmer only"));
    }
    if args.draft.is_some() {
        return Err(unmet(
            "--draft is supported for Muse Glimmer only: no other model has a draft head here",
        ));
    }
    let base = load_base(&args.model, KernelTiming::Off).await?;
    let meta = args.lora.as_deref().map(adapter_metadata).transpose()?;
    let model = build_model(&base, meta.as_ref(), false)?;
    if let Some(path) = &args.lora {
        let n = restore_adapter(&base, &model, path)?;
        eprintln!("{}", loaded_line(path, n, meta.as_ref()));
    }
    let crate::Loaded {
        ctx,
        engine,
        tokenizer,
        config,
        ..
    } = base;
    Ok((Box::new(model), ctx, engine, tokenizer, config))
}

/// The GPUs `numbers`, each with an engine.
async fn open_places(numbers: &[usize]) -> Result<Vec<Place>> {
    let mut places = Vec::with_capacity(numbers.len());
    for &number in numbers {
        let ctx = Arc::new(WgpuContext::try_new_at(number, KernelTiming::Off).await?);
        let engine = Arc::new(ComputeEngine::new(&ctx));
        places.push(Place { ctx, engine });
    }
    Ok(places)
}

/// The text model of Muse Glimmer, in BF16 or in Meta's INT4 build.
async fn load_muse(args: &ServeArgs, dir: &Path) -> Result<Loaded> {
    if args.lora.is_some() {
        return Err(unmet("--lora is not supported for Muse Glimmer"));
    }
    if args.model.q4_weights || args.model.q8_weights || args.model.f32_weights {
        return Err(unmet(
            "Muse Glimmer is loaded as it is released: --q4-weights, --q8-weights and --f32-weights do not apply",
        ));
    }
    let (config, muse) = load_muse_config(&dir.join("config.json"))?;
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(unmet)?;
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir)?;
    let model_line = format!(
        "model:  {} ({} layers, hidden {}, vocab {})",
        dir.display(),
        config.num_hidden_layers,
        config.hidden_size,
        config.vocab_size
    );
    let int8 = args.activations == Activations::Int8;
    if args.model.gpu.len() > 1 {
        if args.draft.is_some() {
            return Err(unmet("--draft needs the whole model on one GPU for now"));
        }
        let places = open_places(&args.model.gpu).await?;
        let model = MuseStages::build(&places, (&weights, &config), &muse, int8)?;
        for (place, layers) in places.iter().zip(model.layers()) {
            let of = place.ctx.adapter_info();
            eprintln!(
                "device: {of}, layers {} to {}",
                layers.start,
                layers.end - 1
            );
        }
        eprintln!("{model_line}");
        let Some(Place { ctx, engine }) = places.last().cloned() else {
            return Err(unmet("--gpu names no GPU"));
        };
        return Ok((Box::new(model), ctx, engine, tokenizer, config));
    }
    let (ctx, engine) = open_device(&args.model, KernelTiming::Off).await?;
    eprintln!("device: {}", ctx.adapter_info());
    eprintln!("{model_line}");
    let model = Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config.clone())
        .with_int8_activations(int8)
        .build_muse(&muse)?;
    let Some(draft) = &args.draft else {
        return Ok((Box::new(model), ctx, engine, tokenizer, config));
    };
    let dir = model_id::resolve_model(draft)?;
    let (head, options) = load_draft_config(&dir.join("config.json"))?;
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir)?;
    // The model checks what the head proposes, so the head may round.
    let head = Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, head)
        .with_int8_activations(true)
        .build_muse_draft(&options)?;
    let model = DraftedMuse::new(model, head).map_err(unmet)?;
    eprintln!(
        "draft:  {} (up to {} tokens a round)",
        dir.display(),
        options.block_size
    );
    Ok((Box::new(model), ctx, engine, tokenizer, config))
}
