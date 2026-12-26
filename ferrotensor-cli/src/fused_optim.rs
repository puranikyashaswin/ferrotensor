//! `--fused-optim` and `--no-fused-optim` of `train`, `finetune` and
//! `pretrain`.

use clap::Args;

/// Whether the optimizer step runs as the fused AdamW step.
#[derive(Args, Clone, Copy, Debug)]
pub struct FusedOptimArgs {
    /// Update each tensor with AdamW in one dispatch that clips the gradient
    /// as it reads it, with no packed copy of the gradients or weights (the
    /// default with --grad-accum 1). Muon takes its own step.
    #[arg(long, overrides_with = "no_fused_optim")]
    fused_optim: bool,
    /// Take the standard optimizer step.
    #[arg(long, overrides_with = "fused_optim")]
    no_fused_optim: bool,
}

impl FusedOptimArgs {
    /// The choice for a run of `grad_accum` batches per optimizer step: the
    /// flag given last, and without one the fused step when there is no
    /// accumulation.
    pub fn enabled(self, grad_accum: usize) -> bool {
        self.fused_optim || (!self.no_fused_optim && grad_accum == 1)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        fused: FusedOptimArgs,
    }

    #[test]
    fn on_by_default_without_accumulation_and_the_last_flag_wins() {
        // The flags, then the choice at --grad-accum 1 and at 4.
        let cases: [(&[&str], bool, bool); 5] = [
            (&[], true, false),
            (&["--fused-optim"], true, true),
            (&["--no-fused-optim"], false, false),
            (&["--fused-optim", "--no-fused-optim"], false, false),
            (&["--no-fused-optim", "--fused-optim"], true, true),
        ];
        for (flags, at_one, at_four) in cases {
            let args = Cli::try_parse_from([&["x"], flags].concat()).unwrap().fused;
            assert_eq!(
                (args.enabled(1), args.enabled(4)),
                (at_one, at_four),
                "{flags:?}"
            );
        }
    }
}
