//! Flash attention v2 pipelines for `head_dim` in `129..=256`.
//!
//! Generated from the `<= 128` forward and backward WGSL shaders with half as
//! many keys per tile (`4` instead of `8`) and twice as many `vec4` slices per
//! thread (`8` instead of `4`), so every entry point stays under the 16 KiB
//! WebGPU workgroup memory floor. The core shaders and pipelines stay untouched.

use super::{immediate_params, ComputeEngine, Kernel, LazyKernel};
use crate::WgpuContext;

/// First `head_dim` handled by the 256-dim pipelines.
const WIDE_MIN_HEAD_DIM: u32 = 128;

/// Whether `head_dim` dispatches to the 256-dim pipelines.
pub(super) const fn uses_wide_pipeline(head_dim: u32) -> bool {
    head_dim > WIDE_MIN_HEAD_DIM
}

struct Replacement {
    name: &'static str,
    from: &'static str,
    to: &'static str,
    count: usize,
}

const DECODE_ACC_OLD: &str = concat!(
    "        if (lid < d_len) {\n",
    "            acc *= corr;\n",
    "            let keys = min(FA_DEC_KEYS, k_end - k_start);\n",
    "            for (var j = 0u; j < keys; j++) {\n",
    "                let v_row = ((batch_idx * p.seq_k + k_start + j)",
    " * p.num_kv_heads + kv_head_idx) * d_len;\n",
    "                acc = fma(fa_dec_w[j], flash_v2_v[v_row + lid], acc);\n",
    "            }\n",
    "        }",
);

const DECODE_ACC_NEW: &str = concat!(
    "        let d1 = lid + FA_DEC_KEYS;\n",
    "        if (lid < d_len) {\n",
    "            acc0 *= corr;\n",
    "            acc1 *= corr;\n",
    "            let keys = min(FA_DEC_KEYS, k_end - k_start);\n",
    "            for (var j = 0u; j < keys; j++) {\n",
    "                let v_row = ((batch_idx * p.seq_k + k_start + j)",
    " * p.num_kv_heads + kv_head_idx) * d_len;\n",
    "                let w = fa_dec_w[j];\n",
    "                acc0 = fma(w, flash_v2_v[v_row + lid], acc0);\n",
    "                if (d1 < d_len) {\n",
    "                    acc1 = fma(w, flash_v2_v[v_row + d1], acc1);\n",
    "                }\n",
    "            }\n",
    "        }",
);

const DECODE_STORE_OLD: &str = concat!(
    "    if (lid < d_len) {\n",
    "        var inv = 0.0;\n",
    "        if (l_run > 0.0) { inv = 1.0 / l_run; }\n",
    "        flash_v2_out[q_base + lid] = acc * inv;\n",
    "    }",
);

const DECODE_STORE_NEW: &str = concat!(
    "    if (lid < d_len) {\n",
    "        var inv = 0.0;\n",
    "        if (l_run > 0.0) { inv = 1.0 / l_run; }\n",
    "        flash_v2_out[q_base + lid] = acc0 * inv;\n",
    "        if (lid + FA_DEC_KEYS < d_len) {\n",
    "            flash_v2_out[q_base + lid + FA_DEC_KEYS] = acc1 * inv;\n",
    "        }\n",
    "    }",
);

const FWD_REPLACEMENTS: &[Replacement] = &[
    Replacement {
        name: "FA_TILE_K",
        from: "const FA_TILE_K: u32 = 8u;",
        to: "const FA_TILE_K: u32 = 4u;",
        count: 1,
    },
    Replacement {
        name: "FA_MAX_D",
        from: "const FA_MAX_D: u32 = 128u;",
        to: "const FA_MAX_D: u32 = 256u;",
        count: 1,
    },
    Replacement {
        name: "FA_SLICES",
        from: "const FA_SLICES: u32 = 4u;",
        to: "const FA_SLICES: u32 = 8u;",
        count: 1,
    },
    Replacement {
        name: "fa_part",
        from: "var<workgroup> fa_part: array<f32, 1024>;",
        to: "var<workgroup> fa_part: array<f32, 512>;",
        count: 1,
    },
    Replacement {
        name: "q_reg",
        from: "    var q_reg: array<vec4<f32>, 4>;",
        to: "    var q_reg: array<vec4<f32>, 8>;",
        count: 1,
    },
    Replacement {
        name: "acc",
        from: "    var acc: array<vec4<f32>, 4>;",
        to: "    var acc: array<vec4<f32>, 8>;",
        count: 1,
    },
    Replacement {
        name: "s",
        from: "            var s: array<f32, 8>; // FA_TILE_K",
        to: "            var s: array<f32, 4>; // FA_TILE_K",
        count: 1,
    },
    Replacement {
        name: "fa_dec_q",
        from: "var<workgroup> fa_dec_q: array<vec4<f32>, 32>; // [FA_MAX_D / 4]",
        to: "var<workgroup> fa_dec_q: array<vec4<f32>, 64>; // [FA_MAX_D / 4]",
        count: 1,
    },
    Replacement {
        name: "decode_acc_decl",
        from: "    var acc = 0.0;\n",
        to: "    var acc0 = 0.0;\n    var acc1 = 0.0;\n",
        count: 1,
    },
    Replacement {
        name: "decode_acc_loop",
        from: DECODE_ACC_OLD,
        to: DECODE_ACC_NEW,
        count: 1,
    },
    Replacement {
        name: "decode_store",
        from: DECODE_STORE_OLD,
        to: DECODE_STORE_NEW,
        count: 1,
    },
];

const BWD_REPLACEMENTS: &[Replacement] = &[
    Replacement {
        name: "FAB_TILE",
        from: "const FAB_TILE: u32 = 8u;",
        to: "const FAB_TILE: u32 = 4u;",
        count: 1,
    },
    Replacement {
        name: "FAB_D4",
        from: "const FAB_D4: u32 = 32u;     // max head_dim / 4",
        to: "const FAB_D4: u32 = 64u;     // max head_dim / 4",
        count: 1,
    },
    Replacement {
        name: "FAB_SLICES",
        from: "const FAB_SLICES: u32 = 4u;  // vec4s of head_dim per thread: FAB_D4 / FAB_TPR",
        to: "const FAB_SLICES: u32 = 8u;  // vec4s of head_dim per thread: FAB_D4 / FAB_TPR",
        count: 1,
    },
    Replacement {
        name: "fab2_part",
        from: "var<workgroup> fab2_part: array<vec2<f32>, 1024>;",
        to: "var<workgroup> fab2_part: array<vec2<f32>, 512>;",
        count: 1,
    },
    Replacement {
        name: "q_reg",
        from: "    var q_reg: array<vec4<f32>, 4>;",
        to: "    var q_reg: array<vec4<f32>, 8>;",
        count: 1,
    },
    Replacement {
        name: "do_reg",
        from: "    var do_reg: array<vec4<f32>, 4>;",
        to: "    var do_reg: array<vec4<f32>, 8>;",
        count: 1,
    },
    Replacement {
        name: "dq_acc",
        from: "    var dq_acc: array<vec4<f32>, 4>;",
        to: "    var dq_acc: array<vec4<f32>, 8>;",
        count: 1,
    },
    Replacement {
        name: "k_reg",
        from: "    var k_reg: array<vec4<f32>, 4>;",
        to: "    var k_reg: array<vec4<f32>, 8>;",
        count: 1,
    },
    Replacement {
        name: "v_reg",
        from: "    var v_reg: array<vec4<f32>, 4>;",
        to: "    var v_reg: array<vec4<f32>, 8>;",
        count: 1,
    },
    Replacement {
        name: "dk_acc",
        from: "    var dk_acc: array<vec4<f32>, 4>;",
        to: "    var dk_acc: array<vec4<f32>, 8>;",
        count: 1,
    },
    Replacement {
        name: "dv_acc",
        from: "    var dv_acc: array<vec4<f32>, 4>;",
        to: "    var dv_acc: array<vec4<f32>, 8>;",
        count: 1,
    },
];

fn apply_replacements(shader: &str, src: &str, table: &[Replacement]) -> Result<String, String> {
    let mut out = src.replace("\r\n", "\n");
    for r in table {
        let found = out.matches(r.from).count();
        if found != r.count {
            return Err(format!(
                "{shader}: pattern {:?} matched {found} times, expected {}",
                r.name, r.count
            ));
        }
        out = out.replace(r.from, r.to);
    }
    Ok(out)
}

/// Builds the combined 256-dim forward and backward WGSL source, returning an
/// error if any expected pattern does not occur the exact number of times.
pub(super) fn try_source_from(fwd: &str, bwd: &str) -> Result<String, String> {
    let fwd_out = apply_replacements("flash_attention_v2.wgsl", fwd, FWD_REPLACEMENTS)?;
    let bwd_out = apply_replacements("flash_attention_v2_backward.wgsl", bwd, BWD_REPLACEMENTS)?;
    Ok(format!("{fwd_out}\n{bwd_out}"))
}

/// Builds the combined 256-dim forward and backward WGSL source. Panics with a
/// clear message if any expected pattern count does not match.
#[expect(clippy::panic, reason = "a shader template mismatch is a build bug")]
pub(super) fn source_from(fwd: &str, bwd: &str) -> String {
    match try_source_from(fwd, bwd) {
        Ok(src) => src,
        Err(msg) => panic!("attention_256: {msg}"),
    }
}

/// Builds the 256-dim attention WGSL from the bundled forward and backward shaders.
pub(super) fn source() -> String {
    source_from(
        include_str!("../shaders/flash_attention_v2.wgsl"),
        include_str!("../shaders/flash_attention_v2_backward.wgsl"),
    )
}

/// Pipelines for `head_dim` in `129..=256`, each compiled on its first
/// dispatch. `flash_group_sum` has no `head_dim` limit and stays shared from
/// the core module.
pub(super) struct FlashAttn256Kernels {
    module: wgpu::ShaderModule,
    forward: LazyKernel,
    decode: LazyKernel,
    bwd_dq: LazyKernel,
    bwd_dkdv: LazyKernel,
}

impl FlashAttn256Kernels {
    fn new(ctx: &WgpuContext, immediates: bool) -> Self {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module = ctx
            .shader_checks()
            .module(&ctx.device, "flash_attention_256", src);
        Self {
            module,
            forward: LazyKernel::new("flash_attention_v2_metal"),
            decode: LazyKernel::new("flash_attention_decode"),
            bwd_dq: LazyKernel::new("flash_bwd_dq"),
            bwd_dkdv: LazyKernel::new("flash_bwd_dk_dv"),
        }
    }

    pub(super) fn forward(&self, ctx: &WgpuContext) -> &Kernel {
        self.forward.get(ctx, &self.module)
    }

    pub(super) fn decode(&self, ctx: &WgpuContext) -> &Kernel {
        self.decode.get(ctx, &self.module)
    }

    pub(super) fn bwd_dq(&self, ctx: &WgpuContext) -> &Kernel {
        self.bwd_dq.get(ctx, &self.module)
    }

    pub(super) fn bwd_dkdv(&self, ctx: &WgpuContext) -> &Kernel {
        self.bwd_dkdv.get(ctx, &self.module)
    }
}

impl ComputeEngine {
    /// Returns the 256-dim attention pipelines, making their module on first use.
    pub(super) fn flash_attn_256_kernels(&self, ctx: &WgpuContext) -> &FlashAttn256Kernels {
        self.flash_attn_256
            .get_or_init(|| FlashAttn256Kernels::new(ctx, self.immediates))
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{
        immediate_params, source, try_source_from, uses_wide_pipeline, BWD_REPLACEMENTS,
        FWD_REPLACEMENTS,
    };
    use std::collections::{BTreeMap, HashMap};

    const FWD_SRC: &str = include_str!("../shaders/flash_attention_v2.wgsl");
    const BWD_SRC: &str = include_str!("../shaders/flash_attention_v2_backward.wgsl");

    const WEBGPU_WORKGROUP_LIMIT: u32 = 16_384;

    /// Both sources with LF line ends: a Windows checkout can have CRLF.
    fn lf_sources() -> (String, String) {
        (FWD_SRC.replace("\r\n", "\n"), BWD_SRC.replace("\r\n", "\n"))
    }

    fn validate(src: &str, caps: naga::valid::Capabilities) -> naga::Module {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!(
                "attention_256: WGSL parse error:\n{}",
                e.emit_to_string(src)
            ),
        };
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "attention_256: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
        module
    }

    #[test]
    fn uses_wide_pipeline_boundary() {
        for head_dim in 1..=128 {
            assert!(!uses_wide_pipeline(head_dim), "head_dim={head_dim}");
        }
        for head_dim in 129..=256 {
            assert!(uses_wide_pipeline(head_dim), "head_dim={head_dim}");
        }
    }

    #[test]
    fn variant_validates_workgroup_bytes_and_immediates() {
        let src = source();
        let module = validate(&src, naga::valid::Capabilities::empty());
        let wg_vars: HashMap<&str, u32> = module
            .global_variables
            .iter()
            .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
            .map(|(_, v)| {
                let name = v.name.as_deref().unwrap_or("");
                let size = module.types[v.ty].inner.size(module.to_ctx());
                (name, size)
            })
            .collect();
        let expected_vars = [
            ("fa_k_tile", 4_096),
            ("fa_v_tile", 4_096),
            ("fa_part", 2_048),
            ("fa_dec_q", 1_024),
            ("fa_dec_w", 512),
            ("fa_dec_red", 512),
            ("fab2_t0", 4_096),
            ("fab2_t1", 4_096),
            ("fab2_part", 4_096),
        ];
        assert_eq!(wg_vars.len(), expected_vars.len());
        for (name, want) in expected_vars {
            assert_eq!(wg_vars.get(name).copied(), Some(want), "{name}");
        }
        let sum = |names: &[&str]| -> u32 {
            names
                .iter()
                .map(|n| wg_vars.get(n).copied().unwrap_or(0))
                .sum()
        };
        let fwd_metal = sum(&["fa_k_tile", "fa_v_tile", "fa_part"]);
        let fwd_decode = sum(&["fa_dec_q", "fa_dec_w", "fa_dec_red"]);
        let bwd = sum(&["fab2_t0", "fab2_t1", "fab2_part"]);
        assert_eq!(fwd_metal, 10_240);
        assert_eq!(fwd_decode, 2_048);
        assert_eq!(bwd, 12_288);
        assert!(fwd_metal <= WEBGPU_WORKGROUP_LIMIT);
        assert!(fwd_decode <= WEBGPU_WORKGROUP_LIMIT);
        assert!(bwd <= WEBGPU_WORKGROUP_LIMIT);

        let imm = immediate_params(&src);
        assert!(!imm.contains("var<uniform>"));
        let imm_module = validate(&imm, naga::valid::Capabilities::IMMEDIATES);
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&imm_module),
            super::super::IMMEDIATE_BYTES
        );
    }

    /// A size added to a core shader without a replacement still validates, so
    /// every sized array of the variant is listed here.
    #[test]
    fn variant_lists_every_sized_array() {
        let src = source();
        let mut found: BTreeMap<&str, usize> = BTreeMap::new();
        for line in src.lines() {
            let code = line.split("//").next().unwrap_or("");
            for (at, _) in code.match_indices("array<") {
                let mut depth = 0i32;
                let end = code[at..].find(|c: char| {
                    depth += i32::from(c == '<') - i32::from(c == '>');
                    c == '>' && depth == 0
                });
                let Some(end) = end else {
                    panic!("array type over several lines: {line}");
                };
                let ty = &code[at..=at + end];
                if ty.contains(',') {
                    *found.entry(ty).or_default() += 1;
                }
            }
        }
        let want = BTreeMap::from([
            ("array<f32, 128>", 2),
            ("array<f32, 4>", 1),
            ("array<f32, 512>", 1),
            ("array<vec2<f32>, 512>", 1),
            ("array<vec4<f32>, 256>", 4),
            ("array<vec4<f32>, 64>", 1),
            ("array<vec4<f32>, 8>", 9),
        ]);
        assert_eq!(
            found, want,
            "a sized array changed: does it depend on head_dim?"
        );
    }

    #[test]
    fn variant_handles_crlf_line_endings() {
        let (fwd, bwd) = lf_sources();
        let fwd_crlf = fwd.replace('\n', "\r\n");
        let bwd_crlf = bwd.replace('\n', "\r\n");
        let got = match try_source_from(&fwd_crlf, &bwd_crlf) {
            Ok(s) => s,
            Err(e) => panic!("CRLF transform failed: {e}"),
        };
        assert!(!got.contains('\r'));
        assert_eq!(got, source());
    }

    #[test]
    fn variant_rejects_missing_and_duplicate_patterns() {
        let (fwd, bwd) = lf_sources();
        for r in FWD_REPLACEMENTS {
            let missing = fwd.replacen(r.from, "", 1);
            let err = try_source_from(&missing, &bwd)
                .err()
                .unwrap_or_else(|| panic!("missing fwd pattern {:?} accepted", r.name));
            assert!(err.contains(r.name), "{err}");

            let dup = format!("{fwd}\n{}", r.from);
            let err = try_source_from(&dup, &bwd)
                .err()
                .unwrap_or_else(|| panic!("duplicate fwd pattern {:?} accepted", r.name));
            assert!(err.contains(r.name), "{err}");
        }
        for r in BWD_REPLACEMENTS {
            let missing = bwd.replacen(r.from, "", 1);
            let err = try_source_from(&fwd, &missing)
                .err()
                .unwrap_or_else(|| panic!("missing bwd pattern {:?} accepted", r.name));
            assert!(err.contains(r.name), "{err}");

            let dup = format!("{bwd}\n{}", r.from);
            let err = try_source_from(&fwd, &dup)
                .err()
                .unwrap_or_else(|| panic!("duplicate bwd pattern {:?} accepted", r.name));
            assert!(err.contains(r.name), "{err}");
        }
    }

    #[test]
    fn decode_variant_writes_both_halves() {
        let src = source();
        assert!(!src.contains("    var acc = 0.0;\n"));
        assert!(src.contains("let d1 = lid + FA_DEC_KEYS;"));
        assert!(src.contains("acc0 = fma(w, flash_v2_v[v_row + lid], acc0);"));
        assert!(src.contains("acc1 = fma(w, flash_v2_v[v_row + d1], acc1);"));
        assert!(src.contains("flash_v2_out[q_base + lid + FA_DEC_KEYS] = acc1 * inv;"));
    }
}
