//! The WGSL of the paged cache's kernels: the shader texts with the declarations
//! of an f32 or f16 cache, and the attention with its loops written out.

use std::fmt::Write as _;

/// Positions in a page of a paged key-value cache, which is also the threads of
/// an attention workgroup.
pub const PAGE: usize = 128;

/// [`PAGE`] as the kernels count.
const KEYS: u32 = PAGE as u32;

/// Most query heads one attention workgroup takes, which bounds the registers of
/// a thread: it adds up one vec4 for each of them.
const MAX_HEADS: u32 = 16;

/// Most values of a head.
const MAX_HEAD_DIM: u32 = 256;

/// Most partial sums the outputs of a page are added up in.
const MAX_SUMS: u32 = 4;

/// Value rows a thread asks for at once.
const LOADS: u32 = 8;

/// Vec4s of a key a thread asks for at once.
const KEY_LOADS: u32 = 16;

/// Vec4s of workgroup memory the partial sums may take beyond the space of the
/// queries.
const SUMS_VEC4S: u32 = 1024;

/// What a compiled pair of attention kernels is made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Variant {
    /// The cache holds f16 pairs.
    pub(super) half: bool,
    /// Query heads of a workgroup (`PA_G`).
    pub(super) heads: u32,
    /// Vec4s of a head (`PA_D4`).
    pub(super) d4: u32,
    /// Partial sums of the outputs (`PA_P`).
    sums: u32,
    /// Heads whose partial sums are in workgroup memory at once (`PA_B`).
    batch: u32,
}

impl Variant {
    /// The kernels for `group` query heads on one KV head of `head_dim` values,
    /// on a device with `max_bytes` of workgroup memory, and the equal parts the
    /// heads are taken in: the fewest parts of at most `most` heads that fit.
    /// `None` when the kernels cannot take the shape.
    pub(super) fn of(
        (group, head_dim): (u32, u32),
        half: bool,
        max_bytes: u32,
        most: Option<u32>,
    ) -> Option<(Self, u32)> {
        if head_dim == 0 || head_dim > MAX_HEAD_DIM || !head_dim.is_multiple_of(4) || group == 0 {
            return None;
        }
        let d4 = head_dim / 4;
        let most = most.unwrap_or(MAX_HEADS).min(MAX_HEADS);
        (1..=group)
            .filter(|&parts| group.is_multiple_of(parts) && group / parts <= most)
            .find_map(|parts| {
                let heads = group / parts;
                let room = (heads * d4).max(SUMS_VEC4S);
                [4, 2, 1]
                    .into_iter()
                    .filter(|&sums| sums <= MAX_SUMS.min(KEYS / d4))
                    .flat_map(|sums| {
                        (1..=heads)
                            .rev()
                            .filter(move |&b| heads.is_multiple_of(b) && sums * b * d4 <= room)
                            .map(move |batch| Self {
                                half,
                                heads,
                                d4,
                                sums,
                                batch,
                            })
                    })
                    .find(|v| v.workgroup_bytes() <= max_bytes)
                    .map(|v| (v, parts))
            })
    }

    /// Bytes of workgroup memory the kernels declare.
    fn workgroup_bytes(self) -> u32 {
        let tile = (self.heads.max(self.sums * self.batch) * self.d4).max(KEYS);
        16 * tile + 4 * KEYS * self.heads + 4 * KEYS + 8 * self.heads.max(8)
    }

    /// The WGSL of the two kernels.
    pub(super) fn source(self) -> String {
        let (heads, d4) = (self.heads, self.d4);
        let shape: String = [
            ("G", heads),
            ("D4", d4),
            ("P", self.sums),
            ("B", self.batch),
        ]
        .iter()
        .map(|(name, value)| format!("const PA_{name}: u32 = {value}u;\n"))
        .collect();
        let shape = shape.trim_end();
        include_str!("../../shaders/paged_attention.wgsl")
            .replace("\r\n", "\n")
            .replace("%PA_SHAPE%", shape)
            .replace("%PA_KV%", loads(self.half))
            .replace("%PA_QUERIES%\n", &self.queries())
            .replace("%PA_SCORES%\n", &self.scores())
            .replace("%PA_VALUES%\n", &self.values())
            .replace("%PA_SUMS%\n", &self.sums())
    }

    /// The queries, from the row to workgroup memory.
    fn queries(self) -> String {
        let vec4s = self.heads * self.d4;
        let (mut load, mut store) = (String::new(), String::new());
        for first in (0..vec4s).step_by(KEYS as usize) {
            let _ = write!(
                load,
                "    var q_{first} = vec4<f32>(0.0);
    if (lid + {first}u < {vec4s}u) {{ q_{first} = pa_q[q0 + lid + {first}u] * scale; }}
"
            );
            let _ = writeln!(
                store,
                "    if (lid + {first}u < {vec4s}u) {{ pa_tile[lid + {first}u] = q_{first}; }}"
            );
        }
        load + &store
    }

    /// The scores of the thread's key for every head.
    fn scores(self) -> String {
        let mut s = String::new();
        for v in 0..self.heads {
            let _ = writeln!(s, "        var d_{v} = 0.0;");
        }
        for first in (0..self.d4).step_by(KEY_LOADS as usize) {
            let columns = first..(first + KEY_LOADS).min(self.d4);
            for c in columns.clone() {
                let _ = writeln!(s, "        let k_{c} = pa_load_k(key + {c}u);");
            }
            for v in 0..self.heads {
                let terms: Vec<String> = columns
                    .clone()
                    .map(|c| format!("dot(pa_tile[{}u], k_{c})", v * self.d4 + c))
                    .collect();
                let _ = writeln!(s, "        d_{v} += {};", terms.join(" + "));
            }
        }
        s.push_str("        let seen = item.z + lid >= see.x;\n");
        for v in 0..self.heads {
            let _ = writeln!(
                s,
                "        pa_sc[{}u + lid] = select(PA_NEG, d_{v}, seen);",
                v * KEYS
            );
        }
        s
    }

    /// The thread's share of the weighted values of every head.
    fn values(self) -> String {
        let mut s = String::new();
        for v in 0..self.heads {
            let _ = writeln!(s, "    var a_{v} = vec4<f32>(0.0);");
        }
        let _ = write!(
            s,
            "    // Only the values that the row sees: 0 times an infinity is not 0.
    let low = max(see.x, item.z) - item.z;
    if (vp < PA_P) {{
        for (var j = vp; j < len; j += {LOADS}u * PA_P) {{
"
        );
        for l in 0..LOADS {
            let _ = writeln!(
                s,
                "            var v_{l} = vec4<f32>(0.0);
            if (j + {l}u * PA_P >= low && j + {l}u * PA_P < len) {{
                v_{l} = pa_load_v(kv0 + (j + {l}u * PA_P) * PA_D4 + vd);
            }}"
            );
        }
        for v in 0..self.heads {
            let terms: Vec<String> = (0..LOADS)
                .map(|l| format!("pa_sc[{}u + j + {l}u * PA_P] * v_{l}", v * KEYS))
                .collect();
            let _ = writeln!(s, "            a_{v} += {};", terms.join(" + "));
        }
        s.push_str("        }\n    }\n");
        s
    }

    /// The partial sums through workgroup memory to the partial outputs.
    fn sums(self) -> String {
        let vec4s = self.batch * self.d4;
        let mut s = String::new();
        for first in (0..self.heads).step_by(self.batch as usize) {
            // The space of the queries is free by now; that of the last heads once
            // every thread has read it.
            if first > 0 {
                s.push_str("    workgroupBarrier();\n");
            }
            s.push_str("    if (vp < PA_P) {\n");
            for i in 0..self.batch {
                let _ = writeln!(
                    s,
                    "        pa_tile[(vp * PA_B + {i}u) * PA_D4 + vd] = a_{};",
                    first + i
                );
            }
            s.push_str("    }\n    workgroupBarrier();\n");
            for from in (0..vec4s).step_by(KEYS as usize) {
                let parts: Vec<String> = (0..self.sums)
                    .map(|p| format!("pa_tile[{}u + i]", p * vec4s))
                    .collect();
                let _ = write!(
                    s,
                    "    if (lid + {from}u < {vec4s}u) {{
        let i = lid + {from}u;
        let head = first_head + {first}u + i / PA_D4;
        pa_part[(first_slot + head * see.w) * PA_D4 + i % PA_D4] = {};
    }}
",
                    parts.join(" + ")
                );
            }
        }
        s
    }
}

/// The bindings and loads of the attention's keys and values.
fn loads(half: bool) -> &'static str {
    if half {
        "\
@group(0) @binding(1) var<storage, read> pa_k: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> pa_v: array<vec2<u32>>;
fn pa_wide(w: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}
fn pa_load_k(i: u32) -> vec4<f32> { return pa_wide(pa_k[i]); }
fn pa_load_v(i: u32) -> vec4<f32> { return pa_wide(pa_v[i]); }
"
    } else {
        "\
@group(0) @binding(1) var<storage, read> pa_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pa_v: array<vec4<f32>>;
fn pa_load_k(i: u32) -> vec4<f32> { return pa_k[i]; }
fn pa_load_v(i: u32) -> vec4<f32> { return pa_v[i]; }
"
    }
}

/// The function of kv_cache_f16.wgsl that rounds to an f16.
fn round_f16() -> String {
    let text = include_str!("../../shaders/kv_cache_f16.wgsl").replace("\r\n", "\n");
    let start = text.find("fn kv_f16_bits_rne").unwrap_or(0);
    let end = text[start..]
        .find("\n}\n")
        .map_or(text.len(), |i| start + i + 3);
    text[start..end].to_string()
}

/// The WGSL of `paged_store`, `paged_rope` and `paged_split_heads`, for a cache of
/// f16 pairs or of f32.
pub(super) fn rows_source(half: bool) -> String {
    let stores = if half {
        round_f16()
            + "\
@group(0) @binding(0) var<storage, read_write> pr_k: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> pr_v: array<vec2<u32>>;
fn pr_half(v: vec4<f32>) -> vec2<u32> {
    let b = bitcast<vec4<u32>>(v);
    return vec2<u32>(kv_f16_bits_rne(b.x) | (kv_f16_bits_rne(b.y) << 16u),
                     kv_f16_bits_rne(b.z) | (kv_f16_bits_rne(b.w) << 16u));
}
fn pr_store_k(i: u32, v: vec4<f32>) { pr_k[i] = pr_half(v); }
fn pr_store_v(i: u32, v: vec4<f32>) { pr_v[i] = pr_half(v); }"
    } else {
        "\
@group(0) @binding(0) var<storage, read_write> pr_k: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> pr_v: array<vec4<f32>>;
fn pr_store_k(i: u32, v: vec4<f32>) { pr_k[i] = v; }
fn pr_store_v(i: u32, v: vec4<f32>) { pr_v[i] = v; }"
            .to_string()
    };
    let rows = include_str!("../../shaders/paged_rows.wgsl")
        .replace("\r\n", "\n")
        .replace("%PR_KV%", &stores);
    rows + "\n" + &include_str!("../../shaders/paged_heads.wgsl").replace("\r\n", "\n")
}

/// The WGSL of `paged_selected_decode` and `paged_selected_reduce`, for an f16 or f32
/// paged cache.
pub(super) fn selected_source(half: bool) -> String {
    let kv = if half {
        "\
@group(0) @binding(1) var<storage, read> ps_k: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> ps_v: array<vec2<u32>>;
fn ps_wide(w: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}
fn ps_load_k(i: u32) -> vec4<f32> { return ps_wide(ps_k[i]); }
fn ps_load_v(i: u32) -> vec4<f32> { return ps_wide(ps_v[i]); }
"
    } else {
        "\
@group(0) @binding(1) var<storage, read> ps_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ps_v: array<vec4<f32>>;
fn ps_load_k(i: u32) -> vec4<f32> { return ps_k[i]; }
fn ps_load_v(i: u32) -> vec4<f32> { return ps_v[i]; }
"
    };
    include_str!("../../shaders/paged_selected.wgsl")
        .replace("\r\n", "\n")
        .replace("%PS_KV%", kv)
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::super::super::coop::immediate_source;
    use super::{round_f16, rows_source, selected_source, Variant};

    fn validate(what: &str, source: &str) {
        for source in [source.to_string(), immediate_source(source)] {
            let module = match naga::front::wgsl::parse_str(&source) {
                Ok(module) => module,
                Err(e) => panic!("{what}: {}", e.emit_to_string(&source)),
            };
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            if let Err(e) = validator.validate(&module) {
                panic!("{what}: {}", e.emit_to_string(&source));
            }
        }
    }

    #[test]
    fn every_shader_validates_with_uniforms_and_with_immediates() {
        assert!(round_f16().starts_with("fn kv_f16_bits_rne") && round_f16().ends_with("}\n"));
        for d in [64, 128] {
            validate("the cooperative attention", &super::super::coop::source(d));
        }
        for half in [false, true] {
            validate("the rows", &rows_source(half));
            validate("the selected rows", &selected_source(half));
            // Query heads on a KV head and values of a head: Muse Glimmer 1.5, Llama
            // 3 and Qwen3, SmolLM2, multi-query attention, small test models, and Qwen3.5.
            for shape in [
                (16, 128),
                (4, 128),
                (3, 64),
                (1, 64),
                (48, 64),
                (2, 8),
                (5, 96),
                (4, 256),
            ] {
                for bytes in [16_384, 32_768, 49_152] {
                    for most in [None, Some(8)] {
                        let Some((v, parts)) = Variant::of(shape, half, bytes, most) else {
                            panic!("no variant for {shape:?} in {bytes} bytes");
                        };
                        assert!(v.workgroup_bytes() <= bytes, "{v:?}");
                        assert_eq!(v.heads * parts, shape.0, "{v:?}");
                        assert!(v.heads <= most.unwrap_or(16), "{v:?}");
                        validate(&format!("{v:?}"), &v.source());
                    }
                }
            }
        }
        for shape in [(0, 64), (4, 0), (4, 130), (4, 260)] {
            assert_eq!(Variant::of(shape, false, 49_152, None), None, "{shape:?}");
        }
    }

    #[test]
    fn muse_takes_all_heads_of_a_kv_head_at_once_where_the_memory_allows() {
        let of = |bytes, most| {
            Variant::of((16, 128), true, bytes, most).map(|(v, parts)| (v.heads, parts, v.sums))
        };
        assert_eq!(of(49_152, None), Some((16, 1, 4)));
        assert_eq!(of(32_768, None), Some((16, 1, 4)));
        assert_eq!(of(49_152, Some(8)), Some((8, 2, 4)));
    }
}
