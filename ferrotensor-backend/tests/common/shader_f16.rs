//! The one rule for a test that needs `SHADER_F16`.
//!
//! Such a test returns early on a device without the feature, and the harness
//! reports it as passed. A CI runner that has the feature sets
//! `FERROTENSOR_REQUIRE_SHADER_F16=1`, so that losing it there (another
//! adapter, or DXC not loading on DX12) fails the run.

use ferrotensor_backend::WgpuContext;

const REQUIRE: &str = "FERROTENSOR_REQUIRE_SHADER_F16";

/// Whether the GPU of `ctx` has 16-bit shader floats; says so where it has none.
///
/// # Panics
///
/// Panics if the adapter has them and the device was not asked for them, or if
/// there are none and `FERROTENSOR_REQUIRE_SHADER_F16` is `1`.
pub fn has_f16(ctx: &WgpuContext) -> bool {
    let adapter = ctx.adapter.features().contains(wgpu::Features::SHADER_F16);
    let device = ctx.device.features().contains(wgpu::Features::SHADER_F16);
    assert_eq!(adapter, device, "the device was not asked for SHADER_F16");
    if !device {
        let name = ctx.adapter.get_info().name;
        assert!(
            std::env::var(REQUIRE).as_deref() != Ok("1"),
            "{REQUIRE}=1 and {name} has no SHADER_F16: a 16-bit test would be skipped"
        );
        eprintln!("skipped: {name} has no SHADER_F16");
    }
    device
}
