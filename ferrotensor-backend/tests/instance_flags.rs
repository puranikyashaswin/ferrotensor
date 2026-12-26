//! The wgpu instance reads wgpu's flag variables. A test binary of its own,
//! since it sets one for the whole process.

#[test]
fn the_instance_flags_read_the_environment() {
    std::env::set_var("WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER", "1");
    assert!(ferrotensor_backend::adapters::instance_flags()
        .contains(wgpu::InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER));
}
