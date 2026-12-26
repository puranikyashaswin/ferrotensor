//! What wgpu accepts when two ranges of one buffer are in use at once. This
//! decides which buffers of a step may share a slab of the arena.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_arena_alias -- --ignored --nocapture --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{wgpu, UnifiedTensor, WgpuContext};

/// Bytes of each of the two ranges, and the elements in it.
const HALF: u64 = 256;
const N: usize = 64;

/// A buffer of two ranges, the first holding 0, 1, 2, ...
fn slab(ctx: &WgpuContext) -> wgpu::Buffer {
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("slab"),
        size: 2 * HALF,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let values: Vec<f32> = (0..N).map(|i| i as f32).collect();
    ctx.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&values));
    buffer
}

/// Writes `b = 2 a`, with `a` declared as `access`.
fn shader(access: &str) -> String {
    format!(
        "@group(0) @binding(0) var<storage, {access}> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    b[id.x] = a[id.x] * 2.0;
}}"
    )
}

/// The validation error that `work` raised, if any.
fn error_of<T>(ctx: &WgpuContext, work: impl FnOnce() -> T) -> (T, Option<String>) {
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = work();
    let error = pollster::block_on(scope.pop()).map(|e| e.to_string());
    (value, error)
}

fn pipeline(
    ctx: &WgpuContext,
    source: &str,
    layout: Option<&wgpu::PipelineLayout>,
) -> wgpu::ComputePipeline {
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    ctx.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
}

/// Binds the first range of `buffer` to `a` and the second to `b`, and runs
/// the kernel once.
fn run(ctx: &WgpuContext, pipeline: &wgpu::ComputePipeline, buffer: &wgpu::Buffer) {
    let range = |offset| {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset,
            size: wgpu::BufferSize::new(HALF),
        })
    };
    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: range(0),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: range(HALF),
            },
        ],
    });
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    ctx.queue.submit([encoder.finish()]);
}

/// The second range of `buffer`, read back.
fn second_range(ctx: &WgpuContext, buffer: &wgpu::Buffer) -> Vec<f32> {
    let out = UnifiedTensor::empty(ctx, &[N]);
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(buffer, HALF, out.buffer(), 0, HALF);
    ctx.queue.submit([encoder.finish()]);
    pollster::block_on(out.to_vec(ctx)).unwrap()
}

#[test]
#[ignore = "needs a GPU"]
fn a_read_only_and_a_read_write_range_of_one_buffer_are_refused() {
    let ctx = pollster::block_on(WgpuContext::new());
    let pipeline = pipeline(&ctx, &shader("read"), None);
    let buffer = slab(&ctx);
    let ((), error) = error_of(&ctx, || run(&ctx, &pipeline, &buffer));
    println!("read-only plus read-write: {error:?}");
    let error = error.expect("wgpu accepted it");
    assert!(error.contains("STORAGE_READ_ONLY"), "{error}");
}

#[test]
#[ignore = "needs a GPU"]
fn two_read_write_ranges_of_one_buffer_are_accepted() {
    let ctx = pollster::block_on(WgpuContext::new());
    let pipeline = pipeline(&ctx, &shader("read_write"), None);
    let buffer = slab(&ctx);
    let ((), error) = error_of(&ctx, || run(&ctx, &pipeline, &buffer));
    println!("two read-write ranges: {error:?}");
    assert_eq!(error, None);
    let doubled: Vec<f32> = (0..N).map(|i| 2.0 * i as f32).collect();
    assert_eq!(second_range(&ctx, &buffer), doubled);
}

/// Declaring every binding read-write in the layout, so that the kernels
/// keep their `read`, does not work: the layout must match the shader.
#[test]
#[ignore = "needs a GPU"]
fn a_read_write_layout_does_not_fit_a_read_only_binding() {
    let ctx = pollster::block_on(WgpuContext::new());
    let entry = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let group = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[entry(0), entry(1)],
        });
    let layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
    let (_, error) = error_of(&ctx, || pipeline(&ctx, &shader("read"), Some(&layout)));
    println!("read-write layout, read shader: {error:?}");
    assert!(error.is_some());
}

/// A copy between two tensors of one slab cannot be a buffer copy.
#[test]
#[ignore = "needs a GPU"]
fn a_copy_within_one_buffer_is_refused() {
    let ctx = pollster::block_on(WgpuContext::new());
    let buffer = slab(&ctx);
    let ((), error) = error_of(&ctx, || {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &buffer, HALF, HALF);
        ctx.queue.submit([encoder.finish()]);
    });
    println!("copy within one buffer: {error:?}");
    assert!(error.is_some());
}
