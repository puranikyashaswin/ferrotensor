//! Expert slots that host threads fill directly ([`SlotMemory`]), while the
//! GPU reads other slots of the same buffer. Run it with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-backend --test gpu_slot_memory -- --ignored --test-threads=1
//! ```
//!
//! On a GPU with memory of its own there is no slot memory and the tests say
//! that they are skipped.

// Where there is no slot memory, a `SlotMemory` has nothing to drop.
#![allow(clippy::unwrap_used, clippy::panic, clippy::drop_non_drop)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{
    wgpu, ComputeEngine, DType, ExpertEncoding, ExpertSlots, MoeBlock, ResidentArgs, ResidentTable,
    RouteLog, RowBatch, RowBuffers, RowEntry, SlotMemory, TableChange, UnifiedTensor, WgpuContext,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

/// Copies the slots of `src` whose word in `take` is 1 to the same place in
/// `dst`, through a kernel as the experts are read.
const COPY: &str = "
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> take: array<u32>;
@compute @workgroup_size(64)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = id.x / (arrayLength(&src) / arrayLength(&take));
    if (take[slot] == 1u) { dst[id.x] = src[id.x]; }
}
";

fn context() -> WgpuContext {
    pollster::block_on(WgpuContext::new())
}

fn shares_memory(ctx: &WgpuContext) -> bool {
    let probe = UnifiedTensor::empty_shared(ctx, &[4], DType::FP32);
    let shares = probe.slot_memory(0, 16).is_some();
    if !shares {
        eprintln!("SKIPPED: this GPU does not share its memory with the host");
    }
    shares
}

fn read(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<u32> {
    let values = pollster::block_on(t.to_vec(ctx)).unwrap();
    values.into_iter().map(f32::to_bits).collect()
}

/// Word `i` of `slot` in `round`. The top bits keep clear of NaN patterns.
fn word(round: usize, slot: usize, i: usize) -> u32 {
    let mixed = (round * 65_537 + slot * 4_099 + i) as u32;
    mixed.wrapping_mul(2_654_435_761) >> 4
}

fn entry(binding: u32, t: &UnifiedTensor) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: t.buffer().as_entire_binding(),
    }
}

/// Four threads fill four slots of sixteen while a submitted kernel reads the
/// other twelve; the next submission reads the four. 1,000 rounds.
#[test]
#[ignore = "needs a GPU"]
fn threads_fill_slots_while_the_gpu_reads_the_others() {
    const SLOTS: usize = 16;
    const WORDS: usize = 16 * 1024;
    const THREADS: usize = 4;
    const ROUNDS: usize = 1000;
    let _lock = gpu_lock::lock();
    let ctx = context();
    if !shares_memory(&ctx) {
        return;
    }
    let shape = [SLOTS, WORDS];
    let slots = UnifiedTensor::empty_shared(&ctx, &shape, DType::FP32);
    let old = UnifiedTensor::zeros(&ctx, &shape);
    let new = UnifiedTensor::zeros(&ctx, &shape);
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(COPY.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("copy"),
            compilation_options: Default::default(),
            cache: None,
        });
    let copy = |to: &UnifiedTensor, take: &[u32]| {
        let take: Vec<f32> = take.iter().map(|&t| f32::from_bits(t)).collect();
        let take = UnifiedTensor::new(&ctx, &take, &[SLOTS]);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[entry(0, &slots), entry(1, to), entry(2, &take)],
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((SLOTS * WORDS / 4 / 64) as u32, 1, 1);
        }
        ctx.queue.submit([encoder.finish()]);
    };
    // The round that last wrote each slot; 0 is the zeros of the start.
    let mut written = [0usize; SLOTS];
    let expected = |round: usize, slot: usize| -> Vec<u32> {
        if round == 0 {
            return vec![0; WORDS];
        }
        (0..WORDS).map(|i| word(round, slot, i)).collect()
    };
    std::thread::scope(|scope| {
        let (landed, lands) = mpsc::channel();
        let writers: Vec<_> = (0..THREADS)
            .map(|_| {
                let (send, jobs) = mpsc::channel::<(SlotMemory, usize, usize)>();
                let landed = landed.clone();
                scope.spawn(move || {
                    for (mut memory, round, slot) in jobs {
                        for (i, bytes) in memory
                            .as_mut_slice()
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .enumerate()
                        {
                            *bytes = word(round, slot, i).to_le_bytes();
                        }
                        drop(memory);
                        landed.send(slot).unwrap();
                    }
                });
                send
            })
            .collect();
        for round in 1..=ROUNDS {
            let mine: Vec<usize> = (0..THREADS).map(|t| (round * 5 + t * 3) % SLOTS).collect();
            let take: Vec<u32> = (0..SLOTS).map(|s| u32::from(!mine.contains(&s))).collect();
            // Not waited for: it runs while the threads write.
            copy(&old, &take);
            for (writer, &slot) in writers.iter().zip(&mine) {
                let memory = slots.slot_memory(slot * WORDS * 4, WORDS * 4).unwrap();
                writer.send((memory, round, slot)).unwrap();
            }
            for _ in &mine {
                lands.recv().unwrap();
            }
            let take: Vec<u32> = take.iter().map(|t| 1 - t).collect();
            copy(&new, &take);
            let (old, new) = (read(&ctx, &old), read(&ctx, &new));
            for (slot, &last) in written.iter().enumerate() {
                let at = slot * WORDS..(slot + 1) * WORDS;
                if mine.contains(&slot) {
                    let want = expected(round, slot);
                    assert!(new[at] == want[..], "round {round}, new slot {slot}");
                } else {
                    let want = expected(last, slot);
                    assert!(old[at] == want[..], "round {round}, old slot {slot}");
                }
            }
            for slot in mine {
                written[slot] = round;
            }
        }
    });
}

#[test]
#[ignore = "needs a GPU"]
fn an_expert_written_in_place_is_the_uploaded_one() {
    let _lock = gpu_lock::lock();
    let ctx = context();
    if !shares_memory(&ctx) {
        return;
    }
    let engine = ComputeEngine::new(&ctx);
    let x = input(&ctx);
    let weight = UnifiedTensor::new(&ctx, &[1.0], &[1]);
    for encoding in [ExpertEncoding::Q4 { group: 64 }, ExpertEncoding::F16] {
        let slots = ExpertSlots::with_encoding(&ctx, 5, HIDDEN, INTER, encoding).unwrap();
        let entries: Vec<Vec<u8>> = (0..5).map(|n| entry_bytes(&slots, n)).collect();
        // Slot 3 gets the bytes of slot 0 in place, between two others.
        for slot in [0, 1, 2, 4] {
            slots.write_slot_bytes(&ctx, slot, &entries[slot]).unwrap();
        }
        let product = |slot: u32| {
            let out = UnifiedTensor::zeros(&ctx, &[1, HIDDEN]);
            engine
                .moe_experts(&ctx, &slots, &x, 0, &[slot], &weight, &out, false)
                .unwrap();
            out
        };
        let before: Vec<Vec<u32>> = [0, 1, 2, 4].map(|s| read(&ctx, &product(s))).into();
        let mut memory = slots.slot_memory(3).unwrap();
        // The GPU works on the neighbours while the thread writes.
        let during = std::thread::scope(|s| {
            let writer = s.spawn(|| memory.as_mut_slice().copy_from_slice(&entries[0]));
            let during = [0, 1, 2, 4].map(product);
            ctx.flush();
            writer.join().unwrap();
            during
        });
        drop(memory);
        let in_place = read(&ctx, &product(3));
        assert!(in_place.iter().any(|&bits| f32::from_bits(bits) != 0.0));
        assert!(in_place == before[0], "{encoding:?}: not the uploaded bits");
        assert!(in_place != before[1], "every expert gives the same");
        for (out, before) in during.iter().zip(&before) {
            assert!(read(&ctx, out) == *before, "{encoding:?}: a neighbour");
        }
        for (slot, entry) in entries.iter().enumerate() {
            let entry = if slot == 3 { &entries[0] } else { entry };
            let mut memory = slots.slot_memory(slot).unwrap();
            assert!(memory.as_mut_slice() == &entry[..], "bytes of slot {slot}");
        }
    }
}

/// The GPU and the host never have a slot at the same time.
#[test]
#[ignore = "needs a GPU"]
fn a_slot_belongs_to_the_gpu_or_to_the_host() {
    let _lock = gpu_lock::lock();
    let ctx = context();
    if !shares_memory(&ctx) {
        return;
    }
    let engine = ComputeEngine::new(&ctx);
    let encoding = ExpertEncoding::Q4 { group: 64 };
    let new = |slots| ExpertSlots::with_encoding(&ctx, slots, HIDDEN, INTER, encoding).unwrap();
    let (slots, shared) = (new(4), new(1));
    let entry = entry_bytes(&slots, 0);
    let x = input(&ctx);
    let out = UnifiedTensor::zeros(&ctx, &[1, HIDDEN]);
    let weights = UnifiedTensor::new(&ctx, &[0.5, 0.5], &[2]);
    let router = UnifiedTensor::zeros(&ctx, &[8, HIDDEN]);
    let gate = UnifiedTensor::zeros(&ctx, &[HIDDEN]);
    let block = MoeBlock {
        router: &router,
        experts: &slots,
        shared: &shared,
        shared_gate: &gate,
        top_k: 2,
        norm_topk_prob: true,
        skip_beta: 0.0,
    };
    let mut table = ResidentTable::new(&ctx, 2, 8, 4).unwrap();
    let place = |layer, expert, slot| TableChange {
        layer,
        expert,
        slot,
    };
    let first = [
        place(1, 5, Some(1)),
        place(1, 7, Some(2)),
        place(0, 3, Some(3)),
    ];
    table.write(&ctx, &first).unwrap();
    let log = RouteLog::new(&ctx, 1, 2).unwrap();
    let experts = |ids: &[u32]| engine.moe_experts(&ctx, &slots, &x, 0, ids, &weights, &out, false);
    let resident = |table: &ResidentTable| {
        let args = ResidentArgs {
            table,
            log: &log,
            layer: 1,
            entry: 0,
        };
        let logits = engine.moe_block_forward_resident(&ctx, &block, &x, &out, &args);
        logits.map(|_| ())
    };

    // Recorded, then submitted, then finished.
    experts(&[1, 2]).unwrap();
    assert!(slots.slot_memory(1).is_none(), "recorded work reads it");
    assert!(slots.slot_memory(0).is_some(), "no work names it");
    ctx.synchronize();
    assert!(slots.slot_memory(1).is_some(), "the work is done");
    slots.write_slot_bytes(&ctx, 0, &entry).unwrap();
    assert!(slots.slot_memory(0).is_none(), "a copy into it is recorded");
    ctx.synchronize();
    assert!(slots.slot_memory(0).unwrap().as_mut_slice() == &entry[..]);

    // The pass of a layer may pick every expert in its table, and only those.
    resident(&table).unwrap();
    assert!(slots.slot_memory(1).is_none() && slots.slot_memory(2).is_none());
    assert!(slots.slot_memory(3).is_some(), "of another layer");
    ctx.synchronize();

    let memory = slots.slot_memory(2).unwrap();
    experts(&[0, 1]).unwrap();
    assert!(experts(&[1, 2]).is_err());
    assert!(slots.write_slot_bytes(&ctx, 2, &entry).is_err());
    assert!(slots.resized(&ctx, 4, &[0, 2]).is_err());
    assert!(resident(&table).is_err(), "the table still names it");
    let entry_of_2 = RowEntry {
        row: 0,
        pick: 0,
        slot: 2,
    };
    let batch = RowBatch::from_entries(4, &[vec![1.0]], &[vec![entry_of_2]]).unwrap();
    let buffers = RowBuffers::with_capacity(&ctx, &slots, 1, 1).unwrap();
    buffers.fill(&ctx, &batch).unwrap();
    let rows = || engine.moe_experts_rows(&ctx, &slots, &x, &batch, &buffers, 0);
    assert!(rows().is_err());
    table.write(&ctx, &[place(1, 7, None)]).unwrap();
    resident(&table).unwrap();
    drop(memory);
    table.write(&ctx, &[place(1, 6, Some(2))]).unwrap();
    resident(&table).unwrap();
    experts(&[1, 2]).unwrap();
    rows().unwrap();
    ctx.synchronize();
    assert!((0..4).all(|slot| slots.slot_memory(slot).is_some()));
}

/// The experts of the 35B model.
const HIDDEN: usize = 2048;
const INTER: usize = 512;

fn input(ctx: &WgpuContext) -> UnifiedTensor {
    let x: Vec<f32> = (0..HIDDEN)
        .map(|i| ((i * 37 % 101) as f32) / 50.0 - 1.0)
        .collect();
    UnifiedTensor::new(ctx, &x, &[1, HIDDEN])
}

/// The bytes of expert `n`: small f16 values, which are valid weights and
/// valid scales and codes.
fn entry_bytes(slots: &ExpertSlots, n: usize) -> Vec<u8> {
    (0..slots.slot_bytes() / 2)
        .flat_map(|i| {
            let v = (((i + n * 131) * 7919 % 2003) as f32 / 2003.0 - 0.5) * 0.1;
            half_bits(v).to_le_bytes()
        })
        .collect()
}

/// The f16 nearest below `v` in size, for |v| in the normal range or zero.
fn half_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exponent <= 0 {
        return 0;
    }
    ((bits >> 16) & 0x8000) as u16 | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

#[test]
#[ignore = "needs a GPU"]
fn slot_memory_outlives_its_buffer_and_has_one_owner() {
    let _lock = gpu_lock::lock();
    let ctx = context();
    if !shares_memory(&ctx) {
        return;
    }
    let encoding = ExpertEncoding::Q4 { group: 64 };
    let slots = ExpertSlots::with_encoding(&ctx, 3, HIDDEN, INTER, encoding).unwrap();
    let bytes = slots.slot_bytes();
    let mut memory = slots.slot_memory(1).unwrap();
    assert_eq!(memory.len(), bytes);
    // A read past the page cache needs a page-aligned target.
    assert_eq!(memory.as_mut_slice().as_ptr().align_offset(16 * 1024), 0);
    assert!(memory.as_mut_slice().iter().all(|&b| b == 0), "not zeroed");
    assert!(slots.slot_memory(1).is_none(), "a second owner");
    assert!(slots.slot_memory(3).is_none(), "past the end");
    assert!(slots.slot_memory(0).is_some() && slots.slot_memory(2).is_some());
    drop(slots.slot_memory(0));
    let resized = slots.resized(&ctx, 2, &[0]).unwrap();
    assert!(resized.slot_memory(1).is_some(), "another buffer");
    drop(slots);
    ctx.synchronize();
    // The memory of a dropped buffer would be given out again here.
    let others: Vec<_> = (0..8)
        .map(|_| ExpertSlots::with_encoding(&ctx, 3, HIDDEN, INTER, encoding).unwrap())
        .collect();
    let memory = std::thread::spawn(move || {
        memory.as_mut_slice().fill(0x5a);
        memory
    });
    let mut memory = memory.join().unwrap();
    assert!(memory.as_mut_slice().iter().all(|&b| b == 0x5a));
    for other in &others {
        for slot in 0..3 {
            let mut clean = other.slot_memory(slot).unwrap();
            assert!(clean.as_mut_slice().iter().all(|&b| b == 0));
        }
    }

    let plain = UnifiedTensor::empty_shared(&ctx, &[100], DType::FP32);
    let part = plain.slot_memory(100, 200).unwrap();
    assert_eq!(part.len(), 200);
    assert!(plain.slot_memory(296, 8).is_none(), "overlap");
    assert!(plain.slot_memory(300, 100).is_some());
    assert!(plain.slot_memory(300, 104).is_none(), "past the end");
    assert!(plain.slot_memory(0, 0).is_none(), "empty");
    drop(part);
    assert!(plain.slot_memory(0, 400).is_some(), "free again");
    let private = UnifiedTensor::empty_unpooled(&ctx, &[100], DType::FP32);
    assert!(private.slot_memory(0, 400).is_none(), "private memory");
}

/// Work recorded under a hold may read a slot that a thread still fills: the
/// end of the hold waits for the thread.
#[test]
#[ignore = "needs a GPU"]
fn held_work_waits_for_the_slots_that_it_reads() {
    let _lock = gpu_lock::lock();
    let ctx = context();
    if !shares_memory(&ctx) {
        return;
    }
    let engine = ComputeEngine::new(&ctx);
    let encoding = ExpertEncoding::Q4 { group: 64 };
    let slots = ExpertSlots::with_encoding(&ctx, 3, HIDDEN, INTER, encoding).unwrap();
    let bytes = entry_bytes(&slots, 1);
    slots.write_slot_bytes(&ctx, 0, &bytes).unwrap();
    let x = input(&ctx);
    let weight = UnifiedTensor::new(&ctx, &[0.75], &[1]);
    let run = |slot: u32| {
        let out = UnifiedTensor::zeros(&ctx, &[1, HIDDEN]);
        engine
            .moe_experts(&ctx, &slots, &x, 0, &[slot], &weight, &out, false)
            .map(|()| out)
    };
    let want = read(&ctx, &run(0).unwrap());
    assert!(want.iter().any(|&bits| f32::from_bits(bits) != 0.0));

    for round in 0..20 {
        let slot = 1 + round % 2;
        slots
            .write_slot_bytes(&ctx, slot, &entry_bytes(&slots, 2 + round))
            .unwrap();
        ctx.synchronize();
        let mut memory = slots.slot_memory(slot).unwrap();
        assert!(run(slot as u32).is_err(), "nothing is held");
        let held = ctx.hold().unwrap();
        let submits = ctx.gpu_counters().submits;
        let out = run(slot as u32).unwrap();
        let filled = Arc::new(AtomicBool::new(false));
        let filler = std::thread::spawn({
            let (bytes, filled) = (bytes.clone(), Arc::clone(&filled));
            move || {
                std::thread::sleep(Duration::from_millis(5));
                memory.as_mut_slice().copy_from_slice(&bytes);
                filled.store(true, Ordering::Release);
            }
        });
        ctx.flush();
        assert_eq!(ctx.gpu_counters().submits, submits, "the work is held");
        drop(held);
        assert!(filled.load(Ordering::Acquire), "the hold ended too early");
        assert_eq!(read(&ctx, &out), want, "round {round}");
        filler.join().unwrap();
    }
}

/// An expert that arrives in a place while held work copies it to its slot
/// runs from there with the bits of an uploaded one.
#[test]
#[ignore = "needs a GPU"]
fn a_held_copy_brings_a_place_to_its_slot() {
    let _lock = gpu_lock::lock();
    let ctx = context();
    if !shares_memory(&ctx) {
        return;
    }
    let engine = ComputeEngine::new(&ctx);
    let encoding = ExpertEncoding::Q4 { group: 64 };
    let new = |slots| ExpertSlots::with_encoding(&ctx, slots, HIDDEN, INTER, encoding).unwrap();
    let (slots, places) = (new(3), new(2));
    let entries: Vec<Vec<u8>> = (0..3).map(|n| entry_bytes(&slots, n)).collect();
    for (slot, entry) in entries.iter().enumerate() {
        slots.write_slot_bytes(&ctx, slot, entry).unwrap();
    }
    let x = input(&ctx);
    let weight = UnifiedTensor::new(&ctx, &[1.0], &[1]);
    let run = |slot: u32| {
        let out = UnifiedTensor::zeros(&ctx, &[1, HIDDEN]);
        engine
            .moe_experts(&ctx, &slots, &x, 0, &[slot], &weight, &out, false)
            .unwrap();
        out
    };
    let before = [0, 1, 2].map(|slot| read(&ctx, &run(slot)));
    assert!(before[2] != before[0]);

    ctx.synchronize();
    let mut memory = places.slot_memory(1).unwrap();
    let copy = |slot, place| slots.copy_slot(&ctx, slot, (&places, place));
    assert!(copy(1, 1).is_err(), "nothing is held");
    let held = ctx.hold().unwrap();
    let old = run(1);
    copy(1, 1).unwrap();
    let new_one = run(1);
    memory.as_mut_slice().copy_from_slice(&entries[2]);
    drop(memory);
    drop(held);
    assert!(read(&ctx, &old) == before[1], "the copy ran too early");
    assert!(
        read(&ctx, &new_one) == before[2],
        "not the bits of the place"
    );
    assert!(read(&ctx, &run(0)) == before[0], "a neighbour");
    assert!(read(&ctx, &run(2)) == before[2], "a neighbour");

    assert!(copy(3, 0).is_err() && copy(0, 2).is_err(), "out of range");
    assert!(slots.copy_slot(&ctx, 0, (&slots, 1)).is_err(), "one buffer");
    ctx.synchronize();
    let lent = slots.slot_memory(0).unwrap();
    assert!(copy(0, 0).is_err(), "the host has the slot");
    drop(lent);
    copy(0, 0).unwrap();
}
