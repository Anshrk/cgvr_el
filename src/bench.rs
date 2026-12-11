//! Repeatable four-way neighbor-search comparison (naive / bitonic grid /
//! counting grid / counting grid + reordering).
//!
//! Three measurements, all from fresh, identically seeded `SphSim` instances:
//!
//! 1. **Timing sweep** — per-step wall time (blocking poll after every
//!    submit, so GPU time is included) over several particle counts, with the
//!    mean/std/median across timed steps, plus the *build-only* time (the
//!    neighbor-structure passes without density/force) so the cost can be
//!    split into build vs. physics. One "step" = one rendered frame's worth
//!    of simulation = `substeps_per_frame` (8) substeps.
//! 2. **Memory** — logical auxiliary bytes each strategy needs.
//! 3. **Accuracy** — each strategy is run from the same initial state and
//!    compared with the naive baseline on aggregate flow statistics (and RMS
//!    per-particle position difference where particle order is preserved).
//!
//! Writes `benchmark_results.csv` and `benchmark_accuracy.csv` to the cwd.
//! Run headless with `cargo run --release -- --bench`, or press `B` in the app.

use std::time::Instant;

use crate::sim::particle::{DamBreakConfig, Particle};
use crate::sim::{NeighborSearch, SphSim};

const TIMING_SPACINGS: &[f32] = &[0.20, 0.16, 0.12, 0.10, 0.09, 0.07];
/// Naive is O(n^2): only run it where a step stays under a second or so.
const NAIVE_MIN_SPACING: f32 = 0.10;
const WARMUP_STEPS: u32 = 5;
const TIMED_STEPS: u32 = 40;

const ACCURACY_SPACINGS: &[f32] = &[0.16, 0.12];
const ACCURACY_CHECKPOINTS: &[u32] = &[25, 50, 100];

/// Independent repetitions with different initial-jitter seeds, pooled into
/// the reported mean/std. A single seed only captures within-run step-to-
/// step noise, not whether a different initial condition would move the
/// numbers — this is what turns "40 timed steps from one run" into real
/// run-to-run statistical evidence.
const SEEDS: &[u64] = &[42, 43, 44];

struct Stats {
    mean: f64,
    std: f64,
    median: f64,
}

fn stats(samples: &mut [f64]) -> Stats {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0).max(1.0);
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Stats { mean, std: var.sqrt(), median: samples[samples.len() / 2] }
}

fn submit_and_wait(device: &wgpu::Device, queue: &wgpu::Queue, encoder: wgpu::CommandEncoder) {
    queue.submit(Some(encoder.finish()));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll failed");
}

fn step_once(sim: &mut SphSim, device: &wgpu::Device, queue: &wgpu::Queue) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    sim.step(queue, &mut encoder);
    submit_and_wait(device, queue, encoder);
}

fn timing_sweep(device: &wgpu::Device, queue: &wgpu::Queue, base: DamBreakConfig) {
    let mut csv = String::from(
        "spacing,particle_count,grid_cells,strategy,n_seeds,n_samples,mean_step_ms,std_step_ms,\
         median_step_ms,mean_build_ms,std_build_ms,aux_memory_bytes\n",
    );
    for &spacing in TIMING_SPACINGS {
        for strategy in NeighborSearch::ALL {
            if strategy == NeighborSearch::Naive && spacing < NAIVE_MIN_SPACING {
                continue;
            }
            let mut step_ms = Vec::new();
            let mut build_ms = Vec::new();
            let (mut particle_count, mut grid_cells, mut aux_bytes) = (0u32, 0u32, 0u64);

            for &seed in SEEDS {
                let mut sim = SphSim::new(device, DamBreakConfig { spacing, seed, ..base });
                sim.set_strategy(strategy);
                particle_count = sim.particle_count();
                grid_cells = sim.grid_cell_count();
                aux_bytes = sim.neighbor_structure_bytes();

                for _ in 0..WARMUP_STEPS {
                    step_once(&mut sim, device, queue);
                }
                for _ in 0..TIMED_STEPS {
                    let t = Instant::now();
                    step_once(&mut sim, device, queue);
                    step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                if strategy != NeighborSearch::Naive {
                    for _ in 0..TIMED_STEPS {
                        let mut encoder = device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                        let t = Instant::now();
                        sim.encode_build_only(&mut encoder);
                        submit_and_wait(device, queue, encoder);
                        build_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                    }
                } else {
                    build_ms.push(0.0);
                }
            }

            let s = stats(&mut step_ms);
            let b = stats(&mut build_ms);
            eprintln!(
                "[bench] s={spacing:.2} n={:>6} {:<17} step {:>8.3} +- {:>6.3} ms (N={}, {} seeds)  build {:>7.3} ms",
                particle_count,
                strategy.label(),
                s.mean,
                s.std,
                step_ms.len(),
                SEEDS.len(),
                b.mean
            );
            csv.push_str(&format!(
                "{spacing},{particle_count},{grid_cells},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{aux_bytes}\n",
                strategy.label(),
                SEEDS.len(),
                step_ms.len(),
                s.mean,
                s.std,
                s.median,
                b.mean,
                b.std,
            ));
        }
    }
    std::fs::write("benchmark_results.csv", csv).expect("write benchmark_results.csv");
    eprintln!("[bench] wrote benchmark_results.csv");
}

struct Aggregate {
    mean_x: f64,
    mean_y: f64,
    p95_x: f64,
    ke: f64,
    mean_density: f64,
    max_density: f64,
    nan: usize,
}

fn aggregate(ps: &[Particle]) -> Aggregate {
    let n = ps.len() as f64;
    let mut xs: Vec<f64> = ps.iter().map(|p| p.position[0] as f64).collect();
    let nan = ps
        .iter()
        .filter(|p| !p.position.iter().chain(p.velocity.iter()).all(|v| v.is_finite()))
        .count();
    let mean_x = xs.iter().sum::<f64>() / n;
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Aggregate {
        mean_x,
        mean_y: ps.iter().map(|p| p.position[1] as f64).sum::<f64>() / n,
        p95_x: xs[(xs.len() as f64 * 0.95) as usize],
        ke: ps
            .iter()
            .map(|p| {
                0.5 * p.velocity.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
            })
            .sum::<f64>()
            / n,
        mean_density: ps.iter().map(|p| p.density as f64).sum::<f64>() / n,
        max_density: ps.iter().map(|p| p.density as f64).fold(0.0, f64::max),
        nan,
    }
}

fn rms_position_diff(a: &[Particle], b: &[Particle]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| {
            (0..3).map(|k| ((p.position[k] - q.position[k]) as f64).powi(2)).sum::<f64>()
        })
        .sum();
    (sum / a.len() as f64).sqrt()
}

fn accuracy_study(device: &wgpu::Device, queue: &wgpu::Queue, base: DamBreakConfig) {
    let mut csv = String::from(
        "seed,spacing,strategy,step,sim_time_s,mean_x,mean_y,p95_x,kinetic_energy_per_particle,\
         mean_density,max_density,nan_count,rms_pos_diff_vs_naive\n",
    );
    // RMS-vs-naive at the final checkpoint, per seed, for the cross-seed
    // summary printed after the sweep (does the divergence found on one
    // seed generalize to different initial conditions?).
    let mut final_rms: Vec<(u64, f32, &str, f64)> = Vec::new();

    for &seed in SEEDS {
        for &spacing in ACCURACY_SPACINGS {
            let mut reference: Vec<Vec<Particle>> = Vec::new();
            for strategy in NeighborSearch::ALL {
                let mut sim = SphSim::new(device, DamBreakConfig { spacing, seed, ..base });
                sim.set_strategy(strategy);
                let mut done = 0;
                for (ci, &cp) in ACCURACY_CHECKPOINTS.iter().enumerate() {
                    while done < cp {
                        step_once(&mut sim, device, queue);
                        done += 1;
                    }
                    let ps = sim.read_particles(device, queue);
                    let agg = aggregate(&ps);
                    let preserves_order = strategy != NeighborSearch::CountingReordered;
                    let rms = if strategy == NeighborSearch::Naive {
                        reference.push(ps);
                        Some(0.0)
                    } else if preserves_order {
                        Some(rms_position_diff(&ps, &reference[ci]))
                    } else {
                        None
                    };
                    let sim_time = cp as f64 * 8.0 * 0.001;
                    eprintln!(
                        "[bench] accuracy seed={seed} s={spacing:.2} {:<17} step {cp:>3}: mean_x {:.4} \
                         mean_y {:.4} p95_x {:.4} KE {:.4} rho {:.1} nan {}",
                        strategy.label(),
                        agg.mean_x,
                        agg.mean_y,
                        agg.p95_x,
                        agg.ke,
                        agg.mean_density,
                        agg.nan
                    );
                    csv.push_str(&format!(
                        "{seed},{spacing},{},{cp},{sim_time:.3},{:.5},{:.5},{:.5},{:.5},{:.3},{:.3},{},{}\n",
                        strategy.label(),
                        agg.mean_x,
                        agg.mean_y,
                        agg.p95_x,
                        agg.ke,
                        agg.mean_density,
                        agg.max_density,
                        agg.nan,
                        rms.map(|r| format!("{r:.6}")).unwrap_or_else(|| "NA".into())
                    ));
                    if cp == *ACCURACY_CHECKPOINTS.last().unwrap() {
                        if let Some(r) = rms {
                            final_rms.push((seed, spacing, strategy.label(), r));
                        }
                    }
                }
            }
        }
    }
    std::fs::write("benchmark_accuracy.csv", csv).expect("write benchmark_accuracy.csv");
    eprintln!("[bench] wrote benchmark_accuracy.csv");

    eprintln!("[bench] final-checkpoint RMS-vs-naive across seeds:");
    for &spacing in ACCURACY_SPACINGS {
        for strategy in [NeighborSearch::BitonicGrid, NeighborSearch::CountingGrid] {
            let mut vals: Vec<f64> = final_rms
                .iter()
                .filter(|&&(_, s, name, _)| s == spacing && name == strategy.label())
                .map(|&(_, _, _, r)| r)
                .collect();
            if vals.is_empty() {
                continue;
            }
            let st = stats(&mut vals);
            eprintln!(
                "[bench]   s={spacing:.2} {:<17} RMS {:.4} +- {:.4} across {} seeds",
                strategy.label(),
                st.mean,
                st.std,
                vals.len()
            );
        }
    }
}

/// Runs the full comparison. Uses its own `SphSim` instances, so it does not
/// touch a running app's simulation.
pub fn run(device: &wgpu::Device, queue: &wgpu::Queue, base: DamBreakConfig) {
    eprintln!("[bench] starting four-way neighbor-search comparison...");
    accuracy_study(device, queue, base);
    timing_sweep(device, queue, base);
    eprintln!("[bench] done");
}

/// Headless entry point (`cargo run --release -- --bench`): no window.
pub fn run_headless() {
    let (device, queue, name) = pollster::block_on(async {
        // PRIMARY picks whichever native backend the host actually has
        // (Metal on macOS, Vulkan on Linux/Windows with NVIDIA/AMD, DX12 on
        // Windows) instead of hardcoding Metal, so this same binary runs
        // headless on a cloud Linux GPU box (e.g. Kaggle's NVIDIA T4/P100)
        // as well as this development Mac.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .expect("no GPU adapter");
        let name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("cgvr-bench-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::default(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("no device");
        (device, queue, name)
    });
    eprintln!("[bench] adapter: {name}");
    run(&device, &queue, DamBreakConfig::default());
}
