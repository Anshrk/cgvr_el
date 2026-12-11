# CGVR — Real-Time GPU SPH Dam-Break Simulation

A real-time, GPU-accelerated Smoothed Particle Hydrodynamics (SPH) fluid simulation written in
Rust, built for a university **CGVR** (Computer Graphics & VR) / **PAGP** (Parallel Architecture
& GPU Programming) combined coursework project.

The scenario is a dam-break / urban-flood simulation: a column of water particles collapses under
gravity, driven by a GPU compute pipeline, and rendered in real time.

## Context

The original project pitch (see [`context.md`](./context.md)) proposed a CUDA + DirectX12/Unity +
OpenXR pipeline targeting a 90 FPS VR headset demo with 60,000+ particles. That was adapted for
what's actually buildable and demoable on the development hardware (a MacBook with an Apple M2 —
no CUDA, no VR headset, no SteamVR/Quest-Link runtime on macOS) while keeping the project
legitimately satisfying both course components:

- **PAGP** → GPU compute shaders written in WGSL via [`wgpu`](https://wgpu.rs/), dispatched as
  genuinely parallel GPU kernels (the WGSL/wgpu analogue of CUDA kernels / HLSL compute shaders),
  running on Metal.
- **CGVR** → real-time 3D rendering: screen-space fluid rendering, a vorticity heatmap, an
  interactive settings panel, and user-placed obstacles. Stereoscopic/VR rendering is explicitly
  out of scope for this project (no headset available, and the simulation/rendering quality is the
  more substantial deliverable) — the course's proposal only requires demonstrating CGVR and PAGP
  *combined*, not a VR headset specifically, and the non-VR CGVR content here (real-time rendering,
  interaction, visualization) already satisfies that.

The full implementation plan — architecture, milestone sequence, and what's explicitly out of
scope — lives in this repo's development history / project plan and is summarized below.

## Status

| Milestone | What it is | Status |
|---|---|---|
| M0 | Window + wgpu/Metal surface setup | ✅ Done |
| M1 | Naive O(n²) SPH solver (density/pressure + force/integration), dam-break init, flat-shaded point-sprite debug rendering | ✅ Done |
| M2 | GPU uniform spatial hash grid + bitonic sort neighbor search (replaces the O(n²) walk at scale) | ✅ Done |
| M3 | Screen-space fluid rendering (depth splat → bilateral blur → reconstructed normals → shading) + background/ground plane | ✅ Done — confirmed looking better than the debug view |
| M5 | Barricade placement (mouse-ray) + collision | ✅ Done |
| M6 | Vorticity heatmap ✅, dynamic CFL timestep ✅, on-screen settings/profiling panel ✅ done; Fresnel/refraction shading polish still planned | 🚧 In progress |
| M7 | Movable debris: two-way fluid↔object coupling (GPU atomic force accumulation → CPU rigid-body integration), pre-placed small "urban flood scene" (trees, crates, houses) the flood visibly pushes/carries, flood-impact metric | ✅ Done — confirmed live: trees/crates get swept meters downstream while heavy houses stay anchored, water flowing around them |
| ~~M4~~ | ~~Desktop stereo camera (VR-sim)~~ | ❌ Dropped — out of scope (see Context) |

**Validated so far:** the SPH solver is physically stable (dam-break column collapses, hits the
floor, splashes, settles — no NaN/blowup over 60+ seconds of simulated time), and the grid-based
neighbor search (M2) produces matching physics to the naive baseline (M1) while being measurably
faster. Press **G** at runtime to toggle between the two neighbor-search strategies and see this
difference live, or press **B** to run a repeatable benchmark sweep (`run_benchmark` in
`src/app.rs`: a few particle-count presets, both strategies where naive is still practical,
GPU-synced timing via a blocking `device.poll`) that writes `benchmark_results.csv` — useful
directly for the PAGP report's performance-comparison section. A sample sweep on the development
machine (Apple M2):

| Particles | Grid | Naive | Speedup |
|---|---|---|---|
| 7,488 | 26.4 ms/step | 39.1 ms/step | ~1.5× |
| 19,404 | 35.0 ms/step | 234.6 ms/step | ~6.7× |
| 45,240 | 46.6 ms/step | *(skipped — impractically slow)* | — |

Naive is skipped at the largest preset since it scales as O(n²) and would take far too long per
frame to be worth waiting on; grid's near-flat scaling across this range is the whole point of M2.

The solver advances multiple fixed-`dt` substeps per rendered frame (adjustable at runtime with
`+`/`-`) so simulated time keeps pace with wall-clock time at a small, numerically stable
timestep, rather than crawling at `dt`-per-frame speed. It also includes a short-range cohesion
force (surface-tension-like attraction between nearby particles) — without it, SPH water behaves
like a spray of independent particles rather than sticking together into sheets/droplets.

Rendering defaults to the M1 debug view (flat-shaded billboard spheres); press **F** to switch to
the M3 screen-space fluid rendering pipeline (depth splat → bilateral blur → reconstructed normals
→ shading), confirmed to visually read as water rather than loose particles.

Barricades (M5) can be placed at runtime with a right-click: a ray is cast from the camera through
the cursor, intersected with the domain floor, and a fixed-size box obstacle is placed there — the
fluid collides with it (and with up to 7 other placed barricades) in the same compute pass as the
domain-wall collision.

## Running it

Requires a reasonably recent Rust toolchain (this project needs `rustc` ≥ 1.87 for the `wgpu`
version in use):

```sh
rustup update stable
cargo run
```

For a real performance test (not a debug build), use:

```sh
cargo run --release
```

### Controls

| Input | Action |
|---|---|
| Left-click + drag | Orbit the camera |
| Scroll wheel | Zoom in/out |
| Right-click | Place a barricade (ray-cast onto the floor at the cursor) — up to 8 at once, oldest replaced |
| `1` / `2` / `3` | Select Crate / Tree / House as the next debris kind to place |
| Middle-click / `E` | Place the selected debris kind (ray-cast onto the floor) — up to 16 at once, oldest replaced. Use `E` if your input device has no middle-click (e.g. a trackpad) |
| `G` | Cycle the neighbor-search strategy: naive O(n²) → bitonic-sort grid → counting-sort grid → counting-sort grid + particle reordering — watch the FPS change |
| `F` | Toggle rendering mode: M1 point-sprite debug view vs. M3 screen-space fluid rendering (SSFR) |
| `R` | Reset the simulation to its initial dam-break state and clear all barricades |
| `P` | Pause/resume the simulation (camera controls keep working while paused) |
| `C` | Reset the camera to its default orbit view |
| `+` / `-` | Speed up / slow down the simulation's time scale (substeps per rendered frame) |
| `Q` | Quit |
| `U` | Toggle the settings panel |
| `V` | Toggle the vorticity heatmap overlay (SSFR view only — press `F` first) |
| `D` | Toggle dynamic CFL timestep vs. fixed dt — watch `dt` in the log shrink during a fast splash |
| `B` | Run the four-way benchmark (blocks the UI until done), writes `benchmark_results.csv` and `benchmark_accuracy.csv` |

Movable debris (M7) spawns pre-placed in the dam-break's path as a small "urban flood" scene —
trees and crates scattered where the collapsing column will reach them, and a row of houses
further downstream. More can be dropped anywhere at runtime: pick a kind with `1`/`2`/`3` and
middle-click (or `E`, if you're on a trackpad with no middle-click) to place it
(`SphSim::place_debris` in `src/sim/mod.rs`, mirroring `place_barricade` — the user-placement
extension point the original M7 design left open).
The flood visibly pushes trees/crates downstream via a real two-way fluid↔object
coupling (not just one-way collision like barricades): the fluid's exact reaction impulse is
accumulated per-object on the GPU (fixed-point atomics, since WGSL has no `atomic<f32>`), read
back once per frame, and integrated into each object's own velocity/position on the CPU.
Houses share the exact same coupling code but are heavy enough (`mass = 5000`) that the impulse
barely moves them — they stay anchored while the flood flows around/through them, same as a real
flooded house, while still participating in collision. This per-frame readback is a real
(measured) performance cost — expect noticeably lower FPS than without it; see
`SphSim::update_debris_from_gpu` in `src/sim/mod.rs` for the non-blocking upgrade path if that
becomes a problem.

**Destruction vs. distance from the dam.** Every debris object tracks the hardest single-frame
force it's ever taken (`peak_force`, derived from the same fluid→object reaction impulse used for
movement — meaningful even for houses, which barely move) and its straight-line distance from the
dam wall at spawn time. Each kind has its own damaged/destroyed force thresholds
(`DebrisKind::force_thresholds` in `src/sim/debris.rs`), tuned empirically by logging real peak
forces during a dam-break run — notably, force scales with an object's contact area, not its mass,
so houses (bigger footprint) see forces in the same order of magnitude as a crate despite being
immobile, and need a correspondingly higher threshold to register as destroyed rather than just
damaged. The settings panel's **Flood Impact** section lists every object sorted nearest-to-dam
first, with its distance, peak force, and status (Intact/Damaged/Destroyed) — this is meant to read
as a gradient: objects closest to the dam take the hardest, earliest hits, while farther ones stay
intact longer (or altogether, depending on how far downstream the flood reaches), directly
answering the project's original framing of "how far does the damage reach."

The app logs particle count, frame time, and basic physics sanity stats (min/max height, max
speed, max density, NaN count) to stderr roughly once a second, plus densely for the first ~30
frames at startup (useful for spotting instability early).

### Settings panel

An on-screen panel (toggle with `U`) mirrors all of the above as live readouts, lists every
keybind, and exposes the dam-break scenario as editable sliders:

- **Particle spacing** — smaller spacing means more, denser particles.
- **Dam width / height fraction** — how much of the domain the initial water column fills.

Click **Rebuild simulation** to apply changes — this reconstructs the whole GPU particle buffer
set (particle count changes need fresh buffer sizes, not just a parameter tweak), clearing any
placed barricades in the process.

## Project layout

```
src/
  main.rs          — winit event loop entry point
  app.rs           — window/input/frame-orchestration glue
  gpu.rs           — wgpu instance/adapter/device/surface setup
  camera.rs        — orbit camera + billboard camera uniform
  sim/             — SPH solver: particle buffers, compute pipelines (naive + grid), dam-break init
    barricade.rs   — user-placed static obstacles (one-way collision)
    debris.rs      — movable debris (two-way fluid coupling); user-placeable at runtime via
                     `SphSim::place_debris` (mirrors `place_barricade`) and `1`/`2`/`3` + middle-click
  render/
    background.rs  — ground plane + boundary wall geometry (opaque pass)
    point_sprite.rs— M1 debug view: flat-shaded billboard spheres
    ssfr/          — M3 screen-space fluid rendering: depth_splat, bilateral_blur, normals, shading
  shaders/         — all WGSL compute + render shaders
```

Each neighbor-search strategy (naive vs. grid) has its own WGSL shader pair
(`density_pressure.wgsl` / `forces_integrate.wgsl` vs. `density_pressure_grid.wgsl` /
`forces_integrate_grid.wgsl`) implementing identical SPH physics — they only differ in how
neighbors are found, which is what makes the M1-vs-M2 performance comparison meaningful.

The `Particle` struct (`sim/particle.rs`) has a compile-time assertion that it's exactly 48
bytes — WGSL's implicit struct padding rules (every `vec3<f32>` aligns to 16 bytes, even as a
struct's last field) don't always match Rust's natural layout, and a silent mismatch there
corrupts every particle read on the GPU side. If you change that struct's fields, update the
matching WGSL `struct Particle` in every shader that uses it and re-check the byte layout by hand.

## Why Rust + wgpu instead of CUDA/C++

Rust+CUDA tooling is immature and painful; `wgpu`'s WGSL compute shaders are the idiomatic way to
get real parallel GPU compute in Rust, and they run natively on Metal (this machine's GPU backend)
as well as Vulkan/DX12 elsewhere — without requiring an NVIDIA GPU. The compute-dispatch structure
(hash → sort → cell-table → neighbor pass) mirrors the classic CUDA reference architecture
(Green, 2010, *Particle Simulation using CUDA*), just expressed in WGSL.

## References

- Müller, Charypar, Gross (2003) — *Particle-based fluid simulation for interactive applications*
- Green (2010) — *Particle Simulation using CUDA* (NVIDIA whitepaper) — the hash/sort/cell-table
  neighbor-search architecture this project's M2 is based on
- van der Laan, Green, Sainz (2009) — *Screen space fluid rendering with curvature flow* — the
  basis for the M3 rendering pipeline

## Four-way neighbor-search comparison

`src/bench.rs` compares four strategies (identical physics, different neighbor search):
naive, bitonic-sort grid, counting-sort grid, and counting-sort grid + particle reordering.
Run it headless with:

```sh
cargo run --release -- --bench
```

It writes `benchmark_results.csv` (step time, build time, memory per method and particle count)
and `benchmark_accuracy.csv` (agreement with the naive baseline). Both the timing and accuracy
studies pool three independently seeded repetitions (not just one run) for real run-to-run
statistics, not only step-to-step noise. The LaTeX paper in `paper/` reports these results
(`cd paper && latexmk -pdf paper.tex`).

`scripts/run_bench_linux.sh` sets up and runs this same benchmark on a fresh Linux machine (checks
for a working Vulkan driver first, installs Rust if needed, clones the repo, builds, runs
`--bench`, and tells you exactly what to send back). It's unmodified from what runs on
macOS — `wgpu`'s `Backends::PRIMARY` picks Vulkan on Linux, Metal here, automatically.

The paper now reports results from two devices: the primary Apple M2, and a cross-check run on an
NVIDIA RTX 3050 Laptop GPU (Vulkan, Arch Linux) via that script — raw CSVs in
`benchmark_results_rtx3050_arch.csv` / `benchmark_accuracy_rtx3050_arch.csv` (the unsuffixed
`benchmark_accuracy.csv` is the M2 run). That second run is also what caught a real shader bug
(`forces_integrate*.wgsl` built its output `Particle` as a local variable of the same struct type
used in a storage buffer — invalid SPIR-V layout under strict Vulkan validation, invisible on
Metal, which doesn't validate this) that never showed up testing on Metal alone.
