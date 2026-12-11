pub mod barricade;
pub mod debris;
pub mod grid;
pub mod params;
pub mod particle;

use wgpu::util::DeviceExt;

use barricade::{Barricade, BarricadeListParams, MAX_BARRICADES};
use debris::{DebrisListParams, DebrisState, MAX_DEBRIS};
use grid::{bitonic_stage_pairs, BitonicParams, GridInfo, GridParams};
use params::SimParams;
use particle::{init_dam_break, DamBreakConfig, Particle};

const WORKGROUP_SIZE: u32 = 64;
const DEFAULT_SUBSTEPS_PER_FRAME: u32 = 8;

// M6: dynamic CFL timestep, dt = clamp(CFL_NUMBER * h / max_speed, DT_MIN, DT_MAX).
// Updated on the existing periodic debug-stats readback cadence (~once/sec,
// or densely for the first ~30 frames — see App), not a per-frame GPU
// reduction: this sim's real stability limit is the SPH pressure stiffness
// term, not pure velocity advection, so a coarser update is enough to show
// dt actually shrink during a fast splash without adding a whole new GPU
// reduction + non-blocking-readback pipeline for a mostly-cosmetic gain.
// DT_MAX matches the fixed dt already validated stable at this stiffness.
const CFL_NUMBER: f32 = 0.02;
const DT_MIN: f32 = 0.0002;
const DT_MAX: f32 = 0.001;

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Pipeline with pipeline-overridable constants (WGSL `override`).
fn make_pipeline_with_constants(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
        cache: None,
    })
}

/// The four interchangeable neighbor-search strategies compared in the paper.
/// All four evaluate identical SPH physics; they differ only in how each
/// particle finds the neighbors within one smoothing radius.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NeighborSearch {
    /// M1: every particle loops over all n particles, O(n^2).
    Naive,
    /// M2: uniform grid (cell = h), cell keys sorted with a bitonic network.
    BitonicGrid,
    /// M3: uniform grid built with an atomic histogram + prefix scan + scatter
    /// (counting sort), no comparison sort.
    CountingGrid,
    /// M4: M3 plus a pass that physically reorders the particle array into
    /// cell order, so neighbor loops read contiguous memory with no indirection.
    CountingReordered,
}

impl NeighborSearch {
    pub const ALL: [NeighborSearch; 4] = [
        NeighborSearch::Naive,
        NeighborSearch::BitonicGrid,
        NeighborSearch::CountingGrid,
        NeighborSearch::CountingReordered,
    ];

    pub fn label(self) -> &'static str {
        match self {
            NeighborSearch::Naive => "naive",
            NeighborSearch::BitonicGrid => "bitonic",
            NeighborSearch::CountingGrid => "counting",
            NeighborSearch::CountingReordered => "counting_reorder",
        }
    }

    pub fn next(self) -> Self {
        match self {
            NeighborSearch::Naive => NeighborSearch::BitonicGrid,
            NeighborSearch::BitonicGrid => NeighborSearch::CountingGrid,
            NeighborSearch::CountingGrid => NeighborSearch::CountingReordered,
            NeighborSearch::CountingReordered => NeighborSearch::Naive,
        }
    }
}

/// Owns the SPH particle buffers (ping-ponged) and both neighbor-search
/// pipelines, and drives one simulation step per frame.
///
/// Two interchangeable neighbor-search strategies share the same density and
/// force/integration *physics* (each has a naive and a grid-accelerated
/// shader variant): M1's naive O(n^2) walk, kept around so particle-count
/// vs. frame-time can be profiled against M2's GPU uniform hash grid +
/// bitonic sort + cell table. `toggle_neighbor_search` swaps between them at
/// runtime for that comparison; the grid path is the default since it's what
/// lets particle count scale up.
pub struct SphSim {
    pub params: SimParams,
    params_buffer: wgpu::Buffer,
    strategy: NeighborSearch,
    dam_config: DamBreakConfig,
    substeps_per_frame: u32,
    adaptive_dt: bool,
    /// Total simulated time elapsed (sum of every substep's `dt`), not
    /// wall-clock time — used by the settings panel's destruction-over-time
    /// graph so its X axis tracks the sim, not real seconds (which drift
    /// relative to it whenever substeps-per-frame or dt changes).
    sim_time: f32,

    buffer_a: wgpu::Buffer,
    buffer_b: wgpu::Buffer,
    current_is_a: bool,

    // --- M5: user-placed barricades ---
    barricades: Vec<Barricade>,
    barricade_buffer: wgpu::Buffer,
    barricade_count_buffer: wgpu::Buffer,

    // --- movable debris (two-way fluid coupling) ---
    debris: Vec<DebrisState>,
    debris_buffer: wgpu::Buffer,
    debris_count_buffer: wgpu::Buffer,
    debris_force_accum_buffer: wgpu::Buffer,
    debris_force_staging_buffer: wgpu::Buffer,

    // --- M1: naive O(n^2) neighbor search ---
    density_pipeline: wgpu::ComputePipeline,
    integrate_pipeline: wgpu::ComputePipeline,
    density_bind_group_a: wgpu::BindGroup,
    density_bind_group_b: wgpu::BindGroup,
    integrate_bind_group_a_to_b: wgpu::BindGroup,
    integrate_bind_group_b_to_a: wgpu::BindGroup,

    // --- M2: GPU uniform hash grid + bitonic sort ---
    grid_info: GridInfo,
    hash_assign_pipeline: wgpu::ComputePipeline,
    bitonic_pipeline: wgpu::ComputePipeline,
    cell_bounds_clear_pipeline: wgpu::ComputePipeline,
    cell_bounds_pipeline: wgpu::ComputePipeline,
    density_grid_pipeline: wgpu::ComputePipeline,
    integrate_grid_pipeline: wgpu::ComputePipeline,

    hash_assign_bind_group_a: wgpu::BindGroup,
    hash_assign_bind_group_b: wgpu::BindGroup,
    bitonic_bind_groups: Vec<wgpu::BindGroup>,
    cell_bounds_bind_group: wgpu::BindGroup,
    density_grid_bind_group_a: wgpu::BindGroup,
    density_grid_bind_group_b: wgpu::BindGroup,
    integrate_grid_bind_group_a_to_b: wgpu::BindGroup,
    integrate_grid_bind_group_b_to_a: wgpu::BindGroup,
    grid_data_bind_group: wgpu::BindGroup,

    // --- M3: counting-sort grid build ---
    counting_clear_pipeline: wgpu::ComputePipeline,
    counting_count_pipeline: wgpu::ComputePipeline,
    counting_scan_blocks_pipeline: wgpu::ComputePipeline,
    counting_scan_sums_pipeline: wgpu::ComputePipeline,
    counting_scan_write_pipeline: wgpu::ComputePipeline,
    counting_scatter_pipeline: wgpu::ComputePipeline,
    counting_bind_group_a: wgpu::BindGroup,
    counting_bind_group_b: wgpu::BindGroup,
    counting_scan_blocks: u32,

    // --- M4: particle-data reordering ---
    reorder_pipeline: wgpu::ComputePipeline,
    reorder_bind_group_a: wgpu::BindGroup,
    reorder_bind_group_b: wgpu::BindGroup,
    density_reordered_pipeline: wgpu::ComputePipeline,
    integrate_reordered_pipeline: wgpu::ComputePipeline,
    density_sorted_bind_group: wgpu::BindGroup,
    integrate_sorted_to_a: wgpu::BindGroup,
    integrate_sorted_to_b: wgpu::BindGroup,

    // Kept alive: bitonic_bind_groups borrow these via as_entire_binding at
    // creation time, but the buffers themselves must outlive the bind groups.
    _bitonic_stage_buffers: Vec<wgpu::Buffer>,
}

impl SphSim {
    pub fn new(device: &wgpu::Device, dam_config: DamBreakConfig) -> Self {
        let mut params = SimParams::new_dam_break(0, dam_config.spacing);
        let particles = init_dam_break(&mut params, &dam_config);
        let particle_count = params.particle_count;

        let grid_info = GridInfo::new(
            params.domain_min,
            params.domain_max,
            params.smoothing_radius,
            particle_count,
        );

        // ---------- particle buffers (shared by both neighbor-search paths) ----------
        let buffer_size =
            (particles.len() * std::mem::size_of::<Particle>()) as wgpu::BufferAddress;
        let buffer_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles-a"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        let buffer_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles-b"),
            size: buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim-params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // ==================== M5: barricades (shared by both integrate paths) ====================
        let barricade_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("barricades"),
            size: (MAX_BARRICADES * std::mem::size_of::<Barricade>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let barricade_count_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("barricade-count"),
            contents: bytemuck::bytes_of(&BarricadeListParams { count: 0, _pad: [0; 3] }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // ==================== movable debris (two-way fluid coupling) ====================
        // Pre-placed for now (fixed scripted spawn layout); kept modular enough
        // (same buffer/upload shape as barricades) to extend to user placement
        // later without restructuring.
        let debris: Vec<DebrisState> = debris::spawn_layout(params.domain_min, params.domain_max);
        let debris_buffer = {
            // Fixed-capacity buffer (MAX_DEBRIS slots), initialized from
            // however many were actually spawned; the shader only reads the
            // first `debris_list.count` of them.
            let mut gpu_debris: Vec<debris::Debris> = debris.iter().map(|d| d.gpu).collect();
            gpu_debris.resize(MAX_DEBRIS, bytemuck::Zeroable::zeroed());
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("debris"),
                contents: bytemuck::cast_slice(&gpu_debris),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let debris_count_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("debris-count"),
            contents: bytemuck::bytes_of(&DebrisListParams { count: debris.len() as u32, _pad: [0; 3] }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        // Fixed-point i32 per (debris, axis) — atomicAdd target in the integrate
        // shaders. Cleared to zero every frame before the substep loop, read
        // back (via the staging buffer below) after it, in the same encoder.
        let debris_force_accum_size = (MAX_DEBRIS * 3 * std::mem::size_of::<i32>()) as wgpu::BufferAddress;
        let debris_force_accum_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debris-force-accum"),
            size: debris_force_accum_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let debris_force_staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debris-force-staging"),
            size: debris_force_accum_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ==================== M1: naive O(n^2) ====================
        let density_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("density_pressure"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/density_pressure.wgsl").into(),
            ),
        });
        let integrate_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("forces_integrate"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/forces_integrate.wgsl").into(),
            ),
        });

        let density_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("density-bgl"),
            entries: &[uniform_entry(0), storage_entry(1, false)],
        });
        let integrate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("integrate-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
                storage_entry(4, true),
                uniform_entry(5),
                storage_entry(6, true),
                storage_entry(7, false), // debris_force_accum: atomicAdd target, needs read_write
            ],
        });

        let density_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("density-pipeline-layout"),
                bind_group_layouts: &[Some(&density_bgl)],
                immediate_size: 0,
            });
        let integrate_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("integrate-pipeline-layout"),
                bind_group_layouts: &[Some(&integrate_bgl)],
                immediate_size: 0,
            });

        let density_pipeline = make_pipeline(
            device,
            "density-pipeline",
            &density_pipeline_layout,
            &density_shader,
            "main",
        );
        let integrate_pipeline = make_pipeline(
            device,
            "integrate-pipeline",
            &integrate_pipeline_layout,
            &integrate_shader,
            "main",
        );

        let density_bind_group_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("density-bg-a"),
            layout: &density_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_a.as_entire_binding() },
            ],
        });
        let density_bind_group_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("density-bg-b"),
            layout: &density_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_b.as_entire_binding() },
            ],
        });

        let integrate_bind_group_a_to_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("integrate-bg-a-to-b"),
            layout: &integrate_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buffer_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: barricade_count_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: barricade_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: debris_count_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: debris_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: debris_force_accum_buffer.as_entire_binding() },
            ],
        });
        let integrate_bind_group_b_to_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("integrate-bg-b-to-a"),
            layout: &integrate_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buffer_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: barricade_count_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: barricade_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: debris_count_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: debris_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: debris_force_accum_buffer.as_entire_binding() },
            ],
        });

        // ==================== M2: GPU uniform hash grid + bitonic sort ====================
        let grid_params = GridParams {
            cell_size: grid_info.cell_size,
            particle_count,
            padded_count: grid_info.padded_particle_count,
            total_cells: grid_info.total_cells,
            domain_min: params.domain_min,
            _pad0: 0.0,
            grid_dim: grid_info.dims,
            _pad1: 0,
        };
        let grid_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grid-params"),
            contents: bytemuck::bytes_of(&grid_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let padded_count = grid_info.padded_particle_count;
        let cell_keys_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell-keys"),
            size: (padded_count as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let particle_indices_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle-indices"),
            size: (padded_count as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let cell_start_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell-start"),
            size: (grid_info.total_cells as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let cell_end_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell-end"),
            size: (grid_info.total_cells as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // --- hash_assign ---
        let hash_assign_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hash_assign"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/hash_assign.wgsl").into()),
        });
        let hash_assign_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hash-assign-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        });
        let hash_assign_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hash-assign-layout"),
            bind_group_layouts: &[Some(&hash_assign_bgl)],
            immediate_size: 0,
        });
        let hash_assign_pipeline = make_pipeline(
            device,
            "hash-assign-pipeline",
            &hash_assign_layout,
            &hash_assign_shader,
            "main",
        );
        let hash_assign_bind_group_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hash-assign-bg-a"),
            layout: &hash_assign_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: grid_params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cell_keys_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: particle_indices_buffer.as_entire_binding() },
            ],
        });
        let hash_assign_bind_group_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hash-assign-bg-b"),
            layout: &hash_assign_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: grid_params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cell_keys_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: particle_indices_buffer.as_entire_binding() },
            ],
        });

        // --- bitonic sort: one bind group per static (k, j) stage ---
        let bitonic_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bitonic_sort"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/bitonic_sort.wgsl").into()),
        });
        let bitonic_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bitonic-bgl"),
            entries: &[uniform_entry(0), storage_entry(1, false), storage_entry(2, false)],
        });
        let bitonic_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bitonic-layout"),
            bind_group_layouts: &[Some(&bitonic_bgl)],
            immediate_size: 0,
        });
        let bitonic_pipeline = make_pipeline(
            device,
            "bitonic-pipeline",
            &bitonic_layout,
            &bitonic_shader,
            "main",
        );

        let stage_pairs = bitonic_stage_pairs(padded_count);
        let mut bitonic_stage_buffers = Vec::with_capacity(stage_pairs.len());
        let mut bitonic_bind_groups = Vec::with_capacity(stage_pairs.len());
        for (k, j) in &stage_pairs {
            let stage_params = BitonicParams { k: *k, j: *j, n: padded_count, _pad: 0 };
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bitonic-stage-params"),
                contents: bytemuck::bytes_of(&stage_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bitonic-stage-bg"),
                layout: &bitonic_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cell_keys_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: particle_indices_buffer.as_entire_binding() },
                ],
            });
            bitonic_stage_buffers.push(buf);
            bitonic_bind_groups.push(bg);
        }

        // --- cell_bounds (clear + bounds entry points share one bind group layout) ---
        let cell_bounds_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cell_bounds"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/cell_bounds.wgsl").into()),
        });
        let cell_bounds_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cell-bounds-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        });
        let cell_bounds_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cell-bounds-layout"),
            bind_group_layouts: &[Some(&cell_bounds_bgl)],
            immediate_size: 0,
        });
        let cell_bounds_clear_pipeline = make_pipeline(
            device,
            "cell-bounds-clear-pipeline",
            &cell_bounds_layout,
            &cell_bounds_shader,
            "clear_main",
        );
        let cell_bounds_pipeline = make_pipeline(
            device,
            "cell-bounds-pipeline",
            &cell_bounds_layout,
            &cell_bounds_shader,
            "bounds_main",
        );
        let cell_bounds_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cell-bounds-bg"),
            layout: &cell_bounds_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: grid_params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cell_keys_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cell_start_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cell_end_buffer.as_entire_binding() },
            ],
        });

        // --- grid-accelerated density/pressure + force/integrate ---
        let density_grid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("density_pressure_grid"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/density_pressure_grid.wgsl").into(),
            ),
        });
        let integrate_grid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("forces_integrate_grid"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/forces_integrate_grid.wgsl").into(),
            ),
        });

        // group1 (grid neighbor data) is shared, by the same BindGroupLayout
        // object, between the density_grid and integrate_grid pipelines.
        let grid_data_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grid-data-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
            ],
        });
        let grid_data_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grid-data-bg"),
            layout: &grid_data_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: grid_params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particle_indices_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cell_start_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cell_end_buffer.as_entire_binding() },
            ],
        });

        let density_grid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("density-grid-layout"),
            bind_group_layouts: &[Some(&density_bgl), Some(&grid_data_bgl)],
            immediate_size: 0,
        });
        let integrate_grid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("integrate-grid-layout"),
            bind_group_layouts: &[Some(&integrate_bgl), Some(&grid_data_bgl)],
            immediate_size: 0,
        });

        let density_grid_pipeline = make_pipeline(
            device,
            "density-grid-pipeline",
            &density_grid_layout,
            &density_grid_shader,
            "main",
        );
        let integrate_grid_pipeline = make_pipeline(
            device,
            "integrate-grid-pipeline",
            &integrate_grid_layout,
            &integrate_grid_shader,
            "main",
        );

        // ==================== M3: counting-sort grid build ====================
        let cell_rank_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell-rank"),
            size: (particle_count.max(1) as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counts_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell-counts"),
            size: (grid_info.total_cells as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counting_scan_blocks = grid_info.total_cells.div_ceil(256);
        let block_sums_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("block-sums"),
            size: (counting_scan_blocks.max(1) as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counting_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("counting_sort"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/counting_sort.wgsl").into()),
        });
        let counting_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("counting-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });
        let counting_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("counting-layout"),
            bind_group_layouts: &[Some(&counting_bgl)],
            immediate_size: 0,
        });
        let counting_pipe = |label: &str, entry: &str| {
            make_pipeline(device, label, &counting_layout, &counting_shader, entry)
        };
        let counting_clear_pipeline = counting_pipe("counting-clear", "clear_counts");
        let counting_count_pipeline = counting_pipe("counting-count", "count_cells");
        let counting_scan_blocks_pipeline = counting_pipe("counting-scan-blocks", "scan_blocks");
        let counting_scan_sums_pipeline = counting_pipe("counting-scan-sums", "scan_block_sums");
        let counting_scan_write_pipeline = counting_pipe("counting-scan-write", "scan_write");
        let counting_scatter_pipeline = counting_pipe("counting-scatter", "scatter");
        let make_counting_bg = |label: &str, particles: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &counting_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: grid_params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: particles.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cell_keys_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cell_rank_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: counts_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: block_sums_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: cell_start_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: cell_end_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: particle_indices_buffer.as_entire_binding() },
                ],
            })
        };
        let counting_bind_group_a = make_counting_bg("counting-bg-a", &buffer_a);
        let counting_bind_group_b = make_counting_bg("counting-bg-b", &buffer_b);

        // ==================== M4: particle-data reordering ====================
        let buffer_sorted = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles-sorted"),
            size: buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let reorder_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reorder"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/reorder.wgsl").into()),
        });
        let reorder_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reorder-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let reorder_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("reorder-layout"),
            bind_group_layouts: &[Some(&reorder_bgl)],
            immediate_size: 0,
        });
        let reorder_pipeline =
            make_pipeline(device, "reorder-pipeline", &reorder_layout, &reorder_shader, "main");
        let make_reorder_bg = |label: &str, src: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &reorder_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: grid_params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: particle_indices_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: buffer_sorted.as_entire_binding() },
                ],
            })
        };
        let reorder_bind_group_a = make_reorder_bg("reorder-bg-a", &buffer_a);
        let reorder_bind_group_b = make_reorder_bg("reorder-bg-b", &buffer_b);

        let reordered = [("REORDERED", 1.0f64)];
        let density_reordered_pipeline = make_pipeline_with_constants(
            device,
            "density-reordered-pipeline",
            &density_grid_layout,
            &density_grid_shader,
            "main",
            &reordered,
        );
        let integrate_reordered_pipeline = make_pipeline_with_constants(
            device,
            "integrate-reordered-pipeline",
            &integrate_grid_layout,
            &integrate_grid_shader,
            "main",
            &reordered,
        );
        let density_sorted_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("density-bg-sorted"),
            layout: &density_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffer_sorted.as_entire_binding() },
            ],
        });
        let make_integrate_sorted = |label: &str, dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &integrate_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buffer_sorted.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: barricade_count_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: barricade_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: debris_count_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: debris_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: debris_force_accum_buffer.as_entire_binding() },
                ],
            })
        };
        let integrate_sorted_to_a = make_integrate_sorted("integrate-bg-sorted-to-a", &buffer_a);
        let integrate_sorted_to_b = make_integrate_sorted("integrate-bg-sorted-to-b", &buffer_b);

        // density_grid / integrate_grid group0 reuses the exact same
        // per-buffer bind groups as the naive path (same bgl, same bindings).

        Self {
            params,
            params_buffer,
            strategy: NeighborSearch::BitonicGrid,
            dam_config,
            substeps_per_frame: DEFAULT_SUBSTEPS_PER_FRAME,
            adaptive_dt: true,
            sim_time: 0.0,

            buffer_a,
            buffer_b,
            current_is_a: true,

            barricades: Vec::new(),
            barricade_buffer,
            barricade_count_buffer,

            debris,
            debris_buffer,
            debris_count_buffer,
            debris_force_accum_buffer,
            debris_force_staging_buffer,

            density_pipeline,
            integrate_pipeline,
            density_bind_group_a: density_bind_group_a.clone(),
            density_bind_group_b: density_bind_group_b.clone(),
            integrate_bind_group_a_to_b: integrate_bind_group_a_to_b.clone(),
            integrate_bind_group_b_to_a: integrate_bind_group_b_to_a.clone(),

            grid_info,
            hash_assign_pipeline,
            bitonic_pipeline,
            cell_bounds_clear_pipeline,
            cell_bounds_pipeline,
            density_grid_pipeline,
            integrate_grid_pipeline,

            hash_assign_bind_group_a,
            hash_assign_bind_group_b,
            bitonic_bind_groups,
            cell_bounds_bind_group,
            density_grid_bind_group_a: density_bind_group_a,
            density_grid_bind_group_b: density_bind_group_b,
            integrate_grid_bind_group_a_to_b: integrate_bind_group_a_to_b,
            integrate_grid_bind_group_b_to_a: integrate_bind_group_b_to_a,
            grid_data_bind_group,

            counting_clear_pipeline,
            counting_count_pipeline,
            counting_scan_blocks_pipeline,
            counting_scan_sums_pipeline,
            counting_scan_write_pipeline,
            counting_scatter_pipeline,
            counting_bind_group_a,
            counting_bind_group_b,
            counting_scan_blocks,

            reorder_pipeline,
            reorder_bind_group_a,
            reorder_bind_group_b,
            density_reordered_pipeline,
            integrate_reordered_pipeline,
            density_sorted_bind_group,
            integrate_sorted_to_a,
            integrate_sorted_to_b,

            _bitonic_stage_buffers: bitonic_stage_buffers,
        }
    }

    pub fn particle_count(&self) -> u32 {
        self.params.particle_count
    }

    pub fn strategy(&self) -> NeighborSearch {
        self.strategy
    }

    pub fn set_strategy(&mut self, strategy: NeighborSearch) {
        self.strategy = strategy;
    }

    /// Cycles naive -> bitonic -> counting -> counting+reorder (the `G` key).
    pub fn toggle_neighbor_search(&mut self) {
        self.strategy = self.strategy.next();
    }

    /// Logical bytes of auxiliary storage the strategy needs beyond the two
    /// ping-pong particle buffers (what a tight implementation must hold;
    /// the allocated buffers are padded for the bitonic path).
    pub fn neighbor_structure_bytes(&self) -> u64 {
        let n = self.params.particle_count as u64;
        let cells = self.grid_info.total_cells as u64;
        let pad = self.grid_info.padded_particle_count as u64;
        let particle = std::mem::size_of::<Particle>() as u64;
        match self.strategy {
            NeighborSearch::Naive => 0,
            // keys + indices (padded) + start + end
            NeighborSearch::BitonicGrid => 4 * pad * 2 + 4 * cells * 2,
            // keys + rank + indices + counts + start + end + block sums
            NeighborSearch::CountingGrid => {
                4 * n * 3 + 4 * cells * 3 + 4 * self.counting_scan_blocks as u64
            }
            NeighborSearch::CountingReordered => {
                4 * n * 3 + 4 * cells * 3 + 4 * self.counting_scan_blocks as u64 + particle * n
            }
        }
    }

    pub fn grid_cell_count(&self) -> u32 {
        self.grid_info.total_cells
    }

    pub fn dam_config(&self) -> DamBreakConfig {
        self.dam_config
    }

    pub fn barricades(&self) -> &[Barricade] {
        &self.barricades
    }

    pub fn debris(&self) -> &[DebrisState] {
        &self.debris
    }

    /// Resets the simulation to its initial dam-break state (same particle
    /// count/layout, since spacing/domain don't change at runtime), clears
    /// all placed barricades, and respawns debris at their scripted layout.
    /// Triggered by the `R` key.
    pub fn reset(&mut self, queue: &wgpu::Queue) {
        let mut params = SimParams::new_dam_break(0, self.dam_config.spacing);
        let particles = init_dam_break(&mut params, &self.dam_config);
        self.params = params;
        self.sim_time = 0.0;

        queue.write_buffer(&self.buffer_a, 0, bytemuck::cast_slice(&particles));
        queue.write_buffer(&self.buffer_b, 0, bytemuck::cast_slice(&particles));
        self.current_is_a = true;

        self.barricades.clear();
        queue.write_buffer(
            &self.barricade_count_buffer,
            0,
            bytemuck::bytes_of(&BarricadeListParams { count: 0, _pad: [0; 3] }),
        );

        self.debris = debris::spawn_layout(self.params.domain_min, self.params.domain_max);
        self.upload_debris(queue);
    }

    /// Re-uploads the full debris array + count (same shape as barricades'
    /// upload). Fixed-capacity buffer, so unused trailing slots are padded
    /// with zeroed entries the shader never reads (bounded by `debris_list.count`).
    fn upload_debris(&self, queue: &wgpu::Queue) {
        let mut gpu_debris: Vec<debris::Debris> = self.debris.iter().map(|d| d.gpu).collect();
        gpu_debris.resize(MAX_DEBRIS, bytemuck::Zeroable::zeroed());
        queue.write_buffer(&self.debris_buffer, 0, bytemuck::cast_slice(&gpu_debris));
        queue.write_buffer(
            &self.debris_count_buffer,
            0,
            bytemuck::bytes_of(&DebrisListParams { count: self.debris.len() as u32, _pad: [0; 3] }),
        );
    }

    /// Places (or moves, if at capacity — oldest is dropped) a new debris
    /// object of `kind` at `center`, mirroring `place_barricade`. The
    /// user-placement extension point left open by M7's design: pre-placed
    /// debris and this both just push into the same fixed-capacity array.
    pub fn place_debris(&mut self, queue: &wgpu::Queue, center: [f32; 3], kind: debris::DebrisKind) {
        if self.debris.len() >= MAX_DEBRIS {
            self.debris.remove(0);
        }
        self.debris.push(DebrisState::new(center, kind));
        self.upload_debris(queue);
    }

    /// Places (or moves, if at capacity — oldest is dropped) a barricade at
    /// `center` and re-uploads the full barricade list. Cheap/infrequent
    /// (only called on user placement, not per frame).
    pub fn place_barricade(&mut self, queue: &wgpu::Queue, center: [f32; 3]) {
        use barricade::BARRICADE_HALF_EXTENTS;

        if self.barricades.len() >= MAX_BARRICADES {
            self.barricades.remove(0);
        }
        self.barricades.push(Barricade {
            center,
            _pad0: 0.0,
            half_extents: BARRICADE_HALF_EXTENTS,
            _pad1: 0.0,
        });

        queue.write_buffer(&self.barricade_buffer, 0, bytemuck::cast_slice(&self.barricades));
        queue.write_buffer(
            &self.barricade_count_buffer,
            0,
            bytemuck::bytes_of(&BarricadeListParams {
                count: self.barricades.len() as u32,
                _pad: [0; 3],
            }),
        );
    }

    /// The buffer holding the most recently integrated particle state —
    /// what the renderer should read this frame.
    pub fn current_buffer(&self) -> &wgpu::Buffer {
        if self.current_is_a {
            &self.buffer_a
        } else {
            &self.buffer_b
        }
    }

    /// Advances the sim by `SUBSTEPS_PER_FRAME` fixed-`dt` substeps so simulated
    /// time keeps pace with wall-clock time at a stable small dt.
    ///
    /// Also clears the debris force accumulator before the substep loop and
    /// copies it to a staging buffer after, in this same encoder — the
    /// accumulated impulse covers the *whole* frame's simulated time
    /// (`substeps_per_frame * dt`), not one substep (see
    /// `update_debris_from_gpu`, called by the caller once this encoder has
    /// been submitted and the GPU work has completed).
    pub fn step(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));

        let accum_size = (MAX_DEBRIS * 3 * std::mem::size_of::<i32>()) as wgpu::BufferAddress;
        queue.write_buffer(&self.debris_force_accum_buffer, 0, &vec![0u8; accum_size as usize]);

        for _ in 0..self.substeps_per_frame {
            self.substep(encoder);
        }
        self.sim_time += self.substeps_per_frame as f32 * self.params.dt;

        encoder.copy_buffer_to_buffer(
            &self.debris_force_accum_buffer,
            0,
            &self.debris_force_staging_buffer,
            0,
            accum_size,
        );
    }

    /// Reads back this frame's accumulated fluid→debris impulse (tiny
    /// buffer — a few dozen bytes, not the ~900KB particle array — so a
    /// blocking poll here is a per-frame GPU/CPU sync point, but a cheap
    /// one; see the project plan for the non-blocking upgrade path if this
    /// ever measurably hitches), integrates each debris object with
    /// semi-implicit Euler over this frame's simulated time, and re-uploads
    /// the updated debris array. Call once per frame, after submitting the
    /// encoder `step` wrote into.
    pub fn update_debris_from_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.debris.is_empty() {
            return;
        }

        let slice = self.debris_force_staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");
        rx.recv()
            .expect("map_async callback never fired")
            .expect("failed to map debris force staging buffer");

        let dt_total = self.substeps_per_frame as f32 * self.params.dt;
        let gravity = [0.0_f32, self.params.gravity_y, 0.0_f32];
        let floor_y = self.params.domain_min[1];

        {
            let data = slice.get_mapped_range().expect("buffer not mapped");
            let accum: &[i32] = bytemuck::cast_slice(&data);

            for (i, d) in self.debris.iter_mut().enumerate() {
                let impulse = [
                    accum[i * 3] as f32 / debris::FORCE_FIXED_POINT_SCALE,
                    accum[i * 3 + 1] as f32 / debris::FORCE_FIXED_POINT_SCALE,
                    accum[i * 3 + 2] as f32 / debris::FORCE_FIXED_POINT_SCALE,
                ];
                // Peak force this object has ever experienced (independent
                // of its mass/how much it actually moved) — the basis for
                // DebrisState::destruction_status. Force = impulse / time;
                // dt_total is the simulated time this frame's impulse was
                // accumulated over.
                let impulse_mag = (impulse[0] * impulse[0] + impulse[1] * impulse[1] + impulse[2] * impulse[2]).sqrt();
                let force_this_frame = impulse_mag / dt_total.max(1.0e-6);
                d.peak_force = d.peak_force.max(force_this_frame);

                let mass = d.gpu.mass;
                for axis in 0..3 {
                    d.gpu.velocity[axis] += impulse[axis] / mass + gravity[axis] * dt_total;
                }

                // Safety clamp + light per-frame damping: a transient
                // overlap configuration (many particles contacting the
                // object across a whole frame's substeps before its
                // position updates) can otherwise spike the accumulated
                // impulse into a jarring single-frame velocity jump —
                // same robustness-net philosophy as the particle solver's
                // own `max_speed` clamp in forces_integrate*.wgsl.
                const MAX_DEBRIS_SPEED: f32 = 6.0;
                const DEBRIS_DAMPING: f32 = 0.98;
                let speed = (d.gpu.velocity[0] * d.gpu.velocity[0]
                    + d.gpu.velocity[1] * d.gpu.velocity[1]
                    + d.gpu.velocity[2] * d.gpu.velocity[2])
                    .sqrt();
                if speed > MAX_DEBRIS_SPEED {
                    let scale = MAX_DEBRIS_SPEED / speed;
                    for axis in 0..3 {
                        d.gpu.velocity[axis] *= scale;
                    }
                }
                for axis in 0..3 {
                    d.gpu.velocity[axis] *= DEBRIS_DAMPING;
                }

                for axis in 0..3 {
                    d.gpu.center[axis] += d.gpu.velocity[axis] * dt_total;
                }

                // Floor/wall clamp, mirroring the particle domain-wall
                // collision but simpler (no SPH forces involved here).
                let half = d.gpu.half_extents;
                let damping = 0.4;
                if d.gpu.center[1] - half[1] < floor_y {
                    d.gpu.center[1] = floor_y + half[1];
                    d.gpu.velocity[1] = -d.gpu.velocity[1] * damping;
                }
                for axis in [0usize, 2usize] {
                    let min = self.params.domain_min[axis] + half[axis];
                    let max = self.params.domain_max[axis] - half[axis];
                    if d.gpu.center[axis] < min {
                        d.gpu.center[axis] = min;
                        d.gpu.velocity[axis] = -d.gpu.velocity[axis] * damping;
                    } else if d.gpu.center[axis] > max {
                        d.gpu.center[axis] = max;
                        d.gpu.velocity[axis] = -d.gpu.velocity[axis] * damping;
                    }
                }
            }
        }
        self.debris_force_staging_buffer.unmap();

        self.upload_debris(queue);
    }

    pub fn sim_time(&self) -> f32 {
        self.sim_time
    }

    pub fn substeps_per_frame(&self) -> u32 {
        self.substeps_per_frame
    }

    /// Adjusts the simulation's time scale (substeps run per rendered
    /// frame): faster playback for demoing, or slower for inspecting a
    /// splash in more detail. Bound to `+`/`-`.
    pub fn adjust_time_scale(&mut self, delta: i32) {
        let new_value = self.substeps_per_frame as i32 + delta;
        self.substeps_per_frame = new_value.clamp(1, 32) as u32;
    }

    pub fn adaptive_dt_enabled(&self) -> bool {
        self.adaptive_dt
    }

    pub fn toggle_adaptive_dt(&mut self) {
        self.adaptive_dt = !self.adaptive_dt;
        if !self.adaptive_dt {
            self.params.dt = DT_MAX;
        }
    }

    /// Updates `dt` from the CFL condition given the current max particle
    /// speed (from the periodic `debug_stats` readback). No-op if adaptive
    /// dt is toggled off (fixed `DT_MAX` is used instead). Bound to `D`.
    pub fn update_cfl_dt(&mut self, max_speed: f32) {
        if !self.adaptive_dt {
            return;
        }
        let h = self.params.smoothing_radius;
        self.params.dt = (CFL_NUMBER * h / max_speed.max(1.0e-4)).clamp(DT_MIN, DT_MAX);
    }

    /// Encodes the neighbor-structure build for the active strategy (no-op for
    /// naive): everything that happens *before* density/force evaluation.
    fn encode_build(&self, pass: &mut wgpu::ComputePass<'_>) {
        let n = self.params.particle_count;
        let workgroups = n.div_ceil(WORKGROUP_SIZE);
        let padded_workgroups = self.grid_info.padded_particle_count.div_ceil(WORKGROUP_SIZE);
        let cell_workgroups = self.grid_info.total_cells.div_ceil(WORKGROUP_SIZE);
        let a = self.current_is_a;

        match self.strategy {
            NeighborSearch::Naive => {}
            NeighborSearch::BitonicGrid => {
                pass.set_pipeline(&self.hash_assign_pipeline);
                pass.set_bind_group(
                    0,
                    if a { &self.hash_assign_bind_group_a } else { &self.hash_assign_bind_group_b },
                    &[],
                );
                pass.dispatch_workgroups(padded_workgroups, 1, 1);

                pass.set_pipeline(&self.bitonic_pipeline);
                for bind_group in &self.bitonic_bind_groups {
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(padded_workgroups, 1, 1);
                }

                pass.set_pipeline(&self.cell_bounds_clear_pipeline);
                pass.set_bind_group(0, &self.cell_bounds_bind_group, &[]);
                pass.dispatch_workgroups(cell_workgroups, 1, 1);

                pass.set_pipeline(&self.cell_bounds_pipeline);
                pass.set_bind_group(0, &self.cell_bounds_bind_group, &[]);
                pass.dispatch_workgroups(padded_workgroups, 1, 1);
            }
            NeighborSearch::CountingGrid | NeighborSearch::CountingReordered => {
                let bg = if a { &self.counting_bind_group_a } else { &self.counting_bind_group_b };
                let block_workgroups = self.counting_scan_blocks.div_ceil(WORKGROUP_SIZE);
                pass.set_bind_group(0, bg, &[]);
                pass.set_pipeline(&self.counting_clear_pipeline);
                pass.dispatch_workgroups(cell_workgroups, 1, 1);
                pass.set_pipeline(&self.counting_count_pipeline);
                pass.dispatch_workgroups(workgroups, 1, 1);
                pass.set_pipeline(&self.counting_scan_blocks_pipeline);
                pass.dispatch_workgroups(block_workgroups, 1, 1);
                pass.set_pipeline(&self.counting_scan_sums_pipeline);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.counting_scan_write_pipeline);
                pass.dispatch_workgroups(block_workgroups, 1, 1);
                pass.set_pipeline(&self.counting_scatter_pipeline);
                pass.dispatch_workgroups(workgroups, 1, 1);

                if self.strategy == NeighborSearch::CountingReordered {
                    pass.set_pipeline(&self.reorder_pipeline);
                    pass.set_bind_group(
                        0,
                        if a { &self.reorder_bind_group_a } else { &self.reorder_bind_group_b },
                        &[],
                    );
                    pass.dispatch_workgroups(workgroups, 1, 1);
                }
            }
        }
    }

    fn substep(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let workgroups = self.params.particle_count.div_ceil(WORKGROUP_SIZE);
        let a = self.current_is_a;

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sph-pass"),
            timestamp_writes: None,
        });
        self.encode_build(&mut pass);

        match self.strategy {
            NeighborSearch::Naive => {
                pass.set_pipeline(&self.density_pipeline);
                pass.set_bind_group(
                    0,
                    if a { &self.density_bind_group_a } else { &self.density_bind_group_b },
                    &[],
                );
                pass.dispatch_workgroups(workgroups, 1, 1);

                pass.set_pipeline(&self.integrate_pipeline);
                pass.set_bind_group(
                    0,
                    if a { &self.integrate_bind_group_a_to_b } else { &self.integrate_bind_group_b_to_a },
                    &[],
                );
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            NeighborSearch::BitonicGrid | NeighborSearch::CountingGrid => {
                pass.set_pipeline(&self.density_grid_pipeline);
                pass.set_bind_group(
                    0,
                    if a { &self.density_grid_bind_group_a } else { &self.density_grid_bind_group_b },
                    &[],
                );
                pass.set_bind_group(1, &self.grid_data_bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);

                pass.set_pipeline(&self.integrate_grid_pipeline);
                pass.set_bind_group(
                    0,
                    if a {
                        &self.integrate_grid_bind_group_a_to_b
                    } else {
                        &self.integrate_grid_bind_group_b_to_a
                    },
                    &[],
                );
                pass.set_bind_group(1, &self.grid_data_bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            NeighborSearch::CountingReordered => {
                pass.set_pipeline(&self.density_reordered_pipeline);
                pass.set_bind_group(0, &self.density_sorted_bind_group, &[]);
                pass.set_bind_group(1, &self.grid_data_bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);

                pass.set_pipeline(&self.integrate_reordered_pipeline);
                pass.set_bind_group(
                    0,
                    if a { &self.integrate_sorted_to_b } else { &self.integrate_sorted_to_a },
                    &[],
                );
                pass.set_bind_group(1, &self.grid_data_bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        drop(pass);

        self.current_is_a = !self.current_is_a;
    }

    /// Benchmark hook: encodes only the neighbor-structure build (no physics,
    /// no buffer flip) once per substep of a frame, so build cost can be
    /// separated from force/density cost.
    pub fn encode_build_only(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sph-build-only"),
            timestamp_writes: None,
        });
        for _ in 0..self.substeps_per_frame {
            self.encode_build(&mut pass);
        }
    }

    /// Blocking readback of the whole current particle buffer (benchmark /
    /// accuracy comparison). Order is the buffer order, which is a permutation
    /// of the original particle order for the reordering strategy.
    pub fn read_particles(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Particle> {
        let size = (self.params.particle_count as usize * std::mem::size_of::<Particle>())
            as wgpu::BufferAddress;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read-particles-staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(self.current_buffer(), 0, &staging, 0, size);
        queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll failed");
        rx.recv().expect("map callback").expect("map failed");
        let data = slice.get_mapped_range().expect("not mapped");
        let out: Vec<Particle> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    /// Blocking CPU readback of the current particle buffer for development
    /// diagnostics (NaN/blowup detection) — not part of the per-frame hot
    /// path, only called periodically from `App`'s debug stats log.
    pub fn debug_stats(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> ParticleStats {
        let buffer_size =
            (self.params.particle_count as usize * std::mem::size_of::<Particle>())
                as wgpu::BufferAddress;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug-stats-staging"),
            size: buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("debug-stats-copy"),
        });
        encoder.copy_buffer_to_buffer(self.current_buffer(), 0, &staging, 0, buffer_size);
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");
        rx.recv()
            .expect("map_async callback never fired")
            .expect("failed to map staging buffer");

        let data = slice.get_mapped_range().expect("buffer not mapped");
        let particles: &[Particle] = bytemuck::cast_slice(&data);

        let mut stats = ParticleStats::default();
        for p in particles {
            let speed = (p.velocity[0] * p.velocity[0]
                + p.velocity[1] * p.velocity[1]
                + p.velocity[2] * p.velocity[2])
                .sqrt();
            if !p.position[1].is_finite() || !speed.is_finite() {
                stats.nan_count += 1;
                continue;
            }
            stats.min_y = stats.min_y.min(p.position[1]);
            stats.max_y = stats.max_y.max(p.position[1]);
            stats.max_speed = stats.max_speed.max(speed);
            stats.max_density = stats.max_density.max(p.density);
        }
        drop(data);
        staging.unmap();
        stats
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ParticleStats {
    pub min_y: f32,
    pub max_y: f32,
    pub max_speed: f32,
    pub max_density: f32,
    pub nan_count: u32,
}

impl Default for ParticleStats {
    fn default() -> Self {
        Self {
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
            max_speed: 0.0,
            max_density: 0.0,
            nan_count: 0,
        }
    }
}
