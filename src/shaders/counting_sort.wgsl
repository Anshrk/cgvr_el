// Method 3: counting-sort uniform grid. Builds the exact same neighbor tables
// as the bitonic path (particle_indices sorted by cell, plus per-cell
// [cell_start, cell_end) ranges), so the same grid density/force shaders can
// consume it, but replaces the O(n log^2 n) bitonic network with an
// O(n + cells) histogram -> exclusive prefix scan -> scatter:
//
//   1. clear_counts      zero the per-cell histogram
//   2. count_cells       key = cell(p_i); rank_i = atomicAdd(counts[key], 1)
//   3. scan_blocks       each thread sums one CHUNK of cell counts
//   4. scan_block_sums   one thread exclusive-scans the (few) block sums
//   5. scan_write        each thread walks its chunk, writes start/end
//   6. scatter           particle_indices[start[key] + rank_i] = i
//
// The atomic rank makes the order of particles *within* a cell
// non-deterministic run to run (the bitonic path is deterministic); this only
// changes floating-point summation order.

struct Particle {
    position: vec3<f32>,
    density: f32,
    velocity: vec3<f32>,
    pressure: f32,
    vorticity: f32,
};

struct GridParams {
    cell_size: f32,
    particle_count: u32,
    padded_count: u32,
    total_cells: u32,
    domain_min: vec3<f32>,
    grid_dim: vec3<u32>,
};

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> cell_keys: array<u32>;
@group(0) @binding(3) var<storage, read_write> cell_rank: array<u32>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(6) var<storage, read_write> cell_start: array<u32>;
@group(0) @binding(7) var<storage, read_write> cell_end: array<u32>;
@group(0) @binding(8) var<storage, read_write> particle_indices: array<u32>;

const SENTINEL: u32 = 0xFFFFFFFFu;
const CHUNK: u32 = 256u;

fn num_blocks() -> u32 {
    return (grid.total_cells + CHUNK - 1u) / CHUNK;
}

fn clamp_cell_coord(position: vec3<f32>) -> vec3<u32> {
    let rel = (position - grid.domain_min) / grid.cell_size;
    let coord = vec3<i32>(floor(rel));
    let dim = vec3<i32>(grid.grid_dim);
    return vec3<u32>(clamp(coord, vec3<i32>(0, 0, 0), dim - vec3<i32>(1, 1, 1)));
}

@compute @workgroup_size(64)
fn clear_counts(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < grid.total_cells) {
        atomicStore(&counts[gid.x], 0u);
    }
}

@compute @workgroup_size(64)
fn count_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= grid.particle_count) {
        return;
    }
    let c = clamp_cell_coord(particles[i].position);
    let key = c.x + c.y * grid.grid_dim.x + c.z * grid.grid_dim.x * grid.grid_dim.y;
    cell_keys[i] = key;
    cell_rank[i] = atomicAdd(&counts[key], 1u);
}

@compute @workgroup_size(64)
fn scan_blocks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= num_blocks()) {
        return;
    }
    var sum = 0u;
    let first = b * CHUNK;
    let last = min(first + CHUNK, grid.total_cells);
    for (var c = first; c < last; c = c + 1u) {
        sum = sum + atomicLoad(&counts[c]);
    }
    block_sums[b] = sum;
}

@compute @workgroup_size(1)
fn scan_block_sums() {
    var running = 0u;
    for (var b = 0u; b < num_blocks(); b = b + 1u) {
        let s = block_sums[b];
        block_sums[b] = running;
        running = running + s;
    }
}

@compute @workgroup_size(64)
fn scan_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= num_blocks()) {
        return;
    }
    var running = block_sums[b];
    let first = b * CHUNK;
    let last = min(first + CHUNK, grid.total_cells);
    for (var c = first; c < last; c = c + 1u) {
        let n = atomicLoad(&counts[c]);
        if (n == 0u) {
            cell_start[c] = SENTINEL;
            cell_end[c] = SENTINEL;
        } else {
            cell_start[c] = running;
            cell_end[c] = running + n;
        }
        running = running + n;
    }
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= grid.particle_count) {
        return;
    }
    particle_indices[cell_start[cell_keys[i]] + cell_rank[i]] = i;
}
