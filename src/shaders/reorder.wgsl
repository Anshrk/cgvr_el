// Method 4 (data reordering): physically gather the particle array into
// cell-sorted order, so the neighbor loops read particles[k] directly (k is
// already a position in the sorted array) instead of through the
// particle_indices indirection, and spatially close particles are adjacent in
// memory (cache locality). Used together with the counting-sort build.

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
@group(0) @binding(1) var<storage, read> src: array<Particle>;
@group(0) @binding(2) var<storage, read> particle_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<Particle>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= grid.particle_count) {
        return;
    }
    dst[i] = src[particle_indices[i]];
}
