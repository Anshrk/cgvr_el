// M1: naive O(n^2) neighbor search (see density_pressure.wgsl). Reads the
// "current" particle buffer (unchanged since the density pass only touched
// density/pressure, not position/velocity) and writes the fully updated
// particle into the "next" ping-pong buffer, which becomes current next frame.

struct Particle {
    position: vec3<f32>,
    density: f32,
    velocity: vec3<f32>,
    pressure: f32,
    vorticity: f32,
};

struct SimParams {
    smoothing_radius: f32,
    rest_density: f32,
    stiffness: f32,
    viscosity: f32,
    particle_mass: f32,
    dt: f32,
    gravity_y: f32,
    particle_count: u32,
    domain_min: vec3<f32>,
    domain_max: vec3<f32>,
    cohesion: f32,
};

// M5: user-placed obstacles (mouse-ray picked, see app.rs). Fixed-capacity
// storage buffer; `barricade_list.count` of its slots are actually in use.
struct Barricade {
    center: vec3<f32>,
    half_extents: vec3<f32>,
};

struct BarricadeListParams {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// Movable debris (two-way fluid coupling): same AABB collision test as a
// barricade, but the reaction impulse is additionally accumulated into
// `debris_force_accum` (fixed-point atomics — see apply_debris_collisions)
// so the CPU can integrate the object's own motion each frame.
struct Debris {
    center: vec3<f32>,
    half_extents: vec3<f32>,
    velocity: vec3<f32>,
    mass: f32,
};

struct DebrisListParams {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> particles_src: array<Particle>;
@group(0) @binding(2) var<storage, read_write> particles_dst: array<Particle>;
@group(0) @binding(3) var<uniform> barricade_list: BarricadeListParams;
@group(0) @binding(4) var<storage, read> barricades: array<Barricade>;
@group(0) @binding(5) var<uniform> debris_list: DebrisListParams;
@group(0) @binding(6) var<storage, read> debris: array<Debris>;
@group(0) @binding(7) var<storage, read_write> debris_force_accum: array<atomic<i32>>;

// Fixed-point scale for encoding force/impulse components into the i32
// atomic accumulator (WGSL has no atomic<f32>). Must match
// sim::debris::FORCE_FIXED_POINT_SCALE exactly.
const FORCE_FIXED_POINT_SCALE: f32 = 1000.0;

const PI: f32 = 3.14159265358979;
const EPSILON: f32 = 1.0e-6;

// Magnitude of the Spiky kernel gradient (Desbrun & Cani), direction applied
// by the caller; the leading minus sign of the true gradient is folded in here.
fn spiky_grad_coeff(r: f32, h: f32) -> f32 {
    if (r > h || r < EPSILON) {
        return 0.0;
    }
    let h6 = h * h * h * h * h * h;
    let term = h - r;
    return -45.0 / (PI * h6) * term * term;
}

// Viscosity kernel Laplacian (Muller et al. 2003).
fn visc_laplacian(r: f32, h: f32) -> f32 {
    if (r > h) {
        return 0.0;
    }
    let h6 = h * h * h * h * h * h;
    return 45.0 / (PI * h6) * (h - r);
}

// M5: push a particle out of any barricade AABB it's penetrated, along
// whichever axis has the smallest penetration depth, reflecting that axis's
// velocity component (same style as the domain-wall collision below).
fn apply_barricade_collisions(position_in: vec3<f32>, velocity_in: vec3<f32>) -> array<vec3<f32>, 2> {
    var position = position_in;
    var velocity = velocity_in;
    let damping = 0.3;
    let margin = 0.001;

    for (var b: u32 = 0u; b < barricade_list.count; b = b + 1u) {
        let bar = barricades[b];
        let local = position - bar.center;
        if (abs(local.x) < bar.half_extents.x && abs(local.y) < bar.half_extents.y && abs(local.z) < bar.half_extents.z) {
            let pen_x = bar.half_extents.x - abs(local.x);
            let pen_y = bar.half_extents.y - abs(local.y);
            let pen_z = bar.half_extents.z - abs(local.z);

            if (pen_x <= pen_y && pen_x <= pen_z) {
                position.x = bar.center.x + sign(local.x) * (bar.half_extents.x + margin);
                velocity.x = -velocity.x * damping;
            } else if (pen_y <= pen_x && pen_y <= pen_z) {
                position.y = bar.center.y + sign(local.y) * (bar.half_extents.y + margin);
                velocity.y = -velocity.y * damping;
            } else {
                position.z = bar.center.z + sign(local.z) * (bar.half_extents.z + margin);
                velocity.z = -velocity.z * damping;
            }
        }
    }

    return array<vec3<f32>, 2>(position, velocity);
}

// Movable debris collision: same per-axis AABB push-out/reflect as
// apply_barricade_collisions, but also deposits the exact Newton's-third-law
// reaction impulse (-particle_mass * velocity_delta_on_the_reflected_axis)
// into debris_force_accum, fixed-point-encoded for atomicAdd (WGSL has no
// atomic<f32>). This is what lets the CPU-side integrator (SphSim::
// update_debris_from_gpu) move the object in response to the fluid hitting it.
fn apply_debris_collisions(position_in: vec3<f32>, velocity_in: vec3<f32>) -> array<vec3<f32>, 2> {
    var position = position_in;
    var velocity = velocity_in;
    let damping = 0.3;
    let margin = 0.001;

    for (var d: u32 = 0u; d < debris_list.count; d = d + 1u) {
        let obj = debris[d];
        let local = position - obj.center;
        if (abs(local.x) < obj.half_extents.x && abs(local.y) < obj.half_extents.y && abs(local.z) < obj.half_extents.z) {
            let pen_x = obj.half_extents.x - abs(local.x);
            let pen_y = obj.half_extents.y - abs(local.y);
            let pen_z = obj.half_extents.z - abs(local.z);

            var axis: u32;
            var old_v: f32;
            var new_v: f32;

            if (pen_x <= pen_y && pen_x <= pen_z) {
                axis = 0u;
                old_v = velocity.x;
                position.x = obj.center.x + sign(local.x) * (obj.half_extents.x + margin);
                velocity.x = -velocity.x * damping;
                new_v = velocity.x;
            } else if (pen_y <= pen_x && pen_y <= pen_z) {
                axis = 1u;
                old_v = velocity.y;
                position.y = obj.center.y + sign(local.y) * (obj.half_extents.y + margin);
                velocity.y = -velocity.y * damping;
                new_v = velocity.y;
            } else {
                axis = 2u;
                old_v = velocity.z;
                position.z = obj.center.z + sign(local.z) * (obj.half_extents.z + margin);
                velocity.z = -velocity.z * damping;
                new_v = velocity.z;
            }

            let impulse_on_debris = -params.particle_mass * (new_v - old_v);
            let fixed_point = i32(impulse_on_debris * FORCE_FIXED_POINT_SCALE);
            atomicAdd(&debris_force_accum[d * 3u + axis], fixed_point);
        }
    }

    return array<vec3<f32>, 2>(position, velocity);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.particle_count) {
        return;
    }

    let h = params.smoothing_radius;
    let p_i = particles_src[i];

    var pressure_force = vec3<f32>(0.0, 0.0, 0.0);
    var viscosity_force = vec3<f32>(0.0, 0.0, 0.0);
    var cohesion_force = vec3<f32>(0.0, 0.0, 0.0);
    var vorticity = 0.0;

    let n = params.particle_count;
    for (var j: u32 = 0u; j < n; j = j + 1u) {
        if (j == i) {
            continue;
        }
        let p_j = particles_src[j];
        let diff = p_i.position - p_j.position;
        let r = length(diff);
        if (r < EPSILON || r > h) {
            continue;
        }
        let dir = diff / r;
        let density_j = max(p_j.density, EPSILON);

        let grad_coeff = spiky_grad_coeff(r, h);
        let pressure_term = (p_i.pressure + p_j.pressure) / (2.0 * density_j);
        pressure_force = pressure_force - params.particle_mass * pressure_term * grad_coeff * dir;

        let vel_diff = p_j.velocity - p_i.velocity;
        viscosity_force = viscosity_force
            + params.viscosity * params.particle_mass * (vel_diff / density_j) * visc_laplacian(r, h);

        // Surface-tension-like cohesion: a short-range attraction toward
        // each neighbor, linearly fading from a maximum at r=0 to zero at
        // r=h. Without this, SPH water has no reason to hold together into
        // sheets/droplets — it just behaves like a spray of particles that
        // happen to repel/damp each other. -dir points toward the neighbor.
        let cohesion_weight = (h - r) / h;
        cohesion_force = cohesion_force - params.cohesion * params.particle_mass * cohesion_weight * dir;

        // Curl estimate (sum of (m_j/rho_j)(v_j - v_i) x gradW) drives the
        // vorticity heatmap visualization added in M6.
        let grad_w = grad_coeff * dir;
        let curl_term = cross(vel_diff, grad_w) * (params.particle_mass / density_j);
        vorticity = vorticity + length(curl_term);
    }

    let density_safe = max(p_i.density, EPSILON);
    var acceleration = (pressure_force + viscosity_force + cohesion_force) / density_safe;
    acceleration.y = acceleration.y + params.gravity_y;

    var velocity = p_i.velocity + acceleration * params.dt;

    // Safety clamp against single-step numerical blowup (e.g. a transient
    // near-degenerate neighbor configuration). A properly tuned stiffness/dt
    // pair should rarely hit this; it is a robustness net, not the primary
    // stability mechanism. Revisit alongside the dynamic CFL timestep (M6).
    let max_speed = 15.0;
    let speed = length(velocity);
    if (speed > max_speed) {
        velocity = velocity * (max_speed / speed);
    }

    var position = p_i.position + velocity * params.dt;

    // Domain boundary collision: clamp position and reflect the offending
    // velocity component with damping. Placed barricades (M5) reuse this
    // same per-axis AABB test against their own bounds.
    let damping = 0.5;
    let margin = 0.001;
    if (position.x < params.domain_min.x) {
        position.x = params.domain_min.x + margin;
        velocity.x = -velocity.x * damping;
    }
    if (position.x > params.domain_max.x) {
        position.x = params.domain_max.x - margin;
        velocity.x = -velocity.x * damping;
    }
    if (position.y < params.domain_min.y) {
        position.y = params.domain_min.y + margin;
        velocity.y = -velocity.y * damping;
    }
    if (position.y > params.domain_max.y) {
        position.y = params.domain_max.y - margin;
        velocity.y = -velocity.y * damping;
    }
    if (position.z < params.domain_min.z) {
        position.z = params.domain_min.z + margin;
        velocity.z = -velocity.z * damping;
    }
    if (position.z > params.domain_max.z) {
        position.z = params.domain_max.z - margin;
        velocity.z = -velocity.z * damping;
    }

    let barricade_result = apply_barricade_collisions(position, velocity);
    position = barricade_result[0];
    velocity = barricade_result[1];

    let debris_result = apply_debris_collisions(position, velocity);
    position = debris_result[0];
    velocity = debris_result[1];

    // Built as a struct-literal expression, not a local `var out: Particle`,
    // because `Particle` is also the host-shareable element type of the
    // storage buffers below: a Function-storage-class local of that same
    // type picks up the buffer type's explicit Offset layout decorations in
    // naga's SPIR-V output, which the Vulkan spec forbids on Function
    // variables. Metal never validates this (so it was invisible until
    // tested on a real Vulkan backend); strict Vulkan validation layers
    // reject it outright (VUID-StandaloneSpirv-None-10684).
    particles_dst[i] = Particle(position, p_i.density, velocity, p_i.pressure, vorticity);
}
