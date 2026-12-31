struct PointLightGpu {
    pos_range: vec4<f32>,       // xyz = world position, w = range
    color_intensity: vec4<f32>, // xyz = linear color, w = intensity
    spot_dir_inner: vec4<f32>,  // xyz = unit dir (0 = omni point light), w = cos(inner_cone)
    spot_params: vec4<f32>,     // x = cos(outer_cone), y = spot_gain, z/w = unused
};

struct GlobalUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj_0: mat4x4<f32>, // CSM cascade 0 (near)
    light_view_proj_1: mat4x4<f32>, // CSM cascade 1 (far)
    shadow_params: vec4<f32>,       // x = near_z_span, y = far_z_span, z = near_ext, w = far_ext
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    light_dir: vec4<f32>,           // xyz = direction TOWARD sun, w = pcf_enabled
    light_color: vec4<f32>,         // xyz = linear color, w = intensity
    ambient_sky: vec4<f32>,         // xyz = linear color, w = ambient intensity
    ambient_ground: vec4<f32>,      // xyz = linear color, w = exposure
    sky_zenith: vec4<f32>,          // xyz = linear color, w = fog density
    sky_horizon: vec4<f32>,         // xyz = linear color, w = 1/cascade_res
    fog_color: vec4<f32>,           // xyz = linear color, w = point_light_count
    env_box_min: vec4<f32>,         // xyz = room AABB min, w = 1/cascade1_res
    env_box_max: vec4<f32>,         // xyz = room AABB max, w = shadow_filter_mode (0..3)
    env_probe_pos: vec4<f32>,       // xyz = probe pos, w = 1.0 if enclosed room
    irrad_min: vec4<f32>,           // xyz = 3D irradiance volume min, w = 1.0 if active
    irrad_max: vec4<f32>,           // xyz = 3D irradiance volume max, w = env_max_mip
    env_sh: array<vec4<f32>, 9>,    // L2 Spherical Harmonics irradiance/PI
    point_lights: array<PointLightGpu, 16>,
};

@group(0) @binding(0) var<uniform> globals: GlobalUniform;
@group(0) @binding(1) var shadow_map_0: texture_depth_2d;
@group(0) @binding(2) var shadow_map_1: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var env_cube: texture_cube<f32>;
@group(0) @binding(5) var brdf_lut: texture_2d<f32>;
@group(0) @binding(6) var env_sampler: sampler;
@group(0) @binding(7) var irrad_vol: texture_3d<f32>;
@group(0) @binding(8) var planar_tex: texture_2d<f32>;

@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var mr_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var emissive_tex: texture_2d<f32>;
@group(1) @binding(4) var mat_samp: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct ShadowInstanceIn {
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
};

struct InstanceIn {
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) n0: vec4<f32>,
    @location(8) n1: vec4<f32>,
    @location(9) n2: vec4<f32>,
    @location(10) base_color: vec4<f32>, // xyz = linear albedo, w = metallic
    @location(11) emissive: vec4<f32>,   // xyz = linear emissive * strength, w = roughness
    @location(12) checker: vec4<f32>,    // xyz = linear checker color 2, w = checker_scale (>0 enables)
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) base_color: vec4<f32>,
    @location(4) @interpolate(flat) emissive: vec4<f32>,
    @location(5) @interpolate(flat) checker: vec4<f32>,
};

@vertex
fn vs_shadow_0(in: VertexIn, inst: ShadowInstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let world_pos = model * vec4<f32>(in.pos, 1.0);
    return globals.light_view_proj_0 * world_pos;
}

@vertex
fn vs_shadow_1(in: VertexIn, inst: ShadowInstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let world_pos = model * vec4<f32>(in.pos, 1.0);
    return globals.light_view_proj_1 * world_pos;
}

@vertex
fn vs_depth_prepass(in: VertexIn, inst: ShadowInstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let world_pos = model * vec4<f32>(in.pos, 1.0);
    return globals.view_proj * world_pos;
}

@vertex
fn vs_main(in: VertexIn, inst: InstanceIn) -> VertexOut {
    var out: VertexOut;
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let nmat = mat3x3<f32>(inst.n0.xyz, inst.n1.xyz, inst.n2.xyz);
    let world_pos = model * vec4<f32>(in.pos, 1.0);
    out.clip_pos = globals.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = normalize(nmat * in.normal);
    out.uv = in.uv;
    out.base_color = inst.base_color;
    out.emissive = inst.emissive;
    out.checker = inst.checker;
    return out;
}

const PI: f32 = 3.14159265359;
const SHADOW_FILTER_MODE: u32 = 2u;

// Interleaved Gradient Noise (Jimenez 2014): blue-noise-like high-frequency spectrum, zero sand clumping!
fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Single-pass 2D value noise + exact analytic gradient (zero extra hashes, uniform-flow safe!)
fn value_noise_grad(p: vec2<f32>) -> vec3<f32> {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    let k1 = b - a;
    let k2 = c - a;
    let k3 = a - b - c + d;
    return vec3<f32>(
        a + k1 * u.x + k2 * u.y + k3 * u.x * u.y,
        du.x * (k1 + k3 * u.y),
        du.y * (k2 + k3 * u.x),
    );
}

fn distribution_ggx_a(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.0001);
}

// Fast exact-correlated Smith-GGX visibility (Hammon GDC 2017 / Heitz 2014): zero sqrts!
fn visibility_ggx_fast(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let a = max(alpha, 0.0004);
    let gv = n_dot_l * (n_dot_v * (1.0 - a) + a);
    let gl = n_dot_v * (n_dot_l * (1.0 - a) + a);
    return 0.5 / max(gv + gl, 1e-5);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let f = 1.0 - cos_theta;
    let f2 = f * f;
    return f0 + (1.0 - f0) * (f2 * f2 * f);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let f = clamp(1.0 - cos_theta, 0.0, 1.0);
    let f2 = f * f;
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * (f2 * f2 * f);
}

// Fdez-Agüera (2019) / Kulla-Conty energy-conserving multi-scattering GGX compensation.
// Uses the existing 2D DFG LUT with zero extra textures and minimal ALU!
fn eval_ibl_energy(f0: vec3<f32>, brdf: vec2<f32>, n_dot_v: f32, roughness: f32) -> vec3<f32> {
    let fr = max(vec3<f32>(1.0 - roughness), f0) - f0;
    let k_s = f0 + fr * pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 5.0);
    let fss_ess = k_s * brdf.x + vec3<f32>(brdf.y);
    let ess = clamp(brdf.x + brdf.y, 0.001, 1.0);
    let ems = 1.0 - ess;
    let f_avg = f0 + (1.0 - f0) * (1.0 / 21.0);
    let fms_ems = ems * fss_ess * f_avg / max(vec3<f32>(1.0) - f_avg * ems, vec3<f32>(0.01));
    return fss_ess + fms_ems;
}

fn eval_pbr_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
    clearcoat: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let n_dot_v = max(dot(n, v), 0.001);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let alpha = roughness * roughness;
    let ndf = distribution_ggx_a(n_dot_h, alpha);
    let vis = visibility_ggx_fast(n_dot_v, n_dot_l, alpha);
    let f = fresnel_schlick(h_dot_v, f0);
    let spec = (ndf * vis) * f;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    var brdf_val = kd * albedo / PI + spec;

    if (clearcoat > 0.01) {
        let cc_alpha = 0.085 * 0.085;
        let cc_ndf = distribution_ggx_a(n_dot_h, cc_alpha);
        let cc_vis = visibility_ggx_fast(n_dot_v, n_dot_l, cc_alpha);
        let cc_f = fresnel_schlick(h_dot_v, vec3<f32>(0.04)).x * clearcoat;
        let cc_spec = (cc_ndf * cc_vis) * cc_f;
        brdf_val = brdf_val * (1.0 - cc_f * 0.45) + vec3<f32>(cc_spec);
    }

    return brdf_val * radiance * n_dot_l;
}

// Precomputed 16-tap Vogel spiral (unit disk, golden-angle distributed -> silky smooth penumbras, zero trig!).
const VOGEL_16: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>( 0.1768,  0.0000),
    vec2<f32>(-0.2254,  0.2072),
    vec2<f32>( 0.0348, -0.3938),
    vec2<f32>( 0.2948,  0.3700),
    vec2<f32>(-0.5302, -0.0875),
    vec2<f32>( 0.4720, -0.3485),
    vec2<f32>(-0.1296,  0.6228),
    vec2<f32>(-0.3674, -0.5893),
    vec2<f32>( 0.6999,  0.1837),
    vec2<f32>(-0.6504,  0.4144),
    vec2<f32>( 0.2324, -0.7765),
    vec2<f32>( 0.3773,  0.7592),
    vec2<f32>(-0.7859, -0.3788),
    vec2<f32>( 0.8087, -0.3961),
    vec2<f32>(-0.4648,  0.8054),
    vec2<f32>(-0.1277, -0.9591),
);

// Hardware-bilinear 12-tap Vogel disk subset (for Cascade 1 smooth far shadows)
const VOGEL_12: array<vec2<f32>, 12> = array<vec2<f32>, 12>(
    vec2<f32>( 0.2041,  0.0000),
    vec2<f32>(-0.2602,  0.2392),
    vec2<f32>( 0.0402, -0.4547),
    vec2<f32>( 0.3404,  0.4272),
    vec2<f32>(-0.6122, -0.1011),
    vec2<f32>( 0.5450, -0.4024),
    vec2<f32>(-0.1497,  0.7192),
    vec2<f32>(-0.4242, -0.6805),
    vec2<f32>( 0.8081,  0.2121),
    vec2<f32>(-0.7510,  0.4785),
    vec2<f32>( 0.2683, -0.8966),
    vec2<f32>( 0.4357,  0.8766),
);

// Hardware-bilinear 8-tap Vogel disk subset
const VOGEL_8: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>( 0.2500,  0.0000),
    vec2<f32>(-0.3187,  0.2930),
    vec2<f32>( 0.0493, -0.5569),
    vec2<f32>( 0.4169,  0.5232),
    vec2<f32>(-0.7498, -0.1238),
    vec2<f32>( 0.6675, -0.4928),
    vec2<f32>(-0.1833,  0.8808),
    vec2<f32>(-0.5195, -0.8334),
);

// Analytic Receiver Plane Depth Gradient (dz/du, dz/dv) in shadow-map UV space.
// Clamped to [-6.0, 6.0] so grazing walls like the north wall (-nr/nf ~ -4.4) get exact slopes
// without extrapolating across extreme silhouette edges.
fn compute_receiver_dz_duv(m: mat4x4<f32>, n_base: vec3<f32>, ext: f32, z_span: f32) -> vec2<f32> {
    let r_hat = normalize(vec3<f32>(m[0].x, m[1].x, m[2].x));
    let u_hat = normalize(vec3<f32>(m[0].y, m[1].y, m[2].y));
    let f_hat = normalize(vec3<f32>(m[0].z, m[1].z, m[2].z));
    let nr = dot(n_base, r_hat);
    let nu = dot(n_base, u_hat);
    let nf = dot(n_base, f_hat);
    if (abs(nf) < 0.08) {
        return vec2<f32>(0.0);
    }
    let scale = (2.0 * ext) / max(z_span, 1.0);
    let s_u = clamp(-nr / nf, -6.0, 6.0);
    let s_v = clamp( nu / nf, -6.0, 6.0);
    return vec2<f32>(s_u * scale, s_v * scale);
}

// Deterministic symmetric 8-tap blocker search disk (ZERO per-pixel random stippling/comb noise!).
const BLOCKER_8: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>( 1.000,  0.000),
    vec2<f32>(-1.000,  0.000),
    vec2<f32>( 0.000,  1.000),
    vec2<f32>( 0.000, -1.000),
    vec2<f32>( 0.707,  0.707),
    vec2<f32>(-0.707,  0.707),
    vec2<f32>( 0.707, -0.707),
    vec2<f32>(-0.707, -0.707),
);

// Exact Ignacio Castaño (The Witness) 9-tap bilinear-optimized 5x5 tent PCF.
// Strictly gap-free (spread MUST be 1.0 for exact sub-texel hardware bilinear snapping).
fn sample_shadow_pcf_5x5_near(
    uv: vec2<f32>,
    depth: f32,
    dz_duv: vec2<f32>,
    map_res: f32,
) -> f32 {
    let inv = 1.0 / map_res;
    let texel_pos = uv * map_res + 0.5;
    let st = fract(texel_pos);
    let uw0 = 4.0 - 3.0 * st.x;
    let uw1 = 7.0;
    let uw2 = 1.0 + 3.0 * st.x;
    let u0 = ((3.0 - 2.0 * st.x) / uw0 - 2.0 - st.x) * inv;
    let u1 = ((3.0 + st.x) / uw1 - st.x) * inv;
    let u2 = (st.x / uw2 + 2.0 - st.x) * inv;

    let vw0 = 4.0 - 3.0 * st.y;
    let vw1 = 7.0;
    let vw2 = 1.0 + 3.0 * st.y;
    let v0 = ((3.0 - 2.0 * st.y) / vw0 - 2.0 - st.y) * inv;
    let v1 = ((3.0 + st.y) / vw1 - st.y) * inv;
    let v2 = (st.y / vw2 + 2.0 - st.y) * inv;

    var sum = 0.0;
    sum += uw0 * vw0 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u0, v0), depth + u0 * dz_duv.x + v0 * dz_duv.y);
    sum += uw1 * vw0 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u1, v0), depth + u1 * dz_duv.x + v0 * dz_duv.y);
    sum += uw2 * vw0 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u2, v0), depth + u2 * dz_duv.x + v0 * dz_duv.y);
    sum += uw0 * vw1 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u0, v1), depth + u0 * dz_duv.x + v1 * dz_duv.y);
    sum += uw1 * vw1 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u1, v1), depth + u1 * dz_duv.x + v1 * dz_duv.y);
    sum += uw2 * vw1 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u2, v1), depth + u2 * dz_duv.x + v1 * dz_duv.y);
    sum += uw0 * vw2 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u0, v2), depth + u0 * dz_duv.x + v2 * dz_duv.y);
    sum += uw1 * vw2 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u1, v2), depth + u1 * dz_duv.x + v2 * dz_duv.y);
    sum += uw2 * vw2 * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(u2, v2), depth + u2 * dz_duv.x + v2 * dz_duv.y);
    return sum * (1.0 / 144.0);
}

fn sample_shadow_pcf_5x5_far(
    uv: vec2<f32>,
    depth: f32,
    dz_duv: vec2<f32>,
    inv_res: f32,
) -> f32 {
    let map_res = 1.0 / max(inv_res, 1e-6);
    let texel_pos = uv * map_res + 0.5;
    let st = fract(texel_pos);
    let uw0 = 4.0 - 3.0 * st.x;
    let uw1 = 7.0;
    let uw2 = 1.0 + 3.0 * st.x;
    let u0 = ((3.0 - 2.0 * st.x) / uw0 - 2.0 - st.x) * inv_res;
    let u1 = ((3.0 + st.x) / uw1 - st.x) * inv_res;
    let u2 = (st.x / uw2 + 2.0 - st.x) * inv_res;

    let vw0 = 4.0 - 3.0 * st.y;
    let vw1 = 7.0;
    let vw2 = 1.0 + 3.0 * st.y;
    let v0 = ((3.0 - 2.0 * st.y) / vw0 - 2.0 - st.y) * inv_res;
    let v1 = ((3.0 + st.y) / vw1 - st.y) * inv_res;
    let v2 = (st.y / vw2 + 2.0 - st.y) * inv_res;

    var sum = 0.0;
    sum += uw0 * vw0 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u0, v0), depth + u0 * dz_duv.x + v0 * dz_duv.y);
    sum += uw1 * vw0 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u1, v0), depth + u1 * dz_duv.x + v0 * dz_duv.y);
    sum += uw2 * vw0 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u2, v0), depth + u2 * dz_duv.x + v0 * dz_duv.y);
    sum += uw0 * vw1 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u0, v1), depth + u0 * dz_duv.x + v1 * dz_duv.y);
    sum += uw1 * vw1 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u1, v1), depth + u1 * dz_duv.x + v1 * dz_duv.y);
    sum += uw2 * vw1 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u2, v1), depth + u2 * dz_duv.x + v1 * dz_duv.y);
    sum += uw0 * vw2 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u0, v2), depth + u0 * dz_duv.x + v2 * dz_duv.y);
    sum += uw1 * vw2 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u1, v2), depth + u1 * dz_duv.x + v2 * dz_duv.y);
    sum += uw2 * vw2 * textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(u2, v2), depth + u2 * dz_duv.x + v2 * dz_duv.y);
    return sum * (1.0 / 144.0);
}

// Exact gap-free continuous 8x8 Gaussian PCF packed into 4x4 (16) hardware bilinear taps!
// Every adjacent texel pair [-3,-2], [-1,0], [1,2], [3,4] is blended at its exact analytic
// sub-texel ratio, guaranteeing ZERO undersampling gaps, ZERO scallops, and ZERO stipple noise
// across any penumbra width `sigma` in [0.85, 1.65] texels.
// Uses pure vec4 math (no array-returning helper) for universal DX12 FXC/DXC, Vulkan, and Metal compatibility.
fn sample_shadow_pcf_gauss4x4_near(
    uv: vec2<f32>,
    depth: f32,
    dz_duv: vec2<f32>,
    map_res: f32,
    sigma: f32,
) -> f32 {
    let inv = 1.0 / map_res;
    let st = fract(uv * map_res - 0.5);
    // -0.5 * log2(e) / sigma^2
    let nk = -0.72134752 / max(sigma * sigma, 0.25);

    let sx = st.x;
    let wx0a = exp2((-3.0 - sx) * (-3.0 - sx) * nk);
    let wx0b = exp2((-2.0 - sx) * (-2.0 - sx) * nk);
    let wx1a = exp2((-1.0 - sx) * (-1.0 - sx) * nk);
    let wx1b = exp2(( 0.0 - sx) * ( 0.0 - sx) * nk);
    let wx2a = exp2(( 1.0 - sx) * ( 1.0 - sx) * nk);
    let wx2b = exp2(( 2.0 - sx) * ( 2.0 - sx) * nk);
    let wx3a = exp2(( 3.0 - sx) * ( 3.0 - sx) * nk);
    let wx3b = exp2(( 4.0 - sx) * ( 4.0 - sx) * nk);

    let uxw = max(vec4<f32>(wx0a + wx0b, wx1a + wx1b, wx2a + wx2b, wx3a + wx3b), vec4<f32>(1e-6));
    let uxo = (vec4<f32>(-3.0, -1.0, 1.0, 3.0) + vec4<f32>(wx0b, wx1b, wx2b, wx3b) / uxw - vec4<f32>(sx)) * inv;

    let sy = st.y;
    let wy0a = exp2((-3.0 - sy) * (-3.0 - sy) * nk);
    let wy0b = exp2((-2.0 - sy) * (-2.0 - sy) * nk);
    let wy1a = exp2((-1.0 - sy) * (-1.0 - sy) * nk);
    let wy1b = exp2(( 0.0 - sy) * ( 0.0 - sy) * nk);
    let wy2a = exp2(( 1.0 - sy) * ( 1.0 - sy) * nk);
    let wy2b = exp2(( 2.0 - sy) * ( 2.0 - sy) * nk);
    let wy3a = exp2(( 3.0 - sy) * ( 3.0 - sy) * nk);
    let wy3b = exp2(( 4.0 - sy) * ( 4.0 - sy) * nk);

    let uyw = max(vec4<f32>(wy0a + wy0b, wy1a + wy1b, wy2a + wy2b, wy3a + wy3b), vec4<f32>(1e-6));
    let uyo = (vec4<f32>(-3.0, -1.0, 1.0, 3.0) + vec4<f32>(wy0b, wy1b, wy2b, wy3b) / uyw - vec4<f32>(sy)) * inv;

    var sum = 0.0;
    sum += uyw.x * (
        uxw.x * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.x, uyo.x), depth + uxo.x * dz_duv.x + uyo.x * dz_duv.y) +
        uxw.y * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.y, uyo.x), depth + uxo.y * dz_duv.x + uyo.x * dz_duv.y) +
        uxw.z * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.z, uyo.x), depth + uxo.z * dz_duv.x + uyo.x * dz_duv.y) +
        uxw.w * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.w, uyo.x), depth + uxo.w * dz_duv.x + uyo.x * dz_duv.y)
    );
    sum += uyw.y * (
        uxw.x * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.x, uyo.y), depth + uxo.x * dz_duv.x + uyo.y * dz_duv.y) +
        uxw.y * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.y, uyo.y), depth + uxo.y * dz_duv.x + uyo.y * dz_duv.y) +
        uxw.z * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.z, uyo.y), depth + uxo.z * dz_duv.x + uyo.y * dz_duv.y) +
        uxw.w * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.w, uyo.y), depth + uxo.w * dz_duv.x + uyo.y * dz_duv.y)
    );
    sum += uyw.z * (
        uxw.x * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.x, uyo.z), depth + uxo.x * dz_duv.x + uyo.z * dz_duv.y) +
        uxw.y * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.y, uyo.z), depth + uxo.y * dz_duv.x + uyo.z * dz_duv.y) +
        uxw.z * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.z, uyo.z), depth + uxo.z * dz_duv.x + uyo.z * dz_duv.y) +
        uxw.w * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.w, uyo.z), depth + uxo.w * dz_duv.x + uyo.z * dz_duv.y)
    );
    sum += uyw.w * (
        uxw.x * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.x, uyo.w), depth + uxo.x * dz_duv.x + uyo.w * dz_duv.y) +
        uxw.y * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.y, uyo.w), depth + uxo.y * dz_duv.x + uyo.w * dz_duv.y) +
        uxw.z * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.z, uyo.w), depth + uxo.z * dz_duv.x + uyo.w * dz_duv.y) +
        uxw.w * textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(uxo.w, uyo.w), depth + uxo.w * dz_duv.x + uyo.w * dz_duv.y)
    );

    let w_total = (uxw.x + uxw.y + uxw.z + uxw.w) * (uyw.x + uyw.y + uyw.z + uyw.w);
    return sum / max(w_total, 1e-6);
}

// Noise-Free Contact-Hardening PCSS with Castaño 5x5 tent + separable B-spline 4x4 PCF & analytic RPDB!
// Eliminates halftone stippling/comb artifacts when rendering single-frame native 4K without TAA.
fn sample_shadow_pcss_near(
    proj: vec3<f32>,
    n_dot_l: f32,
    dz_duv: vec2<f32>,
    z_span: f32,
    texel_world: f32,
    map_res: f32,
    _frag_xy: vec2<f32>,
) -> f32 {
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, -proj.y * 0.5 + 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let bias_world = texel_world * mix(0.15, 0.36, slope);
    let depth = proj.z - bias_world / max(z_span, 1.0);

    if (globals.light_dir.w < 0.5) {
        return textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv, depth);
    }

    let inv_res = 1.0 / map_res;

    if (SHADOW_FILTER_MODE == 0u) {
        let r = inv_res * 0.65;
        let s0 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r, -r), depth);
        let s1 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r, -r), depth);
        let s2 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r,  r), depth);
        let s3 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r,  r), depth);
        return (s0 + s1 + s2 + s3) * 0.25;
    }

    // Fast two-ring early-out (flat lit/shadowed pixels exit in 5-9 hardware-bilinear taps)
    let r_in = inv_res * select(2.2, 2.6, SHADOW_FILTER_MODE >= 2u);
    let c0 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv, depth);
    let t_in = r_in * 0.7071;
    let dx_in = t_in * dz_duv.x;
    let dy_in = t_in * dz_duv.y;
    let c1 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( t_in,  t_in), depth + dx_in + dy_in);
    let c2 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-t_in,  t_in), depth - dx_in + dy_in);
    let c3 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( t_in, -t_in), depth + dx_in - dy_in);
    let c4 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-t_in, -t_in), depth - dx_in - dy_in);
    let edge_in = c0 + c1 + c2 + c3 + c4;
    if (edge_in >= 4.995 || edge_in <= 0.005) {
        let r_out = inv_res * select(3.0, 4.8, SHADOW_FILTER_MODE >= 2u);
        let dx_o = r_out * dz_duv.x;
        let dy_o = r_out * dz_duv.y;
        let o0 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r_out, 0.0), depth + dx_o);
        let o1 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r_out, 0.0), depth - dx_o);
        let o2 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(0.0,  r_out), depth + dy_o);
        let o3 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(0.0, -r_out), depth - dy_o);
        let edge_out = o0 + o1 + o2 + o3;
        if (edge_in >= 4.995 && edge_out >= 3.995) { return 1.0; }
        if (edge_in <= 0.005 && edge_out <= 0.005) { return 0.0; }
    }

    if (SHADOW_FILTER_MODE == 1u) {
        return sample_shadow_pcf_5x5_near(uv, depth, dz_duv, map_res);
    }

    // Deterministic fixed-pattern 8-tap blocker distance estimate (zero random jumps across edges!)
    let max_i = i32(map_res) - 1;
    let b_rad = inv_res * 3.5;
    let b8 = BLOCKER_8;
    var b_sum = 0.0;
    var b_cnt = 0.0;
    for (var i = 0; i < 8; i++) {
        let off = b8[i] * b_rad;
        let suv = uv + off;
        let tx = vec2<i32>(clamp(i32(suv.x * map_res), 0, max_i), clamp(i32(suv.y * map_res), 0, max_i));
        let sd = textureLoad(shadow_map_0, tx, 0);
        let d_ref = depth + dot(off, dz_duv);
        if (sd < d_ref) {
            b_sum += (d_ref - sd);
            b_cnt += 1.0;
        }
    }
    let blk_w = smoothstep(0.0, 2.5, b_cnt);
    let avg_blk_m = select(0.0, (b_sum / b_cnt) * z_span, b_cnt > 0.0);
    // Smooth gap-free Gaussian penumbra sigma in texels: ~1.02 tex at contact (eliminates 4K diagonal
    // stair-stepping at 31.7/36.6 deg) scaling gently to ~1.26-1.36 tex at distance.
    let max_sigma = select(1.26, 1.36, SHADOW_FILTER_MODE >= 3u);
    let sigma = clamp(1.02 + blk_w * avg_blk_m * 0.045, 1.02, max_sigma);
    return sample_shadow_pcf_gauss4x4_near(uv, depth, dz_duv, map_res, sigma);
}

// Noise-free Castaño 9-tap bilinear 5x5 tent PCF for Cascade 1 far shadows.
fn sample_shadow_far(proj: vec3<f32>, n_dot_l: f32, dz_duv: vec2<f32>, z_span: f32, texel_world: f32, _frag_xy: vec2<f32>) -> f32 {
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, -proj.y * 0.5 + 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let bias = (texel_world * mix(0.42, 1.05, slope)) / max(z_span, 1.0);
    let depth = proj.z - bias;
    if (globals.light_dir.w < 0.5) {
        return textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv, depth);
    }
    let inv_res = globals.env_box_min.w;
    let r = inv_res * 2.2;
    let c0 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv, depth);
    let s1 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>( r,  r), depth + r * (dz_duv.x + dz_duv.y));
    let s2 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(-r,  r), depth + r * (-dz_duv.x + dz_duv.y));
    let s3 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>( r, -r), depth + r * (dz_duv.x - dz_duv.y));
    let s4 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(-r, -r), depth + r * (-dz_duv.x - dz_duv.y));
    let es = c0 + s1 + s2 + s3 + s4;
    if (es >= 4.995) { return 1.0; }
    if (es <= 0.005) { return 0.0; }
    return sample_shadow_pcf_5x5_far(uv, depth, dz_duv, inv_res);
}

fn sample_shadow_csm(world_pos: vec3<f32>, n_base: vec3<f32>, n_dot_l: f32, frag_xy: vec2<f32>) -> f32 {
    let inv_res_0 = globals.sky_horizon.w;
    let inv_res_1 = max(globals.env_box_min.w, 1e-6);
    let map_res_0 = 1.0 / max(inv_res_0, 1e-6);
    let texel_0 = (2.0 * globals.shadow_params.z) * inv_res_0;
    let texel_1 = (2.0 * globals.shadow_params.w) * inv_res_1;
    var dz_duv_0 = vec2<f32>(0.0);
    if (SHADOW_FILTER_MODE > 0u) {
        dz_duv_0 = compute_receiver_dz_duv(globals.light_view_proj_0, n_base, globals.shadow_params.z, globals.shadow_params.x);
    }

    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let wp0 = world_pos + n_base * (texel_0 * mix(0.14, 0.36, slope));
    let p0 = globals.light_view_proj_0 * vec4<f32>(wp0, 1.0);
    let proj0 = p0.xyz / p0.w;
    let edge0 = max(abs(proj0.x), abs(proj0.y));
    if (edge0 <= 0.90) {
        return sample_shadow_pcss_near(proj0, n_dot_l, dz_duv_0, globals.shadow_params.x, texel_0, map_res_0, frag_xy);
    }
    let dz_duv_1 = compute_receiver_dz_duv(globals.light_view_proj_1, n_base, globals.shadow_params.w, globals.shadow_params.y);
    let wp1 = world_pos + n_base * (texel_1 * mix(0.32, 1.15, slope));
    let p1 = globals.light_view_proj_1 * vec4<f32>(wp1, 1.0);
    let proj1 = p1.xyz / p1.w;
    let s1 = sample_shadow_far(proj1, n_dot_l, dz_duv_1, globals.shadow_params.y, texel_1, frag_xy);
    if (edge0 >= 0.98) {
        return s1;
    }
    let s0 = sample_shadow_pcss_near(proj0, n_dot_l, dz_duv_0, globals.shadow_params.x, texel_0, map_res_0, frag_xy);
    let t = smoothstep(0.90, 0.98, edge0);
    return mix(s0, s1, t);
}

// Physically inspired Rayleigh + Henyey-Greenstein Mie daylight atmosphere
fn eval_sky(dir: vec3<f32>, include_sun: bool) -> vec3<f32> {
    let d = normalize(dir);
    let l = normalize(globals.light_dir.xyz);
    let mu = max(dot(d, l), 0.0);
    let elev = clamp(d.y, 0.0, 1.0);
    let horizon_mix = pow(1.0 - pow(elev, 0.72), 2.1);
    let hor_luma = dot(globals.sky_horizon.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let hor_nat = mix(vec3<f32>(hor_luma), globals.sky_horizon.xyz, 0.62) * 1.18;
    let zen_luma = dot(globals.sky_zenith.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let zen_nat = mix(vec3<f32>(zen_luma), globals.sky_zenith.xyz, 0.85) * 1.12;
    let sun_scale = clamp(globals.light_color.w / 13.5, 0.0, 4.0);
    let amb_scale_n = clamp(globals.ambient_sky.w / 0.26, 0.0, 4.0);
    let dome_scale = clamp(amb_scale_n * 0.72 + sun_scale * 0.28, 0.0, 4.0);
    var col = mix(zen_nat, hor_nat, horizon_mix) * dome_scale;

    let g = 0.76;
    let g2 = g * g;
    let hg = (1.0 - g2) / max(4.0 * PI * pow(1.0 + g2 - 2.0 * g * mu, 1.5), 0.02);
    col += globals.light_color.xyz * (hg * mix(0.06, 0.22, horizon_mix) * 2.2 * sun_scale);

    if (d.y < 0.0) {
        let gd = clamp(-d.y * 2.6, 0.0, 1.0);
        let floor_haze = max(globals.fog_color.xyz * 0.55, globals.ambient_ground.xyz * 1.10) * dome_scale;
        col = mix(hor_nat * 0.86 * dome_scale, floor_haze, gd);
    }
    if (include_sun) {
        let sun_glow = pow(mu, 16.0) * 0.45;
        let sun_halo = pow(mu, 160.0) * 1.65;
        let sun_disk = smoothstep(0.9987, 0.99945, mu) * 11.0;
        col += globals.light_color.xyz * ((sun_glow + sun_halo + sun_disk) * sun_scale);
    }
    return clamp(col * 1.85, vec3<f32>(0.0), vec3<f32>(16.0));
}

fn perturb_normal_tbn(n: vec3<f32>, world_pos: vec3<f32>, uv: vec2<f32>, map_n: vec3<f32>) -> vec3<f32> {
    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let max_len = max(dot(t, t), dot(b, b));
    if (max_len < 1e-8) {
        return n;
    }
    let invmax = inverseSqrt(max_len);
    let tbn = mat3x3<f32>(t * invmax, b * invmax, n);
    return normalize(tbn * map_n);
}

fn eval_sh(n: vec3<f32>) -> vec3<f32> {
    let col = globals.env_sh[0].xyz
            + globals.env_sh[1].xyz * n.y
            + globals.env_sh[2].xyz * n.z
            + globals.env_sh[3].xyz * n.x
            + globals.env_sh[4].xyz * (n.x * n.y)
            + globals.env_sh[5].xyz * (n.y * n.z)
            + globals.env_sh[6].xyz * (3.0 * n.z * n.z - 1.0)
            + globals.env_sh[7].xyz * (n.x * n.z)
            + globals.env_sh[8].xyz * (n.x * n.x - n.y * n.y);
    return max(col, vec3<f32>(0.002));
}

fn sample_irrad_vol(wp: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let bmin = globals.irrad_min.xyz;
    let bmax = globals.irrad_max.xyz;
    let span = max(bmax - bmin, vec3<f32>(0.1));
    let uvw = clamp((wp - bmin) / span, vec3<f32>(0.02), vec3<f32>(0.98));
    let z_local = (clamp(uvw.z, 0.0, 1.0) * 8.0 + 0.5) / 54.0;
    let n2 = n * n;
    let fx = select(1.0, 0.0, n.x >= 0.0);
    let fy = select(3.0, 2.0, n.y >= 0.0);
    let fz = select(5.0, 4.0, n.z >= 0.0);
    let cx = textureSampleLevel(irrad_vol, env_sampler, vec3<f32>(uvw.x, uvw.y, fx * (9.0 / 54.0) + z_local), 0.0).rgb;
    let cy = textureSampleLevel(irrad_vol, env_sampler, vec3<f32>(uvw.x, uvw.y, fy * (9.0 / 54.0) + z_local), 0.0).rgb;
    let cz = textureSampleLevel(irrad_vol, env_sampler, vec3<f32>(uvw.x, uvw.y, fz * (9.0 / 54.0) + z_local), 0.0).rgb;
    return max(n2.x * cx + n2.y * cy + n2.z * cz, vec3<f32>(0.01));
}

fn parallax_correct_dir(wp: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
    if (globals.env_probe_pos.w < 0.5) {
        return r;
    }
    let bmin = globals.env_box_min.xyz;
    let bmax = globals.env_box_max.xyz;
    let safe_r = vec3<f32>(
        select(r.x, select(-1e-5, 1e-5, r.x >= 0.0), abs(r.x) < 1e-5),
        select(r.y, select(-1e-5, 1e-5, r.y >= 0.0), abs(r.y) < 1e-5),
        select(r.z, select(-1e-5, 1e-5, r.z >= 0.0), abs(r.z) < 1e-5),
    );
    let inv_r = vec3<f32>(1.0) / safe_r;
    let t1 = (bmax - wp) * inv_r;
    let t2 = (bmin - wp) * inv_r;
    let tmax = max(t1, t2);
    let t = min(min(tmax.x, tmax.y), tmax.z);
    if (t <= 0.0) {
        return r;
    }
    let hit = wp + r * t;
    return normalize(hit - globals.env_probe_pos.xyz);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n_base = normalize(in.world_normal);
    var n_geom = n_base;
    var metallic = in.base_color.w;
    var roughness = clamp(in.emissive.w, 0.015, 1.0);
    var emissive = in.emissive.xyz;
    var albedo = in.base_color.xyz;
    let is_textured = in.checker.w < -0.5;
    let is_emissive = dot(emissive, emissive) > 0.05;
    var clearcoat = 0.0;
    var tile_grout = 0.0;

    if (is_textured) {
        let tex_a = textureSample(albedo_tex, mat_samp, in.uv).rgb;
        let tex_mr = textureSample(mr_tex, mat_samp, in.uv);
        let tex_n = textureSample(normal_tex, mat_samp, in.uv).xyz * 2.0 - 1.0;
        let tex_e = textureSample(emissive_tex, mat_samp, in.uv).rgb;
        albedo = albedo * tex_a;
        roughness = clamp(roughness * tex_mr.g, 0.04, 1.0);
        metallic = clamp(metallic * tex_mr.b, 0.0, 1.0);
        emissive = emissive * tex_e;
        n_geom = perturb_normal_tbn(n_base, in.world_pos, in.uv, tex_n);
    } else if (in.checker.w > 0.0) {
        // Rectified glazed architectural porcelain tile: hairline grout, subtle micro-chamfer, gentle slab tilt
        let s = in.checker.w;
        let xz = in.world_pos.xz;
        let cell = floor(xz * s);
        let tile_hash = hash21(cell * 1.37 + vec2<f32>(4.1, 9.7));
        let tile_hash2 = hash21(cell * 2.13 + vec2<f32>(-7.3, 3.9));
        let stone_grain = value_noise(xz * vec2<f32>(2.4, 3.1) + vec2<f32>(tile_hash * 4.0, tile_hash2 * 4.0));
        let pattern = ((cell.x + cell.y) % 2.0 + 2.0) % 2.0;
        let base_col = mix(albedo, in.checker.xyz, step(0.5, pattern));
        let sf = fract(xz * s) - 0.5;
        let fp = abs(sf);
        let fw = max(fwidth(xz.x * s), fwidth(xz.y * s));
        let grout = smoothstep(0.479 - fw, 0.494 + fw * 0.5, max(fp.x, fp.y));
        tile_grout = grout;
        let stone_var = mix(0.955, 1.045, stone_grain) * mix(0.95, 1.05, tile_hash);
        albedo = mix(base_col * stone_var, base_col * 0.36, grout * 0.90);
        roughness = clamp(roughness + (tile_hash - 0.5) * 0.06 + (stone_grain - 0.5) * 0.03 + grout * 0.56, 0.06, 0.96);
        if (n_base.y > 0.7) {
            clearcoat = (1.0 - grout) * clamp(1.0 - roughness * 2.0, 0.0, 0.62);
            if (fw < 0.14) {
                let bx = smoothstep(0.458, 0.489, fp.x) * sign(sf.x);
                let bz = smoothstep(0.458, 0.489, fp.y) * sign(sf.y);
                let bevel = vec2<f32>(bx, bz) * (1.0 - grout) * 0.062;
                let tilt = vec2<f32>(tile_hash - 0.5, tile_hash2 - 0.5) * 0.006 * (1.0 - grout);
                n_geom = normalize(n_geom + vec3<f32>(-bevel.x + tilt.x, 0.0, -bevel.y + tilt.y));
            }
        }
    } else if (!is_emissive) {
        // Ultra-cheap zero-VRAM analytical PBR breakup (natural timber, smooth architectural plaster, brushed metal)
        let abs_n = abs(n_base);
        var grain_uv = in.world_pos.xz;
        if (abs_n.x > abs_n.y && abs_n.x > abs_n.z) {
            grain_uv = in.world_pos.zy;
        } else if (abs_n.z > abs_n.y) {
            grain_uv = in.world_pos.xy;
        }
        // Strict brown-timber hue test (NEVER matches crimson painted walls or bright terracotta!)
        let is_wood = metallic < 0.1
            && albedo.r > 0.015 && albedo.r < 0.38
            && albedo.g > 0.008 && albedo.g > albedo.b * 1.25
            && albedo.r > albedo.g * 1.35 && albedo.r < albedo.g * 3.1
            && roughness > 0.28 && roughness < 0.76;
        if (is_wood) {
            // Subtle straight-grained oak/walnut finish (bench, door leaf, dark plinth)
            let is_horiz = abs_n.y > 0.7;
            let u_along = select(grain_uv.y, grain_uv.x, is_horiz);
            let v_across = select(grain_uv.x, grain_uv.y, is_horiz);
            let warp = value_noise(vec2<f32>(u_along * 0.65, v_across * 5.2));
            let fibers = 0.5 + 0.5 * sin(v_across * 34.0 + warp * 2.4 + u_along * 0.4);
            let g_mix = fibers * 0.55 + warp * 0.45;
            albedo = albedo * mix(0.90, 1.09, g_mix);
            roughness = clamp(roughness + (0.5 - g_mix) * 0.10, 0.20, 0.88);
            let g_grad = (g_mix - 0.5) * 0.018;
            n_geom = normalize(n_geom + vec3<f32>(g_grad * (1.0 - abs_n.x), g_grad * (1.0 - abs_n.y), g_grad * (1.0 - abs_n.z)));
        } else if (metallic > 0.5 && roughness > 0.12) {
            let brush = value_noise(vec2<f32>(grain_uv.x * 26.0, in.world_pos.y * 150.0));
            albedo = albedo * mix(0.985, 1.015, brush);
            roughness = clamp(roughness + (brush - 0.5) * 0.048, 0.06, 0.96);
        } else if (metallic > 0.5) {
            roughness = clamp(roughness, 0.015, 0.98);
        } else {
            // Single-pass smooth painted plaster / concrete breakup (saves 4 hashes/pixel at 4K!)
            let p_g = value_noise_grad(grain_uv * 3.8);
            let var_amt = select(0.020, 0.032, roughness > 0.55);
            albedo = albedo * mix(1.0 - var_amt, 1.0 + var_amt, p_g.x);
            roughness = clamp(roughness + (p_g.x - 0.5) * 0.042, 0.04, 0.98);
            if (roughness > 0.54) {
                let cam_d = length(globals.camera_pos.xyz - in.world_pos);
                if (cam_d < 14.0) {
                    let fade = (1.0 - smoothstep(4.5, 14.0, cam_d)) * 0.019;
                    let gx = p_g.y * fade;
                    let gy = p_g.z * fade;
                    if (abs_n.x > abs_n.y && abs_n.x > abs_n.z) {
                        n_geom = normalize(n_geom + vec3<f32>(0.0, -gy, -gx));
                    } else if (abs_n.z > abs_n.y) {
                        n_geom = normalize(n_geom + vec3<f32>(-gx, -gy, 0.0));
                    } else {
                        n_geom = normalize(n_geom + vec3<f32>(-gx, 0.0, -gy));
                    }
                }
            }
        }
    }

    // Geometric specular anti-aliasing (Toksvig-style) prevents harsh edge sparkles without blurring mirrors
    let dndx = dpdx(n_geom);
    let dndy = dpdy(n_geom);
    let n_var = max(dot(dndx, dndx), dot(dndy, dndy));
    let aa_var = select(min(n_var * 0.50, 0.18), min(n_var * 0.10, 0.03), metallic > 0.5 && roughness < 0.14);
    roughness = clamp(sqrt(roughness * roughness + aa_var), 0.015, 1.0);

    let v = normalize(globals.camera_pos.xyz - in.world_pos);
    let l = normalize(globals.light_dir.xyz);
    let n_dot_v = max(dot(n_geom, v), 0.001);
    let n_dot_l = max(dot(n_geom, l), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // Directional sun + fast early-out PCSS-lite CSM shadows
    let sun_rad = globals.light_color.xyz * globals.light_color.w;
    var shadow = 0.0;
    var direct = vec3<f32>(0.0);
    if (n_dot_l > 0.001 && dot(n_base, l) > -0.02) {
        shadow = sample_shadow_csm(in.world_pos, n_base, max(dot(n_base, l), 0.0), in.clip_pos.xy);
        direct = eval_pbr_light(n_geom, v, l, sun_rad, albedo, metallic, max(roughness, 0.025), f0, clearcoat) * shadow;
    }

    // Dynamic Point Lights: Karis windowed inverse-square + floor-bounce GI + glossy glint
    var indirect_bounce = vec3<f32>(0.0);
    let pl_count = i32(globals.fog_color.w);
    let refl = reflect(-v, n_geom);
    var local_spec_env = vec3<f32>(0.0);
    for (var i = 0; i < pl_count; i++) {
        let pl = globals.point_lights[i];
        let to_pl = pl.pos_range.xyz - in.world_pos;
        let dist2 = dot(to_pl, to_pl);
        let range = max(pl.pos_range.w, 0.01);
        let range2 = range * range;
        if (dist2 < range2) {
            let inv_d = inverseSqrt(max(dist2, 1e-6));
            let pl_dir = to_pl * inv_d;
            let pl_ndotl = dot(n_geom, pl_dir);
            var spot_atten = 1.0;
            let sdir_len2 = dot(pl.spot_dir_inner.xyz, pl.spot_dir_inner.xyz);
            if (sdir_len2 > 0.25) {
                let cos_beta = dot(-pl_dir, normalize(pl.spot_dir_inner.xyz));
                let cos_in = pl.spot_dir_inner.w;
                let cos_out = pl.spot_params.x;
                let s = clamp((cos_beta - cos_out) / max(cos_in - cos_out, 0.001), 0.0, 1.0);
                spot_atten = s * s * pl.spot_params.y;
                if (spot_atten <= 0.001) {
                    continue;
                }
            }
            let d_ratio = dist2 / range2;
            let w = clamp(1.0 - d_ratio * d_ratio, 0.0, 1.0);
            let atten = ((w * w) / (dist2 + 0.36)) * spot_atten;
            let rad = pl.color_intensity.xyz * (pl.color_intensity.w * 1.85) * atten;
            if (pl_ndotl > 0.0) {
                direct += eval_pbr_light(n_geom, v, pl_dir, rad, albedo, metallic, roughness, f0, clearcoat);
            }
            let floor_bounce_dir = normalize(vec3<f32>(-pl_dir.x, abs(pl_dir.y) * 0.45 + 0.72, -pl_dir.z));
            let bounce_facing = clamp(dot(n_geom, floor_bounce_dir), 0.0, 1.0);
            let height_fade = exp(-max(in.world_pos.y, 0.0) * 0.14);
            indirect_bounce += rad * max(albedo, vec3<f32>(0.08)) * (1.0 - metallic * 0.55) * (0.20 + 0.80 * bounce_facing) * w * height_fade * 0.28;
            let r_align = pow(max(dot(refl, pl_dir), 0.0), mix(18.0, 2.5, roughness));
            local_spec_env += rad * r_align * (0.28 * (1.0 - roughness * 0.6));
        }
    }

    // Split-Sum IBL + Fdez-Agüera Multi-Scattering GGX + Real-Time Planar Floor Reflection!
    let env_max_mip = max(globals.irrad_max.w, 1.0);
    let r_probe = parallax_correct_dir(in.world_pos, refl);
    var prefiltered = textureSampleLevel(env_cube, env_sampler, r_probe, roughness * env_max_mip).rgb;
    let is_planar_floor = in.checker.w > 0.0 && n_base.y > 0.9 && abs(in.world_pos.y) < 0.15 && globals.camera_pos.w > 1.5;
    var planar_uv = vec2<f32>(0.5);
    var planar_edge = 0.0;
    if (is_planar_floor) {
        // Exact Y-mirrored camera maps floor point P to (u_real, 1 - v_real); +camera_up maps to +v'.
        let raw_puv = vec2<f32>(in.clip_pos.x * globals.camera_right.w, 1.0 - in.clip_pos.y * globals.camera_up.w);
        let dr = refl - reflect(-v, n_base);
        let p_off_raw = vec2<f32>(dot(dr, globals.camera_right.xyz), dot(dr, globals.camera_up.xyz)) * (0.018 * (1.0 - tile_grout));
        let p_off = clamp(p_off_raw, vec2<f32>(-0.008), vec2<f32>(0.008));
        planar_uv = clamp(raw_puv + p_off, vec2<f32>(0.002), vec2<f32>(0.998));
        let p_lod = clamp(roughness * 4.5, 0.0, 2.8);
        let planar_col = textureSampleLevel(planar_tex, env_sampler, planar_uv, p_lod).rgb;
        planar_edge = smoothstep(0.0, 0.025, min(min(planar_uv.x, 1.0 - planar_uv.x), min(planar_uv.y, 1.0 - planar_uv.y)));
        prefiltered = mix(prefiltered, planar_col, planar_edge);
    }
    let brdf = textureSampleLevel(brdf_lut, env_sampler, vec2<f32>(n_dot_v, roughness), 0.0).rg;

    let env_fres = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    let kd_amb = (vec3<f32>(1.0) - env_fres) * (1.0 - metallic);
    let sun_scale = clamp(globals.light_color.w / 13.5, 0.0, 4.0);
    let amb_scale = max(globals.ambient_sky.w, 0.0);
    let amb_scale_n = clamp(globals.ambient_sky.w / 0.26, 0.0, 4.0);
    let enclosed_t = globals.env_probe_pos.w;
    let side_mask = clamp(1.0 - abs(n_geom.y), 0.0, 1.0);
    let height_ao = mix(1.0, mix(0.74, 1.0, smoothstep(-0.05, 1.25, in.world_pos.y)), side_mask);

    // Skip 3x 3D irrad_vol reads & SH math on pure mirrors (chrome sphere -> kd_amb ≈ 0!)
    var ambient_diff = vec3<f32>(0.0);
    if (metallic < 0.96) {
        let hemi = n_geom.y * 0.5 + 0.5;
        let asky_luma = dot(globals.ambient_sky.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Real daylight sky dome is airy cool-white overhead with warm sunlit ground bounce in exterior shadows
        let sky_nat = mix(vec3<f32>(asky_luma), globals.ambient_sky.xyz, 0.42);
        let sky_fill = mix(sky_nat * 0.95, sky_nat * 1.95, hemi);
        let gnd_luma = dot(globals.ambient_ground.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
        let gnd_nat = mix(vec3<f32>(gnd_luma), globals.ambient_ground.xyz, 0.45);
        let ground_fill = mix(gnd_nat * 2.15, gnd_nat * 0.65, hemi);
        let sky_gi = sky_fill + ground_fill * 0.85;

        let sun_elev = clamp(l.y, 0.0, 1.0);
        let bounce_dir = clamp(0.84 - n_geom.y * 0.40, 0.0, 1.0);
        let wall_scatter = clamp(1.0 - max(dot(n_geom, l), 0.0), 0.42, 1.0);
        let ground_tint = mix(vec3<f32>(0.68, 0.62, 0.54), clamp(gnd_nat * 2.2, vec3<f32>(0.0), vec3<f32>(1.0)), 0.35);
        let sun_bounce = globals.light_color.xyz * globals.light_color.w * sun_elev * ground_tint * 0.145 * bounce_dir * wall_scatter;

        // Smooth room-AABB mask: exterior ground/walls MUST receive open-sky GI, never clamped interior GI!
        let bmin = globals.env_box_min.xyz - vec3<f32>(0.25);
        let bmax = globals.env_box_max.xyz + vec3<f32>(0.25);
        let d_out = max(max(bmin - in.world_pos, in.world_pos - bmax), vec3<f32>(0.0));
        let dist_outside = length(d_out);
        let in_room = enclosed_t * (1.0 - smoothstep(0.0, 0.90, dist_outside));

        let sh_raw = eval_sh(n_geom);
        let sh_l = dot(sh_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
        let sh_irr = mix(vec3<f32>(sh_l), sh_raw, 0.58);
        let down_facing = clamp(-n_geom.y * 0.5 + 0.5, 0.0, 1.0);
        let up_facing = clamp(n_geom.y * 0.5 + 0.5, 0.0, 1.0);
        let portal_facing = clamp(dot(n_geom, l) * 0.5 + 0.5, 0.0, 1.0);
        let floor_bounce_col = globals.light_color.xyz * ((0.068 * down_facing + 0.032 * portal_facing + 0.016) * sun_scale);
        let sky_portal_col = sky_nat * ((0.026 * up_facing + 0.012 * portal_facing) * amb_scale_n);
        var sh_indoor = sh_irr * 1.12 + floor_bounce_col + sky_portal_col;
        if (globals.irrad_min.w > 0.5 && metallic < 0.88 && in_room > 0.01) {
            let vol_raw = sample_irrad_vol(in.world_pos + n_geom * 0.25, n_geom);
            let vol_l = dot(vol_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
            // Preserve rich 92% saturation from our true 3-bounce spatial radiosity volume!
            let vol_irr = mix(vec3<f32>(vol_l), vol_raw, 0.92);
            sh_indoor = mix(sh_indoor, vol_irr * 1.24 + floor_bounce_col * 0.16, 0.80);
        }

        let outdoor_irr = sky_gi * max(amb_scale, 0.20) * 1.32 + sun_bounce;
        let diff_irr = mix(outdoor_irr, sh_indoor, in_room);
        ambient_diff = kd_amb * albedo * diff_irr * height_ao;
    }

    // Energy-conserving Fdez-Agüera multi-scattering GGX specular IBL
    let spec_energy = eval_ibl_energy(f0, brdf, n_dot_v, roughness);
    let ibl_spec_scale = mix(0.72 + amb_scale * 0.50, 1.02, enclosed_t);

    // Clearcoat IBL reflection (Filament energy-conserving dielectric glaze over base layer)
    var cc_ibl = vec3<f32>(0.0);
    var cc_f = 0.0;
    if (clearcoat > 0.01) {
        var cc_pref = select(
            textureSampleLevel(env_cube, env_sampler, r_probe, 0.10 * env_max_mip).rgb,
            prefiltered,
            roughness < 0.20,
        );
        if (is_planar_floor) {
            let cc_planar = textureSampleLevel(planar_tex, env_sampler, planar_uv, 0.18).rgb;
            cc_pref = mix(cc_pref, cc_planar, planar_edge);
        }
        cc_f = fresnel_schlick(n_dot_v, vec3<f32>(0.04)).x * clearcoat;
        cc_ibl = cc_pref * cc_f;
    }

    let cc_atten = 1.0 - cc_f;
    ambient_diff = ambient_diff * cc_atten;
    let spec_ao = clamp(mix(1.0, height_ao, roughness * 0.65), 0.55, 1.0);
    let ambient_spec = ((prefiltered * spec_energy * ibl_spec_scale + local_spec_env * env_fres) * cc_atten + cc_ibl) * spec_ao;

    // Subtle micro-bevel glint on sharp architectural edges (suppressed on smooth metals)
    let edge_curv = clamp((length(dndx) + length(dndy)) * 0.34, 0.0, 0.38);
    let edge_glint = edge_curv * (1.0 - roughness * 0.62) * (1.0 - metallic * 0.85) * mix(0.20, 0.07, enclosed_t) * (globals.sky_horizon.xyz + globals.light_color.xyz * shadow * 0.52);

    let rim_mask = (1.0 - enclosed_t) * (1.0 - metallic);
    let rim = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.4) * 0.14 * (1.0 - roughness * 0.52) * rim_mask;
    let rim_col = mix(globals.sky_horizon.xyz * 1.05, globals.light_color.xyz * 0.70, max(dot(refl, l), 0.0) * shadow) * rim;

    var final_emissive = emissive;
    if (is_emissive && !is_textured && in.checker.w <= 0.0) {
        let peak = max(max(emissive.r, emissive.g), max(emissive.b, 0.001));
        let core_t = pow(n_dot_v, 2.8);
        let white_hot = vec3<f32>(1.0, 0.99, 0.97) * peak * 1.08;
        let tinted = mix(emissive, white_hot, core_t * 0.30);
        final_emissive = tinted * mix(0.76, 1.38, core_t);
    }

    var color = direct + indirect_bounce + ambient_diff + ambient_spec + rim_col + edge_glint + final_emissive;

    // Height-attenuated atmospheric aerial perspective with forward Mie sun scattering
    let dist = length(globals.camera_pos.xyz - in.world_pos);
    let height_haze = exp(-max(in.world_pos.y, 0.0) * 0.040);
    let fog_dist = max(dist - 18.0, 0.0) * globals.sky_zenith.w * mix(0.52, 1.18, height_haze);
    let fog_factor = 1.0 - exp(-pow(fog_dist, 1.55));
    let fog_l = dot(globals.fog_color.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let fog_nat = mix(vec3<f32>(fog_l), globals.fog_color.xyz, 0.56);
    let mie_scatter = pow(max(dot(-v, l), 0.0), 6.0) * 0.30;
    let fog_tint = mix(fog_nat, mix(vec3<f32>(fog_l), globals.sky_horizon.xyz, 0.55) * 0.90, clamp(in.world_pos.y * 0.03, 0.0, 0.60))
        + globals.light_color.xyz * mie_scatter;
    color = mix(color, fog_tint, clamp(fog_factor, 0.0, 0.84));
    let refl_mask = select(clamp((1.0 - roughness) * mix(0.42, 1.0, metallic + 0.06), 0.0, 1.0), 0.0, is_emissive);
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(16.0)), refl_mask);
}

// --- Procedural Atmospheric Sky Dome ---
struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) idx: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: SkyOut;
    out.clip_pos = vec4<f32>(pos[idx], 0.9999, 1.0);
    out.ndc = pos[idx];
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far_pt = globals.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(far_pt.xyz / far_pt.w - globals.camera_pos.xyz);
    return vec4<f32>(eval_sky(dir, true), 0.0);
}

// --- Crisp High-Definition Glowing Energy Spark Billboards ---
struct ParticleIn {
    @location(0) corner: vec2<f32>,
    @location(1) inst_pos_size: vec4<f32>,
    @location(2) inst_color: vec4<f32>,
};

struct ParticleOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_particle(in: ParticleIn) -> ParticleOut {
    let sz = in.inst_pos_size.w * 0.56;
    let world = in.inst_pos_size.xyz
        + globals.camera_right.xyz * (in.corner.x * sz)
        + globals.camera_up.xyz * (in.corner.y * sz);
    var out: ParticleOut;
    out.clip_pos = globals.view_proj * vec4<f32>(world, 1.0);
    out.uv = in.corner;
    out.color = in.inst_color;
    return out;
}

@fragment
fn fs_particle(in: ParticleOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.uv, in.uv);
    let d = sqrt(d2);
    let mask = smoothstep(1.0, 0.52, d);
    let core = exp(-d2 * 30.0);
    let halo = exp(-d2 * 8.5) * 0.42;
    let a = clamp((core + halo) * mask, 0.0, 1.0) * in.color.a;
    let spark_col = mix(in.color.rgb, vec3<f32>(1.0), core * 0.72);
    return vec4<f32>(clamp(spark_col * a * 2.4, vec3<f32>(0.0), vec3<f32>(8.0)), a);
}
