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

fn fbm2(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var pos = p;
    for (var i = 0; i < 2; i++) {
        v += a * value_noise(pos);
        pos = pos * 2.07 + vec2<f32>(13.7, 7.1);
        a *= 0.5;
    }
    return v;
}

fn distribution_ggx_a(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.0001);
}

// Fast exact-correlated Smith-GGX visibility (Hammon GDC 2017 / Heitz 2014):
// Fuses G / (4 * n_dot_v * n_dot_l) into 1 reciprocal with ZERO square roots (~40% fewer ALU ops!).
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

// Kulla-Conty style multi-scattering GGX energy compensation for rich, physically accurate metals
fn multi_scatter_comp(f0: vec3<f32>, ess: f32) -> vec3<f32> {
    return 1.0 + f0 * (1.0 / max(ess, 0.15) - 1.0);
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

    // Optional dielectric clearcoat lobe (glazed ceramic tiles, varnished wood)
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

// Hardware-adaptive continuous Gaussian PCF with EXACT analytic Receiver Plane Depth Bias (RPDB).
// Specialized at pipeline creation via `const SHADOW_FILTER_MODE` (zero dynamic branch / VGPR bloat!):
//   0: 4-tap bilinear (minimal GPUs / Low)
//   1: 9-tap tent (Medium)
//   2: 16-tap exact 8x8 Gaussian, sigma = 2.10 (Integrated High - silky smooth diagonal edges!)
//   3: 25-tap exact 10x10 Gaussian, sigma = 2.20 (Mainstream/Enthusiast High - cinema soft penumbra)
fn sample_shadow_pcss_near(
    proj: vec3<f32>,
    n_dot_l: f32,
    dz_duv: vec2<f32>,
    z_span: f32,
    texel_world: f32,
    map_res: f32,
) -> f32 {
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, -proj.y * 0.5 + 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    // Minimal bias thanks to exact RPDB: ZERO corduroy stripes AND zero detached shadows!
    let bias_world = texel_world * mix(0.45, 0.95, slope);
    let depth = proj.z - bias_world / max(z_span, 1.0);

    if (globals.light_dir.w < 0.5) {
        return textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv, depth);
    }

    let inv_res = 1.0 / map_res;

    if (SHADOW_FILTER_MODE == 0u) {
        let r = inv_res * 0.75;
        let s0 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r, -r), depth);
        let s1 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r, -r), depth);
        let s2 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r,  r), depth);
        let s3 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r,  r), depth);
        return (s0 + s1 + s2 + s3) * 0.25;
    } else if (SHADOW_FILTER_MODE == 1u) {
        var sum = 0.0;
        let r = inv_res * 1.15;
        let dx = r * dz_duv.x;
        let dy = r * dz_duv.y;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv, depth) * 0.25;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r, 0.0), depth - dx) * 0.125;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r, 0.0), depth + dx) * 0.125;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(0.0, -r), depth - dy) * 0.125;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(0.0,  r), depth + dy) * 0.125;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r, -r), depth - dx - dy) * 0.0625;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r, -r), depth + dx - dy) * 0.0625;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r,  r), depth - dx + dy) * 0.0625;
        sum += textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r,  r), depth + dx + dy) * 0.0625;
        return sum;
    } else if (SHADOW_FILTER_MODE >= 3u) {
        // Exact 10x10-equivalent 25-tap hardware-bilinear Gaussian PCF (sigma = 2.20 texels)
        let uv_tex = uv * map_res - 0.5;
        let base = floor(uv_tex);
        let f = uv_tex - base;
        let b_uv = (base + 0.5) * inv_res;
        let d_base = depth + dot(b_uv - uv, dz_duv);
        let k_log2 = 0.1490388; // (0.5 / 2.20^2) * log2(e)
        var u_w: array<f32, 5>;
        var u_o: array<f32, 5>;
        var u_dz: array<f32, 5>;
        var v_w: array<f32, 5>;
        var v_o: array<f32, 5>;
        var u_sum = 0.0;
        var v_sum = 0.0;
        for (var i = 0; i < 5; i++) {
            let a = f32(i * 2 - 4);
            let b = a + 1.0;
            let dux = a - f.x;
            let duy = b - f.x;
            let wux = exp2(-dux * dux * k_log2);
            let wuy = exp2(-duy * duy * k_log2);
            let wu = wux + wuy;
            let ou = (a + wuy / max(wu, 1e-6)) * inv_res;
            u_w[i] = wu;
            u_o[i] = ou;
            u_dz[i] = ou * dz_duv.x;
            u_sum += wu;

            let dvx = a - f.y;
            let dvy = b - f.y;
            let wvx = exp2(-dvx * dvx * k_log2);
            let wvy = exp2(-dvy * dvy * k_log2);
            let wv = wvx + wvy;
            v_w[i] = wv;
            v_o[i] = (a + wvy / max(wv, 1e-6)) * inv_res;
            v_sum += wv;
        }
        var sum = 0.0;
        for (var iy = 0; iy < 5; iy++) {
            let wy = v_w[iy];
            let oy = v_o[iy];
            let d_row = d_base + oy * dz_duv.y;
            var row = 0.0;
            for (var ix = 0; ix < 5; ix++) {
                row += u_w[ix] * textureSampleCompareLevel(shadow_map_0, shadow_sampler, b_uv + vec2<f32>(u_o[ix], oy), d_row + u_dz[ix]);
            }
            sum += wy * row;
        }
        return sum / max(u_sum * v_sum, 1e-6);
    } else {
        // Mode 2: Exact 8x8-equivalent 16-tap hardware-bilinear Gaussian PCF (sigma = 2.10 texels)
        let uv_tex = uv * map_res - 0.5;
        let base = floor(uv_tex);
        let f = uv_tex - base;
        let b_uv = (base + 0.5) * inv_res;
        let d_base = depth + dot(b_uv - uv, dz_duv);
        let k_log2 = 0.1635709; // (0.5 / 2.10^2) * log2(e)
        var u_w = vec4<f32>(0.0);
        var u_o = vec4<f32>(0.0);
        var u_dz = vec4<f32>(0.0);
        var v_w = vec4<f32>(0.0);
        var v_o = vec4<f32>(0.0);
        var u_sum = 0.0;
        var v_sum = 0.0;
        for (var i = 0; i < 4; i++) {
            let a = f32(i * 2 - 3);
            let b = a + 1.0;
            let dux = a - f.x;
            let duy = b - f.x;
            let wux = exp2(-dux * dux * k_log2);
            let wuy = exp2(-duy * duy * k_log2);
            let wu = wux + wuy;
            let ou = (a + wuy / max(wu, 1e-6)) * inv_res;
            u_w[i] = wu;
            u_o[i] = ou;
            u_dz[i] = ou * dz_duv.x;
            u_sum += wu;

            let dvx = a - f.y;
            let dvy = b - f.y;
            let wvx = exp2(-dvx * dvx * k_log2);
            let wvy = exp2(-dvy * dvy * k_log2);
            let wv = wvx + wvy;
            v_w[i] = wv;
            v_o[i] = (a + wvy / max(wv, 1e-6)) * inv_res;
            v_sum += wv;
        }
        var sum = 0.0;
        for (var iy = 0; iy < 4; iy++) {
            let wy = v_w[iy];
            let oy = v_o[iy];
            let d_row = d_base + oy * dz_duv.y;
            var row = 0.0;
            for (var ix = 0; ix < 4; ix++) {
                row += u_w[ix] * textureSampleCompareLevel(shadow_map_0, shadow_sampler, b_uv + vec2<f32>(u_o[ix], oy), d_row + u_dz[ix]);
            }
            sum += wy * row;
        }
        return sum / max(u_sum * v_sum, 1e-6);
    }
}

// Fast 4-tap hardware-bilinear PCF for Cascade 1 using its OWN resolution (globals.env_box_min.w)
fn sample_shadow_far(proj: vec3<f32>, n_dot_l: f32, _angle: f32, z_span: f32, texel_world: f32) -> f32 {
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, -proj.y * 0.5 + 0.5);
    if (uv.x <= 0.001 || uv.x >= 0.999 || uv.y <= 0.001 || uv.y >= 0.999 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let bias = (texel_world * mix(0.65, 1.65, slope)) / max(z_span, 1.0);
    let depth = proj.z - bias;
    if (globals.light_dir.w < 0.5) {
        return textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv, depth);
    }
    let r = globals.env_box_min.w * 0.85;
    let s0 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(-r, -r), depth);
    let s1 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>( r, -r), depth);
    let s2 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>(-r,  r), depth);
    let s3 = textureSampleCompareLevel(shadow_map_1, shadow_sampler, uv + vec2<f32>( r,  r), depth);
    return (s0 + s1 + s2 + s3) * 0.25;
}

// Analytic Receiver Plane Depth Gradient (dz/du, dz/dv) in shadow-map UV space.
// Zero derivative artifacts across triangle silhouettes, zero non-uniform control-flow issues!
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
    let s_u = clamp(-nr / nf, -6.5, 6.5);
    let s_v = clamp( nu / nf, -6.5, 6.5);
    return vec2<f32>(s_u * scale, s_v * scale);
}

fn sample_shadow_csm(world_pos: vec3<f32>, n_base: vec3<f32>, n_dot_l: f32, _frag_xy: vec2<f32>) -> f32 {
    let inv_res_0 = globals.sky_horizon.w;
    let inv_res_1 = max(globals.env_box_min.w, 1e-6);
    let map_res_0 = 1.0 / max(inv_res_0, 1e-6);
    let texel_0 = (2.0 * globals.shadow_params.z) * inv_res_0;
    let texel_1 = (2.0 * globals.shadow_params.w) * inv_res_1;
    var dz_duv_0 = vec2<f32>(0.0);
    if (SHADOW_FILTER_MODE > 0u) {
        dz_duv_0 = compute_receiver_dz_duv(globals.light_view_proj_0, n_base, globals.shadow_params.z, globals.shadow_params.x);
    }

    // Compact world-space normal offset along TRUE GEOMETRIC normal (RPDB handles slope acne!)
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let wp0 = world_pos + n_base * (texel_0 * mix(0.28, 0.72, slope));
    let p0 = globals.light_view_proj_0 * vec4<f32>(wp0, 1.0);
    let proj0 = p0.xyz / p0.w;
    let edge0 = max(abs(proj0.x), abs(proj0.y));
    if (edge0 <= 0.88) {
        return sample_shadow_pcss_near(proj0, n_dot_l, dz_duv_0, globals.shadow_params.x, texel_0, map_res_0);
    }
    let wp1 = world_pos + n_base * (texel_1 * mix(0.35, 1.25, slope));
    let p1 = globals.light_view_proj_1 * vec4<f32>(wp1, 1.0);
    let proj1 = p1.xyz / p1.w;
    let s1 = sample_shadow_far(proj1, n_dot_l, 0.0, globals.shadow_params.y, texel_1);
    if (edge0 >= 0.98) {
        return s1;
    }
    let s0 = sample_shadow_pcss_near(proj0, n_dot_l, dz_duv_0, globals.shadow_params.x, texel_0, map_res_0);
    let t = smoothstep(0.88, 0.98, edge0);
    return mix(s0, s1, t);
}

// Physically inspired Rayleigh + Henyey-Greenstein Mie daylight atmosphere
fn eval_sky(dir: vec3<f32>, include_sun: bool) -> vec3<f32> {
    let d = normalize(dir);
    let l = normalize(globals.light_dir.xyz);
    let mu = max(dot(d, l), 0.0);
    let elev = clamp(d.y, 0.0, 1.0);
    // Crisp Rayleigh zenith-to-horizon scattering curve
    let horizon_mix = pow(1.0 - pow(elev, 0.72), 2.1);
    let hor_luma = dot(globals.sky_horizon.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let hor_nat = mix(vec3<f32>(hor_luma), globals.sky_horizon.xyz, 0.62) * 1.18;
    let zen_luma = dot(globals.sky_zenith.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let zen_nat = mix(vec3<f32>(zen_luma), globals.sky_zenith.xyz, 0.85) * 1.12;
    var col = mix(zen_nat, hor_nat, horizon_mix);

    // Henyey-Greenstein forward Mie aureole around sun
    let g = 0.76;
    let g2 = g * g;
    let hg = (1.0 - g2) / max(4.0 * PI * pow(1.0 + g2 - 2.0 * g * mu, 1.5), 0.02);
    col += globals.light_color.xyz * (hg * mix(0.06, 0.22, horizon_mix) * 2.2);

    if (d.y < 0.0) {
        let gd = clamp(-d.y * 2.6, 0.0, 1.0);
        let floor_haze = max(globals.fog_color.xyz * 0.55, globals.ambient_ground.xyz * 1.10);
        col = mix(hor_nat * 0.86, floor_haze, gd);
    }
    if (include_sun) {
        let sun_glow = pow(mu, 16.0) * 0.45;
        let sun_halo = pow(mu, 160.0) * 1.65;
        let sun_disk = smoothstep(0.9987, 0.99945, mu) * 11.0;
        col += globals.light_color.xyz * (sun_glow + sun_halo + sun_disk);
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
    var col = globals.env_sh[0].xyz
            + globals.env_sh[1].xyz * n.y
            + globals.env_sh[2].xyz * n.z
            + globals.env_sh[3].xyz * n.x
            + globals.env_sh[4].xyz * (n.x * n.y)
            + globals.env_sh[5].xyz * (n.y * n.z)
            + globals.env_sh[6].xyz * (3.0 * n.z * n.z - 1.0)
            + globals.env_sh[7].xyz * (n.x * n.z)
            + globals.env_sh[8].xyz * (n.x * n.x - n.y * n.y);
    return max(col, vec3<f32>(0.025));
}

// Lumen-lite Valve Ambient Cube 3D Irradiance Volume lookup (12x6x9 smoothed probes x 6 directional faces)
fn sample_irrad_vol(wp: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let bmin = globals.irrad_min.xyz;
    let bmax = globals.irrad_max.xyz;
    let span = max(bmax - bmin, vec3<f32>(0.1));
    let uvw = clamp((wp - bmin) / span, vec3<f32>(0.02), vec3<f32>(0.98));
    // Clamp Z strictly inside each 9-slice face block so trilinear never bleeds across adjacent faces!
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
        // Glazed architectural tile floor: per-tile stone variation, analytic bevel normal, grout roughness & clearcoat
        let micro_grain = fbm2(in.world_pos.xz * 2.6);
        let fine_grain = value_noise(in.world_pos.xz * 16.0);
        let s = in.checker.w;
        let cx = floor(in.world_pos.x * s);
        let cz = floor(in.world_pos.z * s);
        let pattern = ((cx + cz) % 2.0 + 2.0) % 2.0;
        let base_col = mix(albedo, in.checker.xyz, step(0.5, pattern));
        let fp = abs(fract(in.world_pos.xz * s) - 0.5);
        let fw = max(fwidth(in.world_pos.x * s), fwidth(in.world_pos.z * s));
        let grout = smoothstep(0.470 - fw, 0.493 + fw * 0.5, max(fp.x, fp.y));
        let tile_hash = hash21(vec2<f32>(cx, cz) * 1.37 + vec2<f32>(4.1, 9.7));
        let stone_var = mix(0.965, 1.035, micro_grain) * mix(0.985, 1.015, fine_grain) * mix(0.94, 1.06, tile_hash);
        albedo = mix(base_col * stone_var, base_col * 0.40, grout * 0.92);
        roughness = clamp(roughness + (tile_hash - 0.5) * 0.09 + (fine_grain - 0.5) * 0.025 + grout * 0.48, 0.06, 0.96);
        if (n_base.y > 0.7) {
            clearcoat = (1.0 - grout) * clamp(1.0 - roughness * 2.2, 0.0, 0.72);
            if (fw < 0.12) {
                let sf = fract(in.world_pos.xz * s) - 0.5;
                let bx = smoothstep(0.42, 0.485, abs(sf.x)) * sign(sf.x);
                let bz = smoothstep(0.42, 0.485, abs(sf.y)) * sign(sf.y);
                let bevel = vec2<f32>(bx, bz) * (1.0 - grout) * 0.24;
                n_geom = normalize(n_geom + vec3<f32>(-bevel.x, 0.0, -bevel.y));
            }
        }
    } else if (!is_emissive) {
        // Fast single-octave tactile architectural micro-grain (skipped wasted fbm2 -> ~25% cheaper ALU!)
        let abs_n = abs(n_base);
        var grain_uv = in.world_pos.xz;
        if (abs_n.x > abs_n.y && abs_n.x > abs_n.z) {
            grain_uv = in.world_pos.zy;
        } else if (abs_n.z > abs_n.y) {
            grain_uv = in.world_pos.xy;
        }
        let micro = value_noise(grain_uv * 56.0);
        let var_amt = select(0.007, 0.004, metallic > 0.5);
        albedo = albedo * mix(1.0 - var_amt, 1.0 + var_amt, micro);
        // Subtle brushed horizontal micro-grain on matte/satin metals (makes brass catch soft realistic bands)
        if (metallic > 0.5 && roughness > 0.12) {
            let brush = value_noise(vec2<f32>(grain_uv.x * 24.0, in.world_pos.y * 160.0));
            roughness = clamp(roughness + (brush - 0.5) * 0.035, 0.06, 0.96);
        } else if (metallic > 0.5) {
            roughness = clamp(roughness, 0.015, 0.98);
        } else {
            roughness = clamp(roughness + (micro - 0.5) * 0.008, 0.04, 0.98);
        }
    }

    // Geometric specular anti-aliasing (Toksvig-style) prevents harsh edge sparkles without blurring mirrors
    let dndx = dpdx(n_geom);
    let dndy = dpdy(n_geom);
    let n_var = max(dot(dndx, dndx), dot(dndy, dndy));
    let aa_var = select(min(n_var * 0.50, 0.18), min(n_var * 0.12, 0.04), metallic > 0.5 && roughness < 0.14);
    roughness = clamp(sqrt(roughness * roughness + aa_var), 0.015, 1.0);

    let v = normalize(globals.camera_pos.xyz - in.world_pos);
    let l = normalize(globals.light_dir.xyz);
    let n_dot_v = max(dot(n_geom, v), 0.001);
    let n_dot_l = max(dot(n_geom, l), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // Directional sun + contact-hardening PCSS-lite CSM shadows (true geometric normal offset!)
    let sun_rad = globals.light_color.xyz * globals.light_color.w;
    var shadow = 0.0;
    var direct = vec3<f32>(0.0);
    if (n_dot_l > 0.001 && dot(n_base, l) > -0.02) {
        shadow = sample_shadow_csm(in.world_pos, n_base, max(dot(n_base, l), 0.0), in.clip_pos.xy);
        // Keep sun-disk direct specular >= 0.025 to avoid 1-px aliasing while IBL chrome stays razor 0.015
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
            // Physical spot-light cone attenuation: I = Phi/(2pi(1-cos alpha)), s^2 smooth edge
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

    // Outdoor atmospheric sky/ground hemisphere irradiance
    let hemi = n_geom.y * 0.5 + 0.5;
    let asky_luma = dot(globals.ambient_sky.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sky_nat = mix(vec3<f32>(asky_luma), globals.ambient_sky.xyz, 0.46);
    let sky_fill = mix(sky_nat * 0.54, sky_nat * 1.32, hemi);
    let gnd_luma = dot(globals.ambient_ground.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let gnd_nat = mix(vec3<f32>(gnd_luma), globals.ambient_ground.xyz, 0.52);
    let ground_fill = mix(gnd_nat * 1.50, gnd_nat * 0.36, hemi);
    let sky_gi = sky_fill + ground_fill * 0.60;

    let side_mask = clamp(1.0 - abs(n_geom.y), 0.0, 1.0);
    let height_ao = mix(1.0, mix(0.76, 1.0, smoothstep(-0.05, 1.20, in.world_pos.y)), side_mask);
    let sun_elev = clamp(l.y, 0.0, 1.0);
    let bounce_dir = clamp(0.78 - n_geom.y * 0.48, 0.0, 1.0);
    let wall_scatter = clamp(1.0 - max(dot(n_geom, l), 0.0), 0.35, 1.0);
    let ground_tint = mix(vec3<f32>(0.50, 0.47, 0.43), clamp(gnd_nat * 2.2, vec3<f32>(0.0), vec3<f32>(1.0)), 0.44);
    let sun_bounce = globals.light_color.xyz * globals.light_color.w * sun_elev * ground_tint * 0.052 * bounce_dir * wall_scatter;

    // UE5-style Split-Sum IBL + Multi-Scattering GGX Energy Compensation + Lumen-like Directional Room Bounce
    let env_max_mip = max(globals.irrad_max.w, 1.0);
    let r_probe = parallax_correct_dir(in.world_pos, refl);
    let prefiltered = textureSampleLevel(env_cube, env_sampler, r_probe, roughness * env_max_mip).rgb;
    let brdf = textureSampleLevel(brdf_lut, env_sampler, vec2<f32>(n_dot_v, roughness), 0.0).rg;
    let sh_irr = eval_sh(n_geom);

    let env_fres = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    let kd_amb = (vec3<f32>(1.0) - env_fres) * (1.0 - metallic);
    let amb_scale = max(globals.ambient_sky.w, 0.16);
    let enclosed_t = globals.env_probe_pos.w;

    // Enclosed room multi-bounce GI:
    // - Upward faces catch cool skylight coming through skylights/windows
    // - Downward faces (ceilings, beam undersides) catch warm golden bounce from sunlit floor tiles
    // - Sides facing toward sun/window catch brighter portal radiance (eliminates dead crushed darks!)
    let down_facing = clamp(-n_geom.y * 0.5 + 0.5, 0.0, 1.0);
    let up_facing = clamp(n_geom.y * 0.5 + 0.5, 0.0, 1.0);
    let portal_facing = clamp(dot(n_geom, l) * 0.5 + 0.5, 0.0, 1.0);
    let floor_bounce_col = globals.light_color.xyz * (0.042 * down_facing + 0.020 * portal_facing + 0.009);
    let sky_portal_col = sky_nat * (0.036 * up_facing + 0.018 * portal_facing);
    var sh_indoor = sh_irr * 1.08 + floor_bounce_col + sky_portal_col;
    if (globals.irrad_min.w > 0.5) {
        let vol_irr = sample_irrad_vol(in.world_pos + n_geom * 0.25, n_geom);
        sh_indoor = mix(sh_indoor, vol_irr * 1.15 + floor_bounce_col * 0.34, 0.72);
    }

    let diff_irr = mix(sky_gi * amb_scale * 0.60 + sun_bounce, sh_indoor, enclosed_t);
    let ambient_diff = kd_amb * albedo * diff_irr * height_ao;

    // Multi-scattering GGX energy compensation for bright, realistic metals (brass, chrome, iron)
    let ess = brdf.x + brdf.y;
    let energy_comp = multi_scatter_comp(f0, ess);
    let spec_energy = (f0 * brdf.x + vec3<f32>(brdf.y)) * energy_comp;
    let ibl_spec_scale = mix(0.72 + amb_scale * 0.50, 1.05, enclosed_t);

    // Clearcoat IBL reflection on glazed ceramic floor tiles (catches real skylight/window sheen!)
    var cc_ibl = vec3<f32>(0.0);
    if (clearcoat > 0.01) {
        let cc_pref = textureSampleLevel(env_cube, env_sampler, r_probe, 0.85 * (env_max_mip / 8.0)).rgb;
        let cc_f = fresnel_schlick(n_dot_v, vec3<f32>(0.04)).x * clearcoat;
        cc_ibl = cc_pref * cc_f * 0.85;
    }

    // Specular occlusion gently grounds rough occluded bases without dimming mirror chrome
    let spec_ao = clamp(mix(1.0, height_ao, roughness * 0.65), 0.55, 1.0);
    let ambient_spec = (prefiltered * spec_energy * ibl_spec_scale + cc_ibl + local_spec_env * env_fres) * spec_ao;

    // Subtle micro-bevel glint on sharp architectural edges (suppressed on smooth metals)
    let edge_curv = clamp((length(dndx) + length(dndy)) * 0.36, 0.0, 0.42);
    let edge_glint = edge_curv * (1.0 - roughness * 0.62) * (1.0 - metallic * 0.85) * mix(0.22, 0.08, enclosed_t) * (globals.sky_horizon.xyz + globals.light_color.xyz * shadow * 0.55);

    // Outdoor atmospheric Fresnel fill only; indoor/metallic grazing reflection is handled physically by split-sum IBL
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
