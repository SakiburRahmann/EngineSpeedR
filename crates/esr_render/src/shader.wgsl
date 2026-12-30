struct PointLightGpu {
    pos_range: vec4<f32>,       // xyz = world position, w = range
    color_intensity: vec4<f32>, // xyz = linear color, w = intensity
};

struct GlobalUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj_0: mat4x4<f32>, // CSM cascade 0 (near)
    light_view_proj_1: mat4x4<f32>, // CSM cascade 1 (far)
    shadow_params: vec4<f32>,       // x = 1/atlas_w, y = 1/atlas_h, z = near_ext, w = far_ext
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
    point_lights: array<PointLightGpu, 16>,
};

@group(0) @binding(0) var<uniform> globals: GlobalUniform;
@group(0) @binding(1) var shadow_map_0: texture_depth_2d;
@group(0) @binding(2) var shadow_map_1: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;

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

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.0001);
}

fn geometry_schlick(n_dot_x: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 0.0001);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick(n_dot_v, roughness) * geometry_schlick(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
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
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let n_dot_v = max(dot(n, v), 0.001);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let ndf = distribution_ggx(n_dot_h, roughness);
    let g = geometry_smith(n_dot_v, n_dot_l, roughness);
    let f = fresnel_schlick(h_dot_v, f0);
    let spec = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 0.0001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * radiance * n_dot_l;
}

fn sample_depth_pcf(map: texture_depth_2d, proj: vec3<f32>, n_dot_l: f32, angle: f32, bias_scale: f32) -> f32 {
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, -proj.y * 0.5 + 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    let bias = max(0.0016 * bias_scale * (1.0 - n_dot_l), 0.0005 * bias_scale);
    let depth = proj.z - bias;
    if (globals.light_dir.w < 0.5) {
        return textureSampleCompareLevel(map, shadow_sampler, uv, depth);
    }
    // 12-tap rotated Poisson-disk PCF (no atlas seam needed with dedicated cascade textures)
    let texel = globals.sky_horizon.w * 2.8;
    let ca = cos(angle);
    let sa = sin(angle);
    let disk = array<vec2<f32>, 12>(
        vec2<f32>(-0.326, -0.406), vec2<f32>(-0.840, -0.074),
        vec2<f32>(-0.696,  0.457), vec2<f32>(-0.203,  0.621),
        vec2<f32>( 0.962, -0.195), vec2<f32>( 0.473, -0.480),
        vec2<f32>( 0.519,  0.767), vec2<f32>( 0.185, -0.893),
        vec2<f32>( 0.507,  0.064), vec2<f32>( 0.896,  0.412),
        vec2<f32>(-0.322, -0.933), vec2<f32>(-0.792, -0.598),
    );
    var sum = textureSampleCompareLevel(map, shadow_sampler, uv, depth);
    for (var i = 0; i < 12; i++) {
        let d = disk[i];
        let rot = vec2<f32>(d.x * ca - d.y * sa, d.x * sa + d.y * ca) * texel;
        sum += textureSampleCompareLevel(map, shadow_sampler, uv + rot, depth);
    }
    return sum / 13.0;
}

fn sample_shadow_csm(world_pos: vec3<f32>, n_dot_l: f32, frag_xy: vec2<f32>) -> f32 {
    let angle = hash21(frag_xy * 0.5) * 6.2831853;
    let p0 = globals.light_view_proj_0 * vec4<f32>(world_pos, 1.0);
    let proj0 = p0.xyz / p0.w;
    let edge0 = max(abs(proj0.x), abs(proj0.y));
    if (edge0 <= 0.84) {
        return sample_depth_pcf(shadow_map_0, proj0, n_dot_l, angle, 1.0);
    }
    let p1 = globals.light_view_proj_1 * vec4<f32>(world_pos, 1.0);
    let proj1 = p1.xyz / p1.w;
    let s1 = sample_depth_pcf(shadow_map_1, proj1, n_dot_l, angle, 1.8);
    if (edge0 >= 0.96) {
        return s1;
    }
    let s0 = sample_depth_pcf(shadow_map_0, proj0, n_dot_l, angle, 1.0);
    let t = smoothstep(0.84, 0.96, edge0);
    return mix(s0, s1, t);
}

fn eval_sky(dir: vec3<f32>, include_sun: bool) -> vec3<f32> {
    let d = normalize(dir);
    let horizon_mix = pow(1.0 - clamp(d.y * 2.8, 0.0, 1.0), 1.65);
    var col = mix(globals.sky_zenith.xyz, globals.sky_horizon.xyz, horizon_mix);
    if (d.y < 0.0) {
        let g = clamp(-d.y * 2.2, 0.0, 1.0);
        let floor_haze = max(globals.fog_color.xyz * 0.55, globals.ambient_ground.xyz);
        col = mix(globals.sky_horizon.xyz * 0.90, floor_haze, g);
    }
    if (include_sun) {
        let l = normalize(globals.light_dir.xyz);
        let sun_dot = max(dot(d, l), 0.0);
        let sun_glow = pow(sun_dot, 22.0) * 0.48;
        let sun_halo = pow(sun_dot, 160.0) * 1.1;
        let sun_disk = smoothstep(0.9986, 0.9994, sun_dot) * 6.5;
        col += globals.light_color.xyz * (sun_glow + sun_halo + sun_disk);
    }
    return clamp(col, vec3<f32>(0.0), vec3<f32>(16.0));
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

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n_base = normalize(in.world_normal);
    var n_geom = n_base;
    var metallic = in.base_color.w;
    var roughness = clamp(in.emissive.w, 0.04, 1.0);
    var emissive = in.emissive.xyz;
    var albedo = in.base_color.xyz;
    let is_textured = in.checker.w < -0.5;
    let is_emissive = dot(emissive, emissive) > 0.05;

    if (is_textured) {
        // Real glTF PBR texture sampling (mipmapped, linear-light albedo/emissive, glTF MR packing)
        let tex_a = textureSample(albedo_tex, mat_samp, in.uv).rgb;
        let tex_mr = textureSample(mr_tex, mat_samp, in.uv);
        let tex_n = textureSample(normal_tex, mat_samp, in.uv).xyz * 2.0 - 1.0;
        let tex_e = textureSample(emissive_tex, mat_samp, in.uv).rgb;
        albedo = albedo * tex_a;
        roughness = clamp(roughness * tex_mr.g, 0.04, 1.0);
        metallic = clamp(metallic * tex_mr.b, 0.0, 1.0);
        emissive = emissive * tex_e;
        n_geom = perturb_normal_tbn(n_base, in.world_pos, in.uv, tex_n);
    } else {
        let abs_n = abs(n_base);
        var grain_uv = in.world_pos.xz;
        if (abs_n.x > abs_n.y && abs_n.x > abs_n.z) {
            grain_uv = in.world_pos.zy;
        } else if (abs_n.z > abs_n.y) {
            grain_uv = in.world_pos.xy;
        }
        let micro_grain = fbm2(grain_uv * 2.6);
        let fine_grain = value_noise(grain_uv * 16.0);

        if (in.checker.w > 0.0) {
            let s = in.checker.w;
            let cx = floor(in.world_pos.x * s);
            let cz = floor(in.world_pos.z * s);
            let pattern = ((cx + cz) % 2.0 + 2.0) % 2.0;
            let base_col = mix(albedo, in.checker.xyz, step(0.5, pattern));
            let fp = abs(fract(in.world_pos.xz * s) - 0.5);
            let fw = max(fwidth(in.world_pos.x * s), fwidth(in.world_pos.z * s));
            let grout = smoothstep(0.472 - fw, 0.494 + fw * 0.5, max(fp.x, fp.y));
            let stone_var = mix(0.90, 1.10, micro_grain) * mix(0.96, 1.04, fine_grain);
            albedo = mix(base_col * stone_var, base_col * 0.58, grout * 0.85);
            roughness = clamp(roughness + (micro_grain - 0.5) * 0.14 + grout * 0.25, 0.06, 0.96);
        } else if (!is_emissive) {
            let var_amt = select(0.08, 0.05, metallic > 0.5);
            albedo = albedo * mix(1.0 - var_amt, 1.0 + var_amt, micro_grain);
            roughness = clamp(roughness + (micro_grain - 0.5) * 0.08 + (fine_grain - 0.5) * 0.03, 0.04, 0.98);
        }
    }

    // Geometric specular anti-aliasing (Toksvig-style) prevents harsh sparkling on sharp curved edges
    let dndx = dpdx(n_geom);
    let dndy = dpdy(n_geom);
    let n_var = max(dot(dndx, dndx), dot(dndy, dndy));
    roughness = clamp(sqrt(roughness * roughness + min(n_var * 0.55, 0.20)), 0.055, 1.0);

    let v = normalize(globals.camera_pos.xyz - in.world_pos);
    let l = normalize(globals.light_dir.xyz);
    let n_dot_v = max(dot(n_geom, v), 0.001);
    let n_dot_l = max(dot(n_geom, l), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // Directional sun + 2-cascade CSM soft Poisson-disk PCF shadows (zero-loss skip on back faces)
    let sun_rad = globals.light_color.xyz * globals.light_color.w;
    var shadow = 0.0;
    var direct = vec3<f32>(0.0);
    if (n_dot_l > 0.001) {
        shadow = sample_shadow_csm(in.world_pos, n_dot_l, in.clip_pos.xy);
        direct = eval_pbr_light(n_geom, v, l, sun_rad, albedo, metallic, roughness, f0) * shadow;
    }

    // Nearest 16 dynamic Point Lights with soft spherical area-light falloff + localized GI bounce
    var indirect_bounce = vec3<f32>(0.0);
    let pl_count = i32(globals.fog_color.w);
    for (var i = 0; i < pl_count; i++) {
        let pl = globals.point_lights[i];
        let to_pl = pl.pos_range.xyz - in.world_pos;
        let dist2 = dot(to_pl, to_pl);
        let range = max(pl.pos_range.w, 0.01);
        if (dist2 < range * range) {
            let dist = sqrt(max(dist2, 1e-6));
            let pl_dir = to_pl / dist;
            let pl_ndotl = dot(n_geom, pl_dir);
            let norm_d = dist / range;
            let w = clamp(1.0 - norm_d * norm_d * norm_d * norm_d, 0.0, 1.0);
            let window = w * w;
            let atten = window / (dist2 * 0.18 + 0.72);
            let rad = pl.color_intensity.xyz * pl.color_intensity.w * atten;
            if (pl_ndotl > 0.0) {
                direct += eval_pbr_light(n_geom, v, pl_dir, rad, albedo, metallic, roughness, f0);
            }
            let wrap = clamp((pl_ndotl + 0.35) / 1.35, 0.0, 1.0);
            if (wrap > 0.0) {
                let near_falloff = clamp(1.0 - norm_d, 0.0, 1.0);
                let lift_albedo = max(albedo, vec3<f32>(0.06));
                indirect_bounce += rad * lift_albedo * (1.0 - metallic * 0.5) * (wrap * wrap) * near_falloff * 0.24;
            }
        }
    }

    // Multi-bounce outdoor GI gated by sun elevation and ground tint
    let hemi = n_geom.y * 0.5 + 0.5;
    let sky_gi = mix(globals.ambient_ground.xyz * 1.15, globals.ambient_sky.xyz * 1.45, hemi);
    let side_mask = clamp(1.0 - abs(n_geom.y), 0.0, 1.0);
    let contact_ao = mix(1.0, mix(0.74, 1.0, smoothstep(-0.05, 0.90, in.world_pos.y)), side_mask);
    let sun_elev = clamp(l.y, 0.0, 1.0);
    let bounce_dir = clamp(0.65 - n_geom.y * 0.45, 0.0, 1.0);
    let ground_tint = mix(vec3<f32>(0.35), clamp(globals.ambient_ground.xyz * 2.2, vec3<f32>(0.0), vec3<f32>(1.0)), 0.65);
    let sun_bounce = globals.light_color.xyz * globals.light_color.w * sun_elev * ground_tint * 0.095 * bounce_dir;

    let refl = reflect(-v, n_geom);
    let sharp_refl = eval_sky(refl, false);
    let rough_refl = mix(globals.ambient_ground.xyz, globals.sky_horizon.xyz, clamp(refl.y * 0.5 + 0.5, 0.0, 1.0));
    let ibl_refl = mix(sharp_refl, rough_refl, clamp(roughness * roughness, 0.0, 0.92));

    let env_fres = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    let kd_amb = (vec3<f32>(1.0) - env_fres) * (1.0 - metallic);
    let ambient_diff = kd_amb * albedo * (sky_gi * globals.ambient_sky.w + sun_bounce) * contact_ao;
    let ambient_spec = ibl_refl * env_fres * (1.0 - roughness * 0.58) * (globals.ambient_sky.w * 0.95 + 0.14) * contact_ao;

    let rim = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.6) * 0.18 * (1.0 - roughness * 0.55);
    let rim_col = mix(globals.sky_horizon.xyz, globals.light_color.xyz * 0.6, max(dot(refl, l), 0.0) * shadow) * rim;

    var final_emissive = emissive;
    if (is_emissive && !is_textured && in.checker.w <= 0.0) {
        let fres_core = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 1.85);
        final_emissive = emissive * mix(0.58, 1.42, fres_core);
    }
    var color = direct + indirect_bounce + ambient_diff + ambient_spec + rim_col + final_emissive;

    let dist = length(globals.camera_pos.xyz - in.world_pos);
    let fog_factor = 1.0 - exp(-pow(dist * globals.sky_zenith.w, 1.8));
    color = mix(color, globals.fog_color.xyz, clamp(fog_factor, 0.0, 0.90));

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(16.0)), 1.0);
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
    return vec4<f32>(eval_sky(dir, true), 1.0);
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
