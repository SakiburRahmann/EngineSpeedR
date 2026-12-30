struct GlobalUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_dir: vec4<f32>,       // xyz = direction TOWARD light, w = pcf_enabled (0/1)
    light_color: vec4<f32>,     // xyz = color, w = intensity
    ambient_sky: vec4<f32>,     // xyz = sky color, w = ambient intensity
    ambient_ground: vec4<f32>,  // xyz = ground color, w = exposure
    sky_zenith: vec4<f32>,      // xyz = color, w = fog density
    sky_horizon: vec4<f32>,     // xyz = color, w = shadow_texel_size
    fog_color: vec4<f32>,       // xyz = color, w = unused
};

struct ObjectUniform {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,      // xyz = albedo, w = metallic
    emissive: vec4<f32>,        // xyz = emissive color * strength, w = roughness
    checker: vec4<f32>,         // xyz = checker color 2, w = checker_scale (>0 enables checker)
};

@group(0) @binding(0) var<uniform> globals: GlobalUniform;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var<uniform> obj: ObjectUniform;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) shadow_pos: vec4<f32>,
};

@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    let world_pos = obj.model * vec4<f32>(in.pos, 1.0);
    return globals.light_view_proj * world_pos;
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let world_pos = obj.model * vec4<f32>(in.pos, 1.0);
    out.clip_pos = globals.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = normalize((obj.normal_mat * vec4<f32>(in.normal, 0.0)).xyz);
    out.uv = in.uv;
    out.shadow_pos = globals.light_view_proj * world_pos;
    return out;
}

const PI: f32 = 3.14159265359;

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

fn sample_shadow(shadow_pos: vec4<f32>, n_dot_l: f32) -> f32 {
    let proj = shadow_pos.xyz / shadow_pos.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, -proj.y * 0.5 + 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    let bias = max(0.0018 * (1.0 - n_dot_l), 0.0005);
    let depth = proj.z - bias;
    if (globals.light_dir.w < 0.5) {
        return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, depth);
    }
    let texel = globals.sky_horizon.w;
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel;
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + offset, depth);
        }
    }
    return sum / 9.0;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_sky(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let up = clamp(d.y, 0.0, 1.0);
    let horizon_mix = pow(1.0 - clamp(d.y * 3.2, 0.0, 1.0), 1.8);
    var col = mix(globals.sky_zenith.xyz, globals.sky_horizon.xyz, horizon_mix);

    // Subtle ground tint below horizon
    if (d.y < 0.0) {
        let g = clamp(-d.y * 4.0, 0.0, 1.0);
        col = mix(globals.sky_horizon.xyz * 0.85, globals.ambient_ground.xyz * 0.55, g);
    }

    // Crisp sun disk & soft corona
    let l = normalize(globals.light_dir.xyz);
    let sun_dot = max(dot(d, l), 0.0);
    let sun_glow = pow(sun_dot, 24.0) * 0.45;
    let sun_disk = smoothstep(0.9985, 0.9994, sun_dot) * 6.0;
    col += globals.light_color.xyz * (sun_glow + sun_disk);
    return col;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    var albedo = obj.base_color.xyz;
    if (obj.checker.w > 0.0) {
        let s = obj.checker.w;
        let cx = floor(in.world_pos.x * s);
        let cz = floor(in.world_pos.z * s);
        let pattern = ((cx + cz) % 2.0 + 2.0) % 2.0;
        let base_col = mix(albedo, obj.checker.xyz, step(0.5, pattern));
        // Subtle grid seam lines for crisp spatial readability
        let fx = abs(fract(in.world_pos.x * s) - 0.5);
        let fz = abs(fract(in.world_pos.z * s) - 0.5);
        let edge = smoothstep(0.47, 0.495, max(fx, fz));
        albedo = mix(base_col, base_col * 0.72, edge * 0.65);
    }

    let metallic = obj.base_color.w;
    let roughness = clamp(obj.emissive.w, 0.04, 1.0);
    let emissive = obj.emissive.xyz;

    let n = normalize(in.world_normal);
    let v = normalize(globals.camera_pos.xyz - in.world_pos);
    let l = normalize(globals.light_dir.xyz);
    let h = normalize(v + l);

    let n_dot_v = max(dot(n, v), 0.001);
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ndf = distribution_ggx(n_dot_h, roughness);
    let geom = geometry_smith(n_dot_v, n_dot_l, roughness);
    let fres = fresnel_schlick(h_dot_v, f0);

    let spec = (ndf * geom * fres) / max(4.0 * n_dot_v * n_dot_l, 0.001);
    let kd = (vec3<f32>(1.0) - fres) * (1.0 - metallic);
    let radiance = globals.light_color.xyz * globals.light_color.w;
    let shadow = sample_shadow(in.shadow_pos, n_dot_l);

    let direct = (kd * albedo / PI + spec) * radiance * n_dot_l * shadow;

    // Hemisphere ambient + subtle specular reflection from procedural sky
    let hemi = n.y * 0.5 + 0.5;
    let ambient_col = mix(globals.ambient_ground.xyz, globals.ambient_sky.xyz, hemi);
    let refl = reflect(-v, n);
    let sky_refl = eval_sky(refl);
    let env_fres = fresnel_schlick(n_dot_v, f0);
    let ambient_diff = kd * albedo * ambient_col * globals.ambient_sky.w;
    // Subtle rim light opposite the sun for crisp silhouette separation
    let rim = pow(1.0 - n_dot_v, 3.0) * 0.28 * (1.0 - roughness * 0.5);
    let rim_col = globals.sky_horizon.xyz * rim;
    let ambient_spec = sky_refl * env_fres * (1.0 - roughness * 0.75) * globals.ambient_sky.w * 0.7;

    var color = direct + ambient_diff + ambient_spec + rim_col + emissive;

    // Distance fog matching horizon
    let dist = length(globals.camera_pos.xyz - in.world_pos);
    let fog_factor = 1.0 - exp(-pow(dist * globals.sky_zenith.w, 1.8));
    color = mix(color, globals.fog_color.xyz, clamp(fog_factor, 0.0, 0.92));

    let exposed = aces_tonemap(color * globals.ambient_ground.w);
    return vec4<f32>(exposed, 1.0);
}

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
    let col = eval_sky(dir);
    return vec4<f32>(aces_tonemap(col * globals.ambient_ground.w), 1.0);
}
