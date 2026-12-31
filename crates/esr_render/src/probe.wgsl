// Fast GPU Environment Cubemap Capture (with soft shadows, beveled AA tiles, glTF textures,
// and 3D irradiance volume 2nd-bounce GI) + 2x SSAA downsample + GGX roughness mip prefilter.
// Completely eliminates Minecraft-blocky 256x256 CPU-raytraced reflections AND bakes 100x faster!

struct PointLightGpu {
    pos_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_dir_inner: vec4<f32>,
    spot_params: vec4<f32>,
};

struct GlobalUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj_0: mat4x4<f32>,
    light_view_proj_1: mat4x4<f32>,
    shadow_params: vec4<f32>,
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    fog_color: vec4<f32>,
    env_box_min: vec4<f32>,
    env_box_max: vec4<f32>,
    env_probe_pos: vec4<f32>,
    irrad_min: vec4<f32>,
    irrad_max: vec4<f32>,
    env_sh: array<vec4<f32>, 9>,
    point_lights: array<PointLightGpu, 16>,
};

@group(0) @binding(0) var<uniform> globals: GlobalUniform;
@group(0) @binding(1) var shadow_map_0: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var irrad_vol: texture_3d<f32>;
@group(0) @binding(4) var env_sampler: sampler;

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

struct InstanceIn {
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) n0: vec4<f32>,
    @location(8) n1: vec4<f32>,
    @location(9) n2: vec4<f32>,
    @location(10) base_color: vec4<f32>,
    @location(11) emissive: vec4<f32>,
    @location(12) checker: vec4<f32>,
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

const PI: f32 = 3.14159265359;

@vertex
fn vs_probe(in: VertexIn, inst: InstanceIn) -> VertexOut {
    var out: VertexOut;
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let nmat = mat3x3<f32>(inst.n0.xyz, inst.n1.xyz, inst.n2.xyz);
    let wp = model * vec4<f32>(in.pos, 1.0);
    out.clip_pos = globals.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = normalize(nmat * in.normal);
    out.uv = in.uv;
    out.base_color = inst.base_color;
    out.emissive = inst.emissive;
    out.checker = inst.checker;
    return out;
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

fn sample_probe_shadow(wp: vec3<f32>, n: vec3<f32>, n_dot_l: f32) -> f32 {
    let inv_res = globals.sky_horizon.w;
    let texel = (2.0 * globals.shadow_params.z) * inv_res;
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let p = globals.light_view_proj_0 * vec4<f32>(wp + n * (texel * mix(0.35, 1.1, slope)), 1.0);
    let proj = p.xyz / p.w;
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, -proj.y * 0.5 + 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    let d = proj.z - (texel * mix(0.65, 1.4, slope)) / max(globals.shadow_params.x, 1.0);
    let r = inv_res * 1.4;
    let s0 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r, -r), d);
    let s1 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r, -r), d);
    let s2 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>(-r,  r), d);
    let s3 = textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv + vec2<f32>( r,  r), d);
    return (s0 + s1 + s2 + s3) * 0.25;
}

fn eval_sky_probe(dir: vec3<f32>) -> vec3<f32> {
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
    let sun_glow = pow(mu, 16.0) * 0.45;
    let sun_halo = pow(mu, 160.0) * 1.65;
    let sun_disk = smoothstep(0.9987, 0.99945, mu) * 11.0;
    col += globals.light_color.xyz * ((sun_glow + sun_halo + sun_disk) * sun_scale);
    return clamp(col * 1.85, vec3<f32>(0.0), vec3<f32>(14.0));
}

@fragment
fn fs_probe(in: VertexOut) -> @location(0) vec4<f32> {
    if (globals.camera_pos.w < -0.5 && in.world_pos.y < -0.002) {
        discard;
    }
    let n = normalize(in.world_normal);
    var albedo = in.base_color.xyz;
    var metallic = in.base_color.w;
    var roughness = clamp(in.emissive.w, 0.04, 1.0);
    var emissive = in.emissive.xyz;
    let is_textured = in.checker.w < -0.5;

    if (is_textured) {
        albedo = albedo * textureSample(albedo_tex, mat_samp, in.uv).rgb;
        let mr = textureSample(mr_tex, mat_samp, in.uv);
        roughness = clamp(roughness * mr.g, 0.04, 1.0);
        metallic = clamp(metallic * mr.b, 0.0, 1.0);
        emissive = emissive * textureSample(emissive_tex, mat_samp, in.uv).rgb;
    } else if (in.checker.w > 0.0) {
        let s = in.checker.w;
        let cx = floor(in.world_pos.x * s);
        let cz = floor(in.world_pos.z * s);
        let pat = ((cx + cz) % 2.0 + 2.0) % 2.0;
        let base_col = mix(albedo, in.checker.xyz, step(0.5, pat));
        let fp = abs(fract(in.world_pos.xz * s) - 0.5);
        let fw = max(fwidth(in.world_pos.x * s), fwidth(in.world_pos.z * s));
        let grout = smoothstep(0.470 - fw, 0.493 + fw * 0.5, max(fp.x, fp.y));
        albedo = mix(base_col, base_col * 0.42, grout * 0.90);
    }

    let l = normalize(globals.light_dir.xyz);
    let ndl = max(dot(n, l), 0.0);
    var rad = emissive;
    if (ndl > 0.001) {
        let sh = sample_probe_shadow(in.world_pos, n, ndl);
        rad += (albedo / PI) * (1.0 - metallic * 0.85) * globals.light_color.xyz * globals.light_color.w * ndl * sh;
    }

    let pl_count = i32(globals.fog_color.w);
    for (var i = 0; i < pl_count; i++) {
        let pl = globals.point_lights[i];
        let to_p = pl.pos_range.xyz - in.world_pos;
        let d2 = dot(to_p, to_p);
        let r2 = max(pl.pos_range.w * pl.pos_range.w, 0.01);
        if (d2 < r2) {
            let p_ndl = max(dot(n, to_p * inverseSqrt(max(d2, 1e-6))), 0.0);
            if (p_ndl > 0.0) {
                let w = clamp(1.0 - (d2 / r2) * (d2 / r2), 0.0, 1.0);
                rad += (albedo / PI) * (1.0 - metallic * 0.7) * pl.color_intensity.xyz * (pl.color_intensity.w * 1.85) * (w * w / (d2 + 0.36)) * p_ndl;
            }
        }
    }

    let enclosed_t = globals.env_probe_pos.w;
    let bmin = globals.env_box_min.xyz - vec3<f32>(0.25);
    let bmax = globals.env_box_max.xyz + vec3<f32>(0.25);
    let d_out = max(max(bmin - in.world_pos, in.world_pos - bmax), vec3<f32>(0.0));
    let in_room = enclosed_t * (1.0 - smoothstep(0.0, 0.90, length(d_out)));

    let hemi = n.y * 0.5 + 0.5;
    let asky_luma = dot(globals.ambient_sky.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sky_nat = mix(vec3<f32>(asky_luma), globals.ambient_sky.xyz, 0.42);
    let gnd_luma = dot(globals.ambient_ground.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let gnd_nat = mix(vec3<f32>(gnd_luma), globals.ambient_ground.xyz, 0.45);
    let sun_scale = clamp(globals.light_color.w / 13.5, 0.0, 4.0);
    let amb_scale_n = clamp(globals.ambient_sky.w / 0.26, 0.0, 4.0);
    let outdoor_irr = (sky_nat * mix(0.95, 1.95, hemi) + gnd_nat * mix(2.15, 0.65, hemi) * 0.85) * max(globals.ambient_sky.w, 0.20) * 1.32;

    let sh_raw = eval_sh(n);
    let sh_l = dot(sh_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sh_irr = mix(vec3<f32>(sh_l), sh_raw, 0.58);
    let down_facing = clamp(-n.y * 0.5 + 0.5, 0.0, 1.0);
    let up_facing = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let portal_facing = clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0);
    let floor_bounce = globals.light_color.xyz * ((0.068 * down_facing + 0.032 * portal_facing + 0.016) * sun_scale);
    let sky_portal = sky_nat * ((0.026 * up_facing + 0.012 * portal_facing) * amb_scale_n);
    var indoor_irr = sh_irr * 1.12 + floor_bounce + sky_portal;
    if (globals.irrad_min.w > 0.5 && in_room > 0.01) {
        let vol_raw = sample_irrad_vol(in.world_pos + n * 0.25, n);
        let vol_l = dot(vol_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
        let vol_irr = mix(vec3<f32>(vol_l), vol_raw, 0.92);
        indoor_irr = mix(indoor_irr, vol_irr * 1.24 + floor_bounce * 0.16, 0.80);
    }
    let irr = mix(outdoor_irr, indoor_irr, in_room);
    rad += albedo * (1.0 - metallic) * irr;
    if (metallic > 0.05) {
        let v_p = normalize(globals.camera_pos.xyz - in.world_pos);
        let r_p = reflect(-v_p, n);
        let env_p = mix(indoor_irr * 0.85, eval_sky_probe(r_p) * 0.42, clamp(r_p.y * 0.5 + 0.35, 0.0, 1.0));
        rad += albedo * metallic * env_p * mix(0.62, 0.95, 1.0 - roughness);
    }
    return vec4<f32>(clamp(rad, vec3<f32>(0.0), vec3<f32>(14.0)), 1.0);
}

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_probe_sky(@builtin(vertex_index) idx: u32) -> SkyOut {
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
fn fs_probe_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far_pt = globals.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(far_pt.xyz / far_pt.w - globals.camera_pos.xyz);
    return vec4<f32>(eval_sky_probe(dir), 1.0);
}

// --- 2x SSAA Downsample (1024x1024 scratch -> 512x512 cubemap mip 0, silky anti-aliased!) ---
@group(0) @binding(0) var src_face_tex: texture_2d<f32>;
@group(0) @binding(1) var src_face_samp: sampler;

struct FsQuadOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_quad(@builtin(vertex_index) idx: u32) -> FsQuadOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: FsQuadOut;
    out.clip_pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = vec2<f32>(pos[idx].x * 0.5 + 0.5, 0.5 - pos[idx].y * 0.5);
    return out;
}

@fragment
fn fs_downsample(in: FsQuadOut) -> @location(0) vec4<f32> {
    let dim = vec2<f32>(textureDimensions(src_face_tex));
    let off = 0.5 / max(dim, vec2<f32>(1.0));
    let uv = vec2<f32>(1.0 - in.uv.x, in.uv.y);
    let c0 = textureSampleLevel(src_face_tex, src_face_samp, uv + vec2<f32>(-off.x, -off.y), 0.0).rgb;
    let c1 = textureSampleLevel(src_face_tex, src_face_samp, uv + vec2<f32>( off.x, -off.y), 0.0).rgb;
    let c2 = textureSampleLevel(src_face_tex, src_face_samp, uv + vec2<f32>(-off.x,  off.y), 0.0).rgb;
    let c3 = textureSampleLevel(src_face_tex, src_face_samp, uv + vec2<f32>( off.x,  off.y), 0.0).rgb;
    return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
}

@fragment
fn fs_box_ds(in: FsQuadOut) -> @location(0) vec4<f32> {
    let dim = vec2<f32>(textureDimensions(src_face_tex));
    let off = 0.5 / max(dim, vec2<f32>(1.0));
    let uv = in.uv;
    let c0 = textureSampleLevel(src_face_tex, src_face_samp, uv + vec2<f32>(-off.x, -off.y), 0.0).rgb;
    let c1 = textureSampleLevel(src_face_tex, src_face_samp, uv + vec2<f32>( off.x, -off.y), 0.0).rgb;
    let c2 = textureSampleLevel(src_face_tex, src_face_samp, uv + vec2<f32>(-off.x,  off.y), 0.0).rgb;
    let c3 = textureSampleLevel(src_face_tex, src_face_samp, uv + vec2<f32>( off.x,  off.y), 0.0).rgb;
    return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
}

// --- GPU Hammersley GGX Prefilter Convolution with Colbert & Krivanek (2007) Filtered Importance Sampling ---
// Eliminates diagonal/radial streaking from thin bright skylights & louvers on glossy dark floor tiles!
struct PrefilterUniform {
    face_roughness: vec4<f32>, // x = face (0..5), y = roughness (0..1), z = sample_count, w = src_size
};

@group(0) @binding(0) var<uniform> pf: PrefilterUniform;
@group(0) @binding(1) var pf_cube: texture_cube<f32>;
@group(0) @binding(2) var pf_samp: sampler;

fn cube_face_dir_wgsl(face: u32, u: f32, v: f32) -> vec3<f32> {
    if (face == 0u) { return normalize(vec3<f32>( 1.0, -v, -u)); }
    if (face == 1u) { return normalize(vec3<f32>(-1.0, -v,  u)); }
    if (face == 2u) { return normalize(vec3<f32>( u,  1.0,  v)); }
    if (face == 3u) { return normalize(vec3<f32>( u, -1.0, -v)); }
    if (face == 4u) { return normalize(vec3<f32>( u, -v,  1.0)); }
    return normalize(vec3<f32>(-u, -v, -1.0));
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn importance_sample_ggx(u1: f32, u2: f32, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = max(roughness * roughness, 0.002);
    let phi = 2.0 * PI * u1;
    let cos_t = sqrt(max((1.0 - u2) / (1.0 + (a * a - 1.0) * u2), 0.0));
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let h = vec3<f32>(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

fn dist_ggx_pf(ndh: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

@fragment
fn fs_prefilter(in: FsQuadOut) -> @location(0) vec4<f32> {
    let face = u32(pf.face_roughness.x + 0.5);
    let roughness = clamp(pf.face_roughness.y, 0.02, 1.0);
    let count = u32(max(pf.face_roughness.z, 16.0));
    let src_size = max(pf.face_roughness.w, 64.0);
    let max_mip = max(log2(src_size) - 1.0, 0.0);
    let sa_texel = (4.0 * PI) / (6.0 * src_size * src_size);
    let u = in.uv.x * 2.0 - 1.0;
    let v = in.uv.y * 2.0 - 1.0;
    let n = cube_face_dir_wgsl(face, u, v);
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var i = 0u; i < count; i++) {
        let u1 = f32(i) / f32(count);
        let u2 = radical_inverse_vdc(i);
        let h = importance_sample_ggx(u1, u2, n, roughness);
        let ndh = max(dot(n, h), 0.0);
        let l = normalize(h * (2.0 * dot(n, h)) - n);
        let ndl = max(dot(n, l), 0.0);
        if (ndl > 0.0) {
            let d = dist_ggx_pf(ndh, roughness);
            let pdf = max((d * ndh) / (4.0 * max(ndh, 1e-4)), 1e-4);
            let sa_sample = 1.0 / (f32(count) * pdf);
            let mip_lod = select(clamp(0.5 * log2(max(sa_sample / sa_texel, 1.0)), 0.0, max_mip), 0.0, roughness < 0.04);
            sum += textureSampleLevel(pf_cube, pf_samp, l, mip_lod).rgb * ndl;
            wsum += ndl;
        }
    }
    let col = select(textureSampleLevel(pf_cube, pf_samp, n, 0.0).rgb, sum / max(wsum, 1e-4), wsum > 1e-4);
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(14.0)), 1.0);
}

// Fast 5-tap separable Gaussian blur for half-res planar floor reflection roughness mips
@fragment
fn fs_planar_blur_h(in: FsQuadOut) -> @location(0) vec4<f32> {
    let dim = vec2<f32>(textureDimensions(src_face_tex));
    let dx = 1.35 / max(dim.x, 1.0);
    let c0 = textureSampleLevel(src_face_tex, src_face_samp, in.uv, 0.0).rgb * 0.24;
    let c1 = (textureSampleLevel(src_face_tex, src_face_samp, in.uv + vec2<f32>(dx, 0.0), 0.0).rgb
            + textureSampleLevel(src_face_tex, src_face_samp, in.uv - vec2<f32>(dx, 0.0), 0.0).rgb) * 0.24;
    let c2 = (textureSampleLevel(src_face_tex, src_face_samp, in.uv + vec2<f32>(dx * 2.3, 0.0), 0.0).rgb
            + textureSampleLevel(src_face_tex, src_face_samp, in.uv - vec2<f32>(dx * 2.3, 0.0), 0.0).rgb) * 0.14;
    return vec4<f32>(c0 + c1 + c2, 1.0);
}

@fragment
fn fs_planar_blur_v(in: FsQuadOut) -> @location(0) vec4<f32> {
    let dim = vec2<f32>(textureDimensions(src_face_tex));
    let dy = 1.35 / max(dim.y, 1.0);
    let c0 = textureSampleLevel(src_face_tex, src_face_samp, in.uv, 0.0).rgb * 0.24;
    let c1 = (textureSampleLevel(src_face_tex, src_face_samp, in.uv + vec2<f32>(0.0, dy), 0.0).rgb
            + textureSampleLevel(src_face_tex, src_face_samp, in.uv - vec2<f32>(0.0, dy), 0.0).rgb) * 0.24;
    let c2 = (textureSampleLevel(src_face_tex, src_face_samp, in.uv + vec2<f32>(0.0, dy * 2.3), 0.0).rgb
            + textureSampleLevel(src_face_tex, src_face_samp, in.uv - vec2<f32>(0.0, dy * 2.3), 0.0).rgb) * 0.14;
    return vec4<f32>(c0 + c1 + c2, 1.0);
}

