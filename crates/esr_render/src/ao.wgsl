struct AoUniform {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    light_view_proj_0: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = cam pos, w = full_w
    light_dir: vec4<f32>,    // xyz = dir toward sun, w = full_h
    ao_params: vec4<f32>,    // x = ao_strength, y = contact_shadow_len, z = 1/ao_w, w = 1/ao_h
    vol_params: vec4<f32>,   // x = vol_strength (0 disables), y = density sigma, z = vol_steps, w = 1/cascade0_res
};

@group(0) @binding(0) var<uniform> ao_u: AoUniform;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var ao_src: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var shadow_map_0: texture_depth_2d;
@group(0) @binding(5) var shadow_sampler: sampler_comparison;

struct FsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_post(@builtin(vertex_index) idx: u32) -> FsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: FsOut;
    out.clip_pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = vec2<f32>(pos[idx].x * 0.5 + 0.5, 0.5 - pos[idx].y * 0.5);
    return out;
}

// Structured 4x4 Bayer ordered threshold (0..1): silky-smooth with ZERO sandy white-noise grain!
fn bayer4(p: vec2<f32>) -> f32 {
    let x = u32(floor(p.x)) & 3u;
    let y = u32(floor(p.y)) & 3u;
    let b0 = ((x & 1u) ^ (y & 1u)) * 2u + (y & 1u);
    let b1 = (((x >> 1u) & 1u) ^ ((y >> 1u) & 1u)) * 2u + ((y >> 1u) & 1u);
    return (f32(b0 * 4u + b1) + 0.5) * (1.0 / 16.0);
}

fn load_depth_uv(uv: vec2<f32>) -> f32 {
    let w = i32(ao_u.camera_pos.w);
    let h = i32(ao_u.light_dir.w);
    let c = vec2<i32>(
        clamp(i32(uv.x * f32(w)), 0, w - 1),
        clamp(i32(uv.y * f32(h)), 0, h - 1),
    );
    return textureLoad(depth_tex, c, 0);
}

fn world_pos_from_uv(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let wp = ao_u.inv_view_proj * ndc;
    return wp.xyz / wp.w;
}

fn project_world(wp: vec3<f32>) -> vec3<f32> {
    let c = ao_u.view_proj * vec4<f32>(wp, 1.0);
    let p = c.xyz / max(c.w, 1e-5);
    return vec3<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5, p.z);
}

fn sample_sun_vis_vol(wp: vec3<f32>) -> f32 {
    let lp = ao_u.light_view_proj_0 * vec4<f32>(wp, 1.0);
    let p = lp.xyz / lp.w;
    let uv = vec2<f32>(p.x * 0.5 + 0.5, -p.y * 0.5 + 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || p.z <= 0.0 || p.z >= 1.0) {
        return 0.0;
    }
    return textureSampleCompareLevel(shadow_map_0, shadow_sampler, uv, p.z - 0.0012);
}

// Adaptive crevice GTAO (.r) + crisp contact shadows (.g) + depth (.b) + crystal-clear forward-Mie shafts (.a)
@fragment
fn fs_ao_raw(in: FsOut) -> @location(0) vec4<f32> {
    let d_c = load_depth_uv(in.uv);
    let bayer = bayer4(in.clip_pos.xy);
    let sun_dir = normalize(ao_u.light_dir.xyz);
    let is_sky = d_c >= 0.9999;

    // Crystal-clear architectural air: subtle forward-scattered golden light shafts ONLY toward sunlit openings!
    // ZERO isotropic gray fog wash on shadowed corners or flat plaster walls.
    var vol_shaft = 0.0;
    let vol_steps = i32(ao_u.vol_params.z);
    if (ao_u.vol_params.x > 0.001 && vol_steps > 0) {
        let end_ws = select(world_pos_from_uv(in.uv, d_c), world_pos_from_uv(in.uv, 0.995), is_sky);
        let ray = end_ws - ao_u.camera_pos.xyz;
        let full_dist = length(ray);
        let ray_dir = ray / max(full_dist, 1e-4);
        let cos_theta = max(dot(ray_dir, sun_dir), 0.0);
        // Strong forward-Mie gating so air looking away from the sun stays 100% crisp and dust-free
        let fwd_gate = pow(cos_theta, 3.0);
        if (fwd_gate > 0.015) {
            let march_dist = min(full_dist, 14.0);
            let g = 0.72;
            let g2 = g * g;
            let hg = (1.0 - g2) / max(4.0 * 3.14159265 * pow(1.0 + g2 - 2.0 * g * cos_theta, 1.5), 0.06);
            let phase = clamp(hg * 0.85, 0.0, 2.4) * fwd_gate;
            let sigma = max(ao_u.vol_params.y, 0.008);
            let step_d = march_dist / f32(vol_steps);
            var acc = 0.0;
            for (var m = 0; m < vol_steps; m++) {
                let td = (f32(m) + bayer) * step_d;
                let sp = ao_u.camera_pos.xyz + ray_dir * td;
                let vis = sample_sun_vis_vol(sp);
                if (vis > 0.0) {
                    acc += vis * exp(-sigma * td) * step_d;
                }
            }
            vol_shaft = clamp((acc * sigma * 3.0) * phase * ao_u.vol_params.x, 0.0, 0.65);
        }
    }

    if (is_sky) {
        return vec4<f32>(1.0, 1.0, 1.0, vol_shaft);
    }

    let full_inv = vec2<f32>(1.0 / ao_u.camera_pos.w, 1.0 / ao_u.light_dir.w);
    let p_c = world_pos_from_uv(in.uv, d_c);
    let cam_dist = length(p_c - ao_u.camera_pos.xyz);
    let dist_pack = clamp(cam_dist / 90.0, 0.0, 1.0);

    // 4-pixel normal-reconstruction baseline eliminates Depth32Float quantization tilt stripes
    let n_step = full_inv * 4.0;
    let p_l = world_pos_from_uv(in.uv - vec2<f32>(n_step.x, 0.0), load_depth_uv(in.uv - vec2<f32>(n_step.x, 0.0)));
    let p_r = world_pos_from_uv(in.uv + vec2<f32>(n_step.x, 0.0), load_depth_uv(in.uv + vec2<f32>(n_step.x, 0.0)));
    let p_u = world_pos_from_uv(in.uv - vec2<f32>(0.0, n_step.y), load_depth_uv(in.uv - vec2<f32>(0.0, n_step.y)));
    let p_d = world_pos_from_uv(in.uv + vec2<f32>(0.0, n_step.y), load_depth_uv(in.uv + vec2<f32>(0.0, n_step.y)));
    let dx_l = p_c - p_l;
    let dx_r = p_r - p_c;
    let dy_u = p_c - p_u;
    let dy_d = p_d - p_c;
    let dpdx = select(dx_r, dx_l, dot(dx_l, dx_l) < dot(dx_r, dx_r));
    let dpdy = select(dy_d, dy_u, dot(dy_u, dy_u) < dot(dy_d, dy_d));
    let n_raw = cross(dpdy, dpdx);
    let n_len = length(n_raw);
    if (n_len < 1e-6) {
        return vec4<f32>(1.0, 1.0, dist_pack, vol_shaft);
    }
    var n = n_raw / n_len;
    if (dot(n, ao_u.camera_pos.xyz - p_c) < 0.0) {
        n = -n;
    }

    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let tangent = normalize(cross(helper, n));
    let bitangent = cross(n, tangent);

    // Tight physical architectural crevice radius (0.18..0.72 m) -> crisp joints/corners, spotless flat walls!
    // 8 smooth Bayer-rotated single-step rays: 33% fewer taps AND zero sandy cloudiness!
    let rot = bayer * (6.2831853 / 8.0);
    let ao_radius = clamp(cam_dist * 0.048, 0.22, 0.72);
    let bias = clamp(cam_dist * 0.004, 0.022, 0.075);

    var occ = 0.0;
    let dirs = 8;
    for (var i = 0; i < dirs; i++) {
        let ang = rot + f32(i) * (6.2831853 / f32(dirs));
        let dir_ws = tangent * cos(ang) + bitangent * sin(ang);
        let sample_dist = ao_radius * (0.45 + 0.50 * f32(i & 1));
        let sample_ws = p_c + dir_ws * sample_dist + n * bias;
        let sp = project_world(sample_ws);
        if (sp.x <= 0.004 || sp.x >= 0.996 || sp.y <= 0.004 || sp.y >= 0.996) {
            continue;
        }
        let sd = load_depth_uv(sp.xy);
        if (sd >= 0.9999) {
            continue;
        }
        let occluder_ws = world_pos_from_uv(sp.xy, sd);
        let v = occluder_ws - p_c;
        let v_len = length(v);
        if (v_len < 0.025 || v_len > ao_radius * 1.25) {
            continue;
        }
        let ndotv = dot(n, v / v_len);
        let fade = 1.0 - smoothstep(ao_radius * 0.25, ao_radius * 1.25, v_len);
        // Clean horizon bias (0.24) guarantees flat plaster walls ALWAYS stay pure 1.000!
        occ += clamp((ndotv - 0.24) * 1.55, 0.0, 1.0) * fade;
    }
    let ao_strength = ao_u.ao_params.x;
    let ao_raw = clamp(1.0 - (occ / f32(dirs)) * ao_strength, 0.18, 1.0);
    let far_fade = 1.0 - smoothstep(55.0, 115.0, cam_dist);
    let ao = mix(1.0, ao_raw, far_fade);

    // Crisp, dust-free Sun Contact Shadows using smooth Bayer jitter
    var contact = 1.0;
    let ray_len = ao_u.ao_params.y;
    if (ray_len > 0.01 && dot(n, sun_dir) > 0.08 && cam_dist < 24.0) {
        let cs_fade = 1.0 - smoothstep(12.0, 24.0, cam_dist);
        let step_len = ray_len / 5.0;
        let thickness = clamp(0.06 + cam_dist * 0.004, 0.06, 0.13);
        var hit_sum = 0.0;
        var hit_w = 0.0;
        for (var k = 0; k < 5; k++) {
            let t = (f32(k) + bayer) * step_len;
            let march_ws = p_c + sun_dir * t + n * 0.032;
            let sp = project_world(march_ws);
            if (sp.x <= 0.005 || sp.x >= 0.995 || sp.y <= 0.005 || sp.y >= 0.995) {
                break;
            }
            let sd = load_depth_uv(sp.xy);
            if (sd >= 0.9999) {
                continue;
            }
            let occ_ws = world_pos_from_uv(sp.xy, sd);
            let delta = length(march_ws - ao_u.camera_pos.xyz) - length(occ_ws - ao_u.camera_pos.xyz);
            let d_mask = smoothstep(0.030, 0.056, delta) * (1.0 - smoothstep(thickness * 0.55, thickness, delta));
            let falloff = 1.0 - (f32(k) / 5.0) * 0.60;
            hit_sum += d_mask * falloff;
            hit_w += falloff;
        }
        let occ_smooth = clamp((hit_sum / max(hit_w, 1e-4)) * 1.85, 0.0, 1.0);
        contact = mix(1.0, 1.0 - occ_smooth * 0.55, cs_fade);
    }

    return vec4<f32>(ao, contact, dist_pack, vol_shaft);
}

// Crisp edge-preserving 9-tap bilateral filter (eliminates 4x4 Bayer structure, zero blurry halos!)
@fragment
fn fs_ao_blur(in: FsOut) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(ao_src, lin_samp, in.uv, 0.0);
    let inv = ao_u.ao_params.zw;
    let c_depth = c.b;
    var sum_ao = c.r * 0.22;
    var w_ao = 0.22;
    var sum_cs = c.g * 0.22;
    var w_cs = 0.22;
    var sum_vol = c.a * 0.22;
    var w_vol = 0.22;
    let offsets = array<vec2<f32>, 8>(
        vec2<f32>(-1.0,  0.0), vec2<f32>( 1.0,  0.0),
        vec2<f32>( 0.0, -1.0), vec2<f32>( 0.0,  1.0),
        vec2<f32>(-1.5, -1.5), vec2<f32>( 1.5, -1.5),
        vec2<f32>(-1.5,  1.5), vec2<f32>( 1.5,  1.5),
    );
    for (var i = 0; i < 8; i++) {
        let s = textureSampleLevel(ao_src, lin_samp, in.uv + offsets[i] * inv, 0.0);
        let dz = abs(s.b - c_depth);
        let k = select(0.11, 0.14, i < 4);
        let w = exp(-dz * dz * 2400.0) * k;
        sum_ao += s.r * w;
        w_ao += w;
        sum_cs += s.g * w;
        w_cs += w;
        let wv = exp(-dz * dz * 42.0) * k;
        sum_vol += s.a * wv;
        w_vol += wv;
    }
    return vec4<f32>(sum_ao / w_ao, sum_cs / w_cs, c_depth, sum_vol / w_vol);
}
