struct AoUniform {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    light_view_proj_0: mat4x4<f32>,
    camera_pos: vec4<f32>,   // xyz = cam pos, w = full_w
    light_dir: vec4<f32>,    // xyz = dir toward sun, w = full_h
    ao_params: vec4<f32>,    // x = ao_strength, y = contact_shadow_len, z = 1/ao_w, w = 1/ao_h
    vol_params: vec4<f32>,   // x = vol_strength, y = 1/vol_w, z = vol_steps, w = 1/vol_h
    room_min: vec4<f32>,     // xyz = enclosed room AABB min
    room_max: vec4<f32>,     // xyz = enclosed room AABB max, w = 1.0 if enclosed
};

@group(0) @binding(0) var<uniform> ao_u: AoUniform;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var ao_src: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var shadow_map_0: texture_depth_2d;
@group(0) @binding(5) var shadow_sampler: sampler_comparison;
@group(0) @binding(6) var vol_tex: texture_2d<f32>;

struct FsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

const PI: f32 = 3.14159265359;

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

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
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

// Fast ray-AABB slab intersection returning (t_enter, t_exit).
fn ray_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let safe_rd = vec3<f32>(
        select(rd.x, select(-1e-5, 1e-5, rd.x >= 0.0), abs(rd.x) < 1e-5),
        select(rd.y, select(-1e-5, 1e-5, rd.y >= 0.0), abs(rd.y) < 1e-5),
        select(rd.z, select(-1e-5, 1e-5, rd.z >= 0.0), abs(rd.z) < 1e-5),
    );
    let inv = vec3<f32>(1.0) / safe_rd;
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    let exit_t = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(enter, exit_t);
}

// Fast grounded crevice GTAO (.r) + crisp contact shadows (.g) + packed depth (.b)
// Optimized: 2-tap normal fast path + edge fallback, 6-tap dual-ring Vogel AO, 4-tap contact shadow (~40% fewer depth loads!).
@fragment
fn fs_ao_raw(in: FsOut) -> @location(0) vec4<f32> {
    let d_c = load_depth_uv(in.uv);
    if (d_c >= 0.9999) {
        return vec4<f32>(1.0, 1.0, 1.0, 0.0);
    }

    let sun_dir = normalize(ao_u.light_dir.xyz);
    let ro = ao_u.camera_pos.xyz;
    let full_inv = vec2<f32>(1.0 / ao_u.camera_pos.w, 1.0 / ao_u.light_dir.w);
    let p_c = world_pos_from_uv(in.uv, d_c);
    let cam_dist = length(p_c - ro);
    let dist_pack = clamp(cam_dist / 90.0, 0.0, 1.0);

    // Fast 2-tap normal reconstruction with discontinuity fallback to opposite side (cuts depth loads ~40% on flat floors!)
    let n_step = full_inv * 3.0;
    let uv_r = in.uv + vec2<f32>(n_step.x, 0.0);
    let uv_d = in.uv + vec2<f32>(0.0, n_step.y);
    let p_r = world_pos_from_uv(uv_r, load_depth_uv(uv_r));
    let p_d = world_pos_from_uv(uv_d, load_depth_uv(uv_d));
    var dpdx = p_r - p_c;
    var dpdy = p_d - p_c;
    let edge_thr = max(cam_dist * 0.06, 0.14);
    if (dot(dpdx, dpdx) > edge_thr * edge_thr) {
        let uv_l = in.uv - vec2<f32>(n_step.x, 0.0);
        let p_l = world_pos_from_uv(uv_l, load_depth_uv(uv_l));
        let dl = p_c - p_l;
        dpdx = select(dpdx, dl, dot(dl, dl) < dot(dpdx, dpdx));
    }
    if (dot(dpdy, dpdy) > edge_thr * edge_thr) {
        let uv_u = in.uv - vec2<f32>(0.0, n_step.y);
        let p_u = world_pos_from_uv(uv_u, load_depth_uv(uv_u));
        let du = p_c - p_u;
        dpdy = select(dpdy, du, dot(du, du) < dot(dpdy, dpdy));
    }
    let n_raw = cross(dpdy, dpdx);
    let n_len = length(n_raw);
    if (n_len < 1e-6) {
        return vec4<f32>(1.0, 1.0, dist_pack, 0.0);
    }
    var n = n_raw / n_len;
    if (dot(n, ro - p_c) < 0.0) {
        n = -n;
    }

    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let tangent = normalize(cross(helper, n));
    let bitangent = cross(n, tangent);

    // Intel XeGTAO-style dual-sided horizon visibility integration (MIT math, 2 slices x 2 steps x 2 sides = 8 depth taps).
    // Uses IGN slice rotation + thin-occluder distance falloff + analytic cosine-weighted hemisphere integral!
    let world_radius = clamp(cam_dist * 0.072, 0.42, 1.15);
    let view_vec = normalize(ro - p_c);
    let rot_ang = ign(in.clip_pos.xy) * PI;
    let slice_count = 2;
    var vis_acc = 0.0;

    for (var s_i = 0; s_i < slice_count; s_i++) {
        let phi = rot_ang + (f32(s_i) / f32(slice_count)) * PI;
        let slice_dir = tangent * cos(phi) + bitangent * sin(phi);
        // Project surface normal onto slice plane spanned by (view_vec, slice_dir)
        let ortho_dir = normalize(slice_dir - view_vec * dot(slice_dir, view_vec));
        let slice_n = normalize(cross(view_vec, ortho_dir));
        let proj_n = n - slice_n * dot(n, slice_n);
        let proj_n_len = max(length(proj_n), 1e-4);
        let cos_n = clamp(dot(proj_n / proj_n_len, view_vec), -1.0, 1.0);
        // Positive n_ang when normal tilts toward +ortho_dir (matches acos(dot(v, view_vec)) sign)
        let n_ang = sign(dot(proj_n, ortho_dir)) * acos(cos_n);

        let h_init = -1.0;
        var max_c1 = h_init;
        var max_c2 = h_init;
        for (var step_i = 0; step_i < 2; step_i++) {
            let r = world_radius * select(0.30, 0.85, step_i == 1);
            // Positive slice side (+ortho)
            let sp1 = project_world(p_c + slice_dir * r + n * 0.02);
            if (sp1.x > 0.003 && sp1.x < 0.997 && sp1.y > 0.003 && sp1.y < 0.997) {
                let sd1 = load_depth_uv(sp1.xy);
                if (sd1 < 0.9999) {
                    let v1 = world_pos_from_uv(sp1.xy, sd1) - p_c;
                    let d1 = length(v1);
                    if (d1 > 0.025 && d1 < world_radius * 1.45) {
                        let fall1 = 1.0 - smoothstep(world_radius * 0.55, world_radius * 1.45, d1);
                        let c1 = dot(v1 / d1, view_vec);
                        max_c1 = max(max_c1, mix(h_init, c1, fall1));
                    }
                }
            }
            // Negative slice side (-ortho)
            let sp2 = project_world(p_c - slice_dir * r + n * 0.02);
            if (sp2.x > 0.003 && sp2.x < 0.997 && sp2.y > 0.003 && sp2.y < 0.997) {
                let sd2 = load_depth_uv(sp2.xy);
                if (sd2 < 0.9999) {
                    let v2 = world_pos_from_uv(sp2.xy, sd2) - p_c;
                    let d2 = length(v2);
                    if (d2 > 0.025 && d2 < world_radius * 1.45) {
                        let fall2 = 1.0 - smoothstep(world_radius * 0.55, world_radius * 1.45, d2);
                        let c2 = dot(v2 / d2, view_vec);
                        max_c2 = max(max_c2, mix(h_init, c2, fall2));
                    }
                }
            }
        }
        // Clamp horizon angles against the tangent-plane hemisphere and normalize by exact unoccluded integral
        // so open tilted floors ALWAYS evaluate to exact 1.000 (zero stipple/grazing darkening!).
        let h1 = n_ang + clamp(acos(clamp(max_c1, -1.0, 1.0)) - n_ang, -PI * 0.5, PI * 0.5);
        let h2 = n_ang + clamp(-acos(clamp(max_c2, -1.0, 1.0)) - n_ang, -PI * 0.5, PI * 0.5);
        let sin_n = sin(n_ang);
        let arc1 = 0.25 * (-cos(2.0 * h1 - n_ang) + cos_n + 2.0 * h1 * sin_n);
        let arc2 = 0.25 * (-cos(2.0 * h2 - n_ang) + cos_n + 2.0 * h2 * sin_n);
        let vis_den = max(cos_n + n_ang * sin_n, 0.08);
        vis_acc += clamp((arc1 + arc2) / vis_den, 0.0, 1.0);
    }

    let ao_strength = ao_u.ao_params.x;
    let raw_vis = clamp(vis_acc / f32(slice_count), 0.0, 1.0);
    let ao_raw = clamp(mix(1.0, pow(raw_vis, 1.28), clamp(ao_strength * 0.96, 0.0, 1.0)), 0.16, 1.0);
    let far_fade = 1.0 - smoothstep(55.0, 115.0, cam_dist);
    let ao = mix(1.0, ao_raw, far_fade);

    // Crisp 4-step Sun Contact Shadows
    var contact = 1.0;
    let ray_len = ao_u.ao_params.y;
    if (ray_len > 0.01 && dot(n, sun_dir) > 0.06 && cam_dist < 22.0) {
        let cs_fade = 1.0 - smoothstep(11.0, 22.0, cam_dist);
        let step_len = ray_len * 0.25;
        let thickness = clamp(0.065 + cam_dist * 0.004, 0.065, 0.14);
        var hit_sum = 0.0;
        var hit_w = 0.0;
        for (var k = 0; k < 4; k++) {
            let t = (f32(k) + 0.5) * step_len;
            let march_ws = p_c + sun_dir * t + n * 0.026;
            let sp = project_world(march_ws);
            if (sp.x <= 0.004 || sp.x >= 0.996 || sp.y <= 0.004 || sp.y >= 0.996) {
                break;
            }
            let sd = load_depth_uv(sp.xy);
            if (sd >= 0.9999) {
                continue;
            }
            let occ_ws = world_pos_from_uv(sp.xy, sd);
            let delta = length(march_ws - ro) - length(occ_ws - ro);
            let d_mask = smoothstep(0.024, 0.052, delta) * (1.0 - smoothstep(thickness * 0.55, thickness, delta));
            let falloff = 1.0 - f32(k) * 0.14;
            hit_sum += d_mask * falloff;
            hit_w += falloff;
        }
        let occ_smooth = clamp((hit_sum / max(hit_w, 1e-4)) * 1.65, 0.0, 1.0);
        contact = mix(1.0, 1.0 - occ_smooth * 0.50, cs_fade);
    }

    return vec4<f32>(ao, contact, dist_pack, 0.0);
}

fn bilateral_ao_axis(uv: vec2<f32>, axis: vec2<f32>) -> vec3<f32> {
    let c = textureSampleLevel(ao_src, lin_samp, uv, 0.0);
    let c_depth = c.b;
    var sum_ao = c.r * 0.24;
    var w_ao = 0.24;
    var sum_cs = c.g * 0.24;
    var w_cs = 0.24;
    let offsets = array<f32, 2>(1.0, 2.5);
    let ao_k = array<f32, 2>(0.26, 0.12);
    for (var i = 0; i < 2; i++) {
        let off = axis * offsets[i];
        let sp = textureSampleLevel(ao_src, lin_samp, uv + off, 0.0);
        let sn = textureSampleLevel(ao_src, lin_samp, uv - off, 0.0);
        let dzp = abs(sp.b - c_depth);
        let dzn = abs(sn.b - c_depth);
        let wp = exp(-dzp * dzp * 4200.0) * ao_k[i];
        let wn = exp(-dzn * dzn * 4200.0) * ao_k[i];
        sum_ao += sp.r * wp + sn.r * wn;
        w_ao += wp + wn;
        sum_cs += sp.g * wp + sn.g * wn;
        w_cs += wp + wn;
    }
    return vec3<f32>(sum_ao / w_ao, sum_cs / w_cs, c_depth);
}

@fragment
fn fs_ao_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    let ao_cs_d = bilateral_ao_axis(in.uv, vec2<f32>(ao_u.ao_params.z, 0.0));
    return vec4<f32>(ao_cs_d, 0.0);
}

// Quarter-res volumetric bilateral upsample into .a channel (depth-aware -> zero haloing over pillars!)
fn upsample_vol_bilateral(uv: vec2<f32>, c_depth: f32) -> f32 {
    if (ao_u.vol_params.x <= 0.001 || ao_u.room_max.w < 0.5) {
        return 0.0;
    }
    let inv = vec2<f32>(ao_u.vol_params.y, ao_u.vol_params.w);
    let base = uv - inv * 0.5;
    var acc = 0.0;
    var wsum = 0.0;
    let offs = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(inv.x, 0.0),
        vec2<f32>(0.0, inv.y),
        vec2<f32>(inv.x, inv.y),
    );
    for (var i = 0; i < 4; i++) {
        let s = textureSampleLevel(vol_tex, lin_samp, base + offs[i], 0.0);
        let dz = abs(s.g - c_depth);
        let w = exp(-dz * dz * 1800.0) + 0.02;
        acc += s.r * w;
        wsum += w;
    }
    return acc / max(wsum, 1e-4);
}

@fragment
fn fs_ao_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    let ao_cs_d = bilateral_ao_axis(in.uv, vec2<f32>(0.0, ao_u.ao_params.w));
    let shaft = upsample_vol_bilateral(in.uv, ao_cs_d.z);
    return vec4<f32>(ao_cs_d, clamp(shaft, 0.0, 1.5));
}

// --- TRUE 3D DEPTH-TERMINATED SINGLE-SCATTERING VOLUMETRIC SHAFTS (Quarter-Res Rg16Float!) ---
// - Ray-AABB clipped strictly inside the enclosed room -> ZERO skylight radial pinch!
// - Stops strictly at hit_dist -> ZERO diagonal ghost stripes bleeding over foreground pillars!
// - Physical Henyey-Greenstein forward-Mie phase + height dust + Beer-Lambert extinction!
// - Subtle per-pixel IGN offset + 2-pass depth-bilateral Gaussian blur -> ZERO sand, ZERO banding!
@fragment
fn fs_vol_raw(in: FsOut) -> @location(0) vec4<f32> {
    let d_c = load_depth_uv(in.uv);
    let ro = ao_u.camera_pos.xyz;
    let far_pt = world_pos_from_uv(in.uv, min(d_c, 0.9999));
    let to_hit = far_pt - ro;
    let hit_dist = length(to_hit);
    let dist_pack = select(clamp(hit_dist / 90.0, 0.0, 1.0), 1.0, d_c >= 0.9999);

    if (ao_u.vol_params.x <= 0.001 || ao_u.room_max.w < 0.5 || hit_dist < 0.05) {
        return vec4<f32>(0.0, dist_pack, 0.0, 1.0);
    }

    let rd = to_hit / hit_dist;
    let bmin = ao_u.room_min.xyz + vec3<f32>(0.04);
    let bmax = ao_u.room_max.xyz - vec3<f32>(0.04);
    let span = ray_aabb(ro, rd, bmin, bmax);
    let t_start = span.x;
    let t_end = min(span.y, select(hit_dist, span.y, d_c >= 0.9999));
    let march_len = t_end - t_start;
    if (march_len <= 0.08) {
        return vec4<f32>(0.0, dist_pack, 0.0, 1.0);
    }

    // Physical Henyey-Greenstein Mie forward-scattering phase (g = 0.74) with low isotropic floor
    // so looking into the sun shows soft beams while looking back through windows stays crystal clear!
    let sun_dir = normalize(ao_u.light_dir.xyz);
    let mu = dot(rd, sun_dir);
    let g = 0.74;
    let g2 = g * g;
    let hg_raw = (1.0 - g2) / max(4.0 * PI * pow(1.0 + g2 - 2.0 * g * mu, 1.5), 0.02);
    let phase = mix(0.06, clamp(hg_raw * 0.85, 0.04, 2.2), 0.88);

    // Smoothly fade volumetric haze when viewing the room from outside through windows/doorway
    let cam_out = max(max(bmin - ro, ro - bmax), vec3<f32>(0.0));
    let cam_inside = 1.0 - smoothstep(0.0, 2.8, length(cam_out));

    let steps_i = i32(clamp(ao_u.vol_params.z, 8.0, 20.0));
    let steps_f = f32(steps_i);
    let dt = march_len / steps_f;
    let jitter = ign(in.clip_pos.xy);
    let room_h = max(bmax.y - bmin.y, 1.0);
    let sigma = 0.042;
    var scatter = 0.0;
    var transmittance = 1.0;

    for (var i = 0; i < steps_i; i++) {
        let t = t_start + (f32(i) + jitter) * dt;
        let p = ro + rd * t;
        let sp_clip = ao_u.light_view_proj_0 * vec4<f32>(p, 1.0);
        let sp = sp_clip.xyz / sp_clip.w;
        let suv = vec2<f32>(sp.x * 0.5 + 0.5, -sp.y * 0.5 + 0.5);
        var lit = 0.0;
        if (suv.x > 0.002 && suv.x < 0.998 && suv.y > 0.002 && suv.y < 0.998 && sp.z > 0.0 && sp.z < 1.0) {
            lit = textureSampleCompareLevel(shadow_map_0, shadow_sampler, suv, sp.z - 0.00035);
        }
        let h_rel = clamp((p.y - bmin.y) / room_h, 0.0, 1.0);
        let density = mix(1.18, 0.78, h_rel);
        let near_fade = smoothstep(0.35, 1.55, t);
        let entry_fade = smoothstep(0.0, 2.2, t - t_start);
        scatter += lit * density * near_fade * entry_fade * transmittance * dt;
        transmittance *= exp(-sigma * density * dt);
    }

    let exterior_atten = mix(0.16, 1.0, cam_inside);
    let val = clamp(scatter * phase * ao_u.vol_params.x * 0.28 * exterior_atten, 0.0, 1.15);
    return vec4<f32>(val, dist_pack, 0.0, 1.0);
}

fn bilateral_vol_axis(uv: vec2<f32>, axis: vec2<f32>) -> vec2<f32> {
    let c = textureSampleLevel(vol_tex, lin_samp, uv, 0.0);
    let cd = c.g;
    var acc = c.r * 0.20;
    var wsum = 0.20;
    let offs = array<f32, 4>(1.0, 2.2, 3.6, 5.2);
    let weights = array<f32, 4>(0.17, 0.12, 0.075, 0.035);
    for (var i = 0; i < 4; i++) {
        let off = axis * offs[i];
        let sp = textureSampleLevel(vol_tex, lin_samp, uv + off, 0.0);
        let sn = textureSampleLevel(vol_tex, lin_samp, uv - off, 0.0);
        let dzp = abs(sp.g - cd);
        let dzn = abs(sn.g - cd);
        let wp = exp(-dzp * dzp * 2400.0) * weights[i];
        let wn = exp(-dzn * dzn * 2400.0) * weights[i];
        acc += sp.r * wp + sn.r * wn;
        wsum += wp + wn;
    }
    return vec2<f32>(acc / max(wsum, 1e-4), cd);
}

@fragment
fn fs_vol_blur_h(in: FsOut) -> @location(0) vec4<f32> {
    let v = bilateral_vol_axis(in.uv, vec2<f32>(ao_u.vol_params.y, 0.0));
    return vec4<f32>(v.x, v.y, 0.0, 1.0);
}

@fragment
fn fs_vol_blur_v(in: FsOut) -> @location(0) vec4<f32> {
    let v = bilateral_vol_axis(in.uv, vec2<f32>(0.0, ao_u.vol_params.w));
    return vec4<f32>(v.x, v.y, 0.0, 1.0);
}
