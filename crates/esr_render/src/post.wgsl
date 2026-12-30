struct PostUniform {
    params: vec4<f32>, // x = exposure, y = bloom_strength, z = bloom_threshold, w = blur_dir_x (0/1)
    texel: vec4<f32>,  // xy = 1/w, 1/h, zw = unused
};

@group(0) @binding(0) var<uniform> post: PostUniform;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;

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

fn dither_hash(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(max(x, vec3<f32>(0.00001)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x / 12.92;
    let hi = pow(max((x + 0.055) / 1.055, vec3<f32>(0.00001)), vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

@fragment
fn fs_bright(in: FsOut) -> @location(0) vec4<f32> {
    let col = textureSample(hdr_tex, lin_samp, in.uv).rgb;
    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let th = post.params.z;
    let knee = max(th * 0.55, 0.001);
    var soft = luma - th + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee);
    let contrib = max(soft, luma - th) / max(luma, 0.0001);
    let out_col = clamp(col * contrib, vec3<f32>(0.0), vec3<f32>(6.0));
    return vec4<f32>(out_col, 1.0);
}

@fragment
fn fs_blur(in: FsOut) -> @location(0) vec4<f32> {
    let dir = select(vec2<f32>(0.0, post.texel.y), vec2<f32>(post.texel.x, 0.0), post.params.w > 0.5);
    var sum = textureSample(hdr_tex, lin_samp, in.uv).rgb * 0.227027;
    sum += textureSample(hdr_tex, lin_samp, in.uv + dir * 1.384615).rgb * 0.316216;
    sum += textureSample(hdr_tex, lin_samp, in.uv - dir * 1.384615).rgb * 0.316216;
    sum += textureSample(hdr_tex, lin_samp, in.uv + dir * 3.230769).rgb * 0.070270;
    sum += textureSample(hdr_tex, lin_samp, in.uv - dir * 3.230769).rgb * 0.070270;
    return vec4<f32>(sum, 1.0);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn combine_and_tonemap(uv: vec2<f32>) -> vec3<f32> {
    let hdr = textureSample(hdr_tex, lin_samp, uv).rgb;
    let bloom = textureSample(bloom_tex, lin_samp, uv).rgb;
    var col = hdr + bloom * post.params.y;
    let p = uv * 2.0 - 1.0;
    let vig = 1.0 - dot(p, p) * 0.075;
    col = col * clamp(vig, 0.78, 1.0);
    return aces_tonemap(col * post.params.x);
}

// Low-preset direct linear output (skips FXAA pass for ultra-low devices)
@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    let mapped = combine_and_tonemap(in.uv);
    var out_col = mapped;
    // Optional fast CAS-style sharpening when upscaling from internal render_scale < 1.0
    if (post.texel.z > 0.01) {
        let inv = post.texel.xy;
        let uv = in.uv;
        let exposure = post.params.x;
        var srgb = linear_to_srgb(mapped);
        let n = linear_to_srgb(aces_tonemap(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(0.0, -inv.y), 0.0).rgb * exposure));
        let s = linear_to_srgb(aces_tonemap(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(0.0,  inv.y), 0.0).rgb * exposure));
        let w = linear_to_srgb(aces_tonemap(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(-inv.x, 0.0), 0.0).rgb * exposure));
        let e = linear_to_srgb(aces_tonemap(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( inv.x, 0.0), 0.0).rgb * exposure));
        let mn = min(srgb, min(min(n, s), min(w, e)));
        let mx = max(srgb, max(max(n, s), max(w, e)));
        let amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3<f32>(0.001)), vec3<f32>(0.0), vec3<f32>(1.0));
        let wt = sqrt(amp) * (-0.18 * post.texel.z);
        srgb = clamp((srgb + (n + s + w + e) * wt) / (1.0 + 4.0 * wt), vec3<f32>(0.0), vec3<f32>(1.0));
        out_col = srgb_to_linear(srgb);
    }
    let dither = (dither_hash(in.clip_pos.xy) - 0.5) * (1.0 / 255.0);
    return vec4<f32>(clamp(out_col + dither, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// Tonemap to perceptual sRGB + pack Rec.709 luma into alpha for FXAA 3.11 edge detection
@fragment
fn fs_tonemap_luma(in: FsOut) -> @location(0) vec4<f32> {
    let mapped = combine_and_tonemap(in.uv);
    let srgb = linear_to_srgb(mapped);
    let luma = dot(srgb, vec3<f32>(0.299, 0.587, 0.114));
    return vec4<f32>(srgb, luma);
}

// Lightweight FXAA 3.11 Quality (0 MSAA VRAM, ~0.1-0.2ms on integrated GPUs)
@fragment
fn fs_fxaa(in: FsOut) -> @location(0) vec4<f32> {
    let inv = post.texel.xy;
    let uv = in.uv;

    let c_m = textureSampleLevel(hdr_tex, lin_samp, uv, 0.0);
    let luma_m = c_m.a;
    let luma_n = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( 0.0, -inv.y), 0.0).a;
    let luma_s = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( 0.0,  inv.y), 0.0).a;
    let luma_w = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(-inv.x,  0.0), 0.0).a;
    let luma_e = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( inv.x,  0.0), 0.0).a;

    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let luma_range = luma_max - luma_min;

    let dither = (dither_hash(in.clip_pos.xy) - 0.5) * (1.0 / 255.0);

    // Fast early-out on flat regions
    if (luma_range < max(0.0156, luma_max * 0.063)) {
        let lin = srgb_to_linear(c_m.rgb + dither);
        return vec4<f32>(lin, 1.0);
    }

    let luma_nw = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(-inv.x, -inv.y), 0.0).a;
    let luma_ne = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( inv.x, -inv.y), 0.0).a;
    let luma_sw = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(-inv.x,  inv.y), 0.0).a;
    let luma_se = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( inv.x,  inv.y), 0.0).a;

    let luma_ns = luma_n + luma_s;
    let luma_we = luma_w + luma_e;
    let luma_nwnw = luma_nw + luma_sw;
    let luma_nene = luma_ne + luma_se;
    let luma_nwne = luma_nw + luma_ne;
    let luma_swse = luma_sw + luma_se;

    let edge_h = abs(-2.0 * luma_w + luma_nwnw)
               + abs(-2.0 * luma_m + luma_ns) * 2.0
               + abs(-2.0 * luma_e + luma_nene);
    let edge_v = abs(-2.0 * luma_n + luma_nwne)
               + abs(-2.0 * luma_m + luma_we) * 2.0
               + abs(-2.0 * luma_s + luma_swse);
    let is_horizontal = edge_h >= edge_v;

    let luma1 = select(luma_w, luma_n, is_horizontal);
    let luma2 = select(luma_e, luma_s, is_horizontal);
    let grad1 = luma1 - luma_m;
    let grad2 = luma2 - luma_m;
    let is_1_steepest = abs(grad1) >= abs(grad2);
    let grad_scaled = 0.25 * max(abs(grad1), abs(grad2));

    var step_len = select(inv.x, inv.y, is_horizontal);
    var luma_local_avg = 0.0;
    if (is_1_steepest) {
        step_len = -step_len;
        luma_local_avg = 0.5 * (luma1 + luma_m);
    } else {
        luma_local_avg = 0.5 * (luma2 + luma_m);
    }

    var cur_uv = uv;
    if (is_horizontal) {
        cur_uv.y += step_len * 0.5;
    } else {
        cur_uv.x += step_len * 0.5;
    }

    let offset = select(vec2<f32>(0.0, inv.y), vec2<f32>(inv.x, 0.0), is_horizontal);
    var uv1 = cur_uv - offset;
    var uv2 = cur_uv + offset;

    var luma_end1 = textureSampleLevel(hdr_tex, lin_samp, uv1, 0.0).a - luma_local_avg;
    var luma_end2 = textureSampleLevel(hdr_tex, lin_samp, uv2, 0.0).a - luma_local_avg;
    var reached1 = abs(luma_end1) >= grad_scaled;
    var reached2 = abs(luma_end2) >= grad_scaled;
    var reached_both = reached1 && reached2;

    if (!reached1) { uv1 -= offset; }
    if (!reached2) { uv2 += offset; }

    if (!reached_both) {
        let q = array<f32, 8>(1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0);
        for (var i = 0; i < 8; i++) {
            if (!reached1) {
                luma_end1 = textureSampleLevel(hdr_tex, lin_samp, uv1, 0.0).a - luma_local_avg;
            }
            if (!reached2) {
                luma_end2 = textureSampleLevel(hdr_tex, lin_samp, uv2, 0.0).a - luma_local_avg;
            }
            reached1 = abs(luma_end1) >= grad_scaled;
            reached2 = abs(luma_end2) >= grad_scaled;
            reached_both = reached1 && reached2;
            if (!reached1) { uv1 -= offset * q[i]; }
            if (!reached2) { uv2 += offset * q[i]; }
            if (reached_both) { break; }
        }
    }

    let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, is_horizontal);
    let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, is_horizontal);
    let is_dir1 = dist1 < dist2;
    let dist_final = min(dist1, dist2);
    let edge_thick = max(dist1 + dist2, 0.0001);
    let pixel_offset = -dist_final / edge_thick + 0.5;

    let is_luma_m_smaller = luma_m < luma_local_avg;
    let end_luma = select(luma_end2, luma_end1, is_dir1);
    let correct_var = (end_luma < 0.0) != is_luma_m_smaller;
    let edge_offset = select(0.0, pixel_offset, correct_var);

    // Gentle sub-pixel AA preserves crisp texture/grain detail
    let luma_avg_all = (1.0 / 12.0) * (2.0 * (luma_ns + luma_we) + luma_nwnw + luma_nene);
    let sub_off1 = clamp(abs(luma_avg_all - luma_m) / luma_range, 0.0, 1.0);
    let sub_off2 = (-2.0 * sub_off1 + 3.0) * sub_off1 * sub_off1;
    let sub_off_final = sub_off2 * sub_off2 * 0.78;

    let final_off = max(edge_offset, sub_off_final);
    var final_uv = uv;
    if (is_horizontal) {
        final_uv.y += final_off * step_len;
    } else {
        final_uv.x += final_off * step_len;
    }

    var aa_srgb = textureSampleLevel(hdr_tex, lin_samp, final_uv, 0.0).rgb;
    // Fast 5-tap FidelityFX CAS-inspired sharpening when upscaling from render_scale < 1.0
    if (post.texel.z > 0.01) {
        let cn = textureSampleLevel(hdr_tex, lin_samp, final_uv + vec2<f32>( 0.0, -inv.y), 0.0).rgb;
        let cs = textureSampleLevel(hdr_tex, lin_samp, final_uv + vec2<f32>( 0.0,  inv.y), 0.0).rgb;
        let cw = textureSampleLevel(hdr_tex, lin_samp, final_uv + vec2<f32>(-inv.x,  0.0), 0.0).rgb;
        let ce = textureSampleLevel(hdr_tex, lin_samp, final_uv + vec2<f32>( inv.x,  0.0), 0.0).rgb;
        let mn = min(aa_srgb, min(min(cn, cs), min(cw, ce)));
        let mx = max(aa_srgb, max(max(cn, cs), max(cw, ce)));
        let amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3<f32>(0.001)), vec3<f32>(0.0), vec3<f32>(1.0));
        let wt = sqrt(amp) * (-0.18 * post.texel.z);
        aa_srgb = clamp((aa_srgb + (cn + cs + cw + ce) * wt) / (1.0 + 4.0 * wt), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let lin = srgb_to_linear(aa_srgb + dither);
    return vec4<f32>(lin, 1.0);
}
