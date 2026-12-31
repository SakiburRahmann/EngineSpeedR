struct PostUniform {
    params: vec4<f32>,     // x = exposure, y = bloom_strength, z = bloom_threshold, w = blur_horiz
    texel: vec4<f32>,      // x = inv_w, y = inv_h, z = cas_strength, w = ao_enabled
    vol_color: vec4<f32>,  // xyz = linear sun color, w = volumetric god-ray composite strength
};

@group(0) @binding(0) var<uniform> post: PostUniform;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var ao_tex: texture_2d<f32>;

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

fn karis_weight(c: vec3<f32>) -> f32 {
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + l);
}

@fragment
fn fs_bright(in: FsOut) -> @location(0) vec4<f32> {
    let inv = post.texel.xy;
    let c0 = textureSample(hdr_tex, lin_samp, in.uv).rgb;
    let c1 = textureSample(hdr_tex, lin_samp, in.uv + vec2<f32>(-inv.x, -inv.y)).rgb;
    let c2 = textureSample(hdr_tex, lin_samp, in.uv + vec2<f32>( inv.x, -inv.y)).rgb;
    let c3 = textureSample(hdr_tex, lin_samp, in.uv + vec2<f32>(-inv.x,  inv.y)).rgb;
    let c4 = textureSample(hdr_tex, lin_samp, in.uv + vec2<f32>( inv.x,  inv.y)).rgb;
    let w0 = karis_weight(c0) * 0.4;
    let w1 = karis_weight(c1) * 0.15;
    let w2 = karis_weight(c2) * 0.15;
    let w3 = karis_weight(c3) * 0.15;
    let w4 = karis_weight(c4) * 0.15;
    let col = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4) / max(w0 + w1 + w2 + w3 + w4, 0.0001);

    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let th = post.params.z * 0.88;
    let knee = max(th * 0.55, 0.001);
    var soft = luma - th + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee);
    let contrib = max(soft, luma - th) / max(luma, 0.0001);
    let out_col = clamp(col * contrib, vec3<f32>(0.0), vec3<f32>(6.0));
    return vec4<f32>(out_col, 1.0);
}

// Wide dual-radius 9-tap separable Gaussian blur: creamy cinema halation around windows & skylights!
@fragment
fn fs_blur(in: FsOut) -> @location(0) vec4<f32> {
    let dir = select(vec2<f32>(0.0, post.texel.y), vec2<f32>(post.texel.x, 0.0), post.params.w > 0.5);
    var sum = textureSample(hdr_tex, lin_samp, in.uv).rgb * 0.16;
    sum += (textureSample(hdr_tex, lin_samp, in.uv + dir * 1.42).rgb
          + textureSample(hdr_tex, lin_samp, in.uv - dir * 1.42).rgb) * 0.19;
    sum += (textureSample(hdr_tex, lin_samp, in.uv + dir * 3.30).rgb
          + textureSample(hdr_tex, lin_samp, in.uv - dir * 3.30).rgb) * 0.13;
    sum += (textureSample(hdr_tex, lin_samp, in.uv + dir * 5.65).rgb
          + textureSample(hdr_tex, lin_samp, in.uv - dir * 5.65).rgb) * 0.07;
    sum += (textureSample(hdr_tex, lin_samp, in.uv + dir * 8.40).rgb
          + textureSample(hdr_tex, lin_samp, in.uv - dir * 8.40).rgb) * 0.03;
    return vec4<f32>(sum, 1.0);
}

fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
         - 40.14 * x4 * x
         + 31.96 * x4
         - 6.868 * x2 * x
         + 0.4298 * x2
         + 0.1191 * x
         - 0.00232;
}

// Cinematic AgX Punchy look: richer daylight-vs-shadow dynamic range without crushing interiors
fn agx_tonemap(color_in: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772,  0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>( 1.19687900512017,  -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417,   -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;

    var c = max(color_in, vec3<f32>(0.0));
    c = agx_mat * c;
    c = clamp(log2(max(c, vec3<f32>(1e-6))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    c = (c - min_ev) / (max_ev - min_ev);
    c = max(agx_default_contrast_approx(c), vec3<f32>(0.0));

    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let agx_luma = dot(c, lw);
    c = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.07));
    c = mix(vec3<f32>(agx_luma), c, 1.10);

    c = agx_mat_inv * c;
    c = pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    return c;
}

fn warm_vol_tint() -> vec3<f32> {
    let warm_gold = vec3<f32>(1.0, 0.84, 0.58) * max(max(post.vol_color.x, post.vol_color.y), post.vol_color.z);
    return mix(post.vol_color.xyz, warm_gold, 0.28);
}

// Jiménez et al. (2016) colored multi-bounce GTAO approximation (~4 ALU ops, zero textures).
// Keeps recessed corners on painted/wood/tile surfaces warmly saturated instead of turning muddy gray!
fn gtao_multibounce(ao_in: f32, hdr_col: vec3<f32>) -> vec3<f32> {
    let ao = clamp(ao_in, 0.0, 1.0);
    let lum = max(dot(hdr_col, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let alb = clamp(hdr_col / (lum + 0.18), vec3<f32>(0.04), vec3<f32>(0.92));
    let a = 2.0404 * alb - 0.3324;
    let b = -4.7951 * alb + 0.6417;
    let c = 2.7552 * alb + 0.6903;
    let mb = max(vec3<f32>(ao), ((ao * a + b) * ao + c) * ao);
    return clamp(mb, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn combine_and_tonemap(uv: vec2<f32>) -> vec3<f32> {
    var hdr = textureSample(hdr_tex, lin_samp, uv).rgb;
    if (post.texel.w > 0.5) {
        let ao_sample = textureSampleLevel(ao_tex, lin_samp, uv, 0.0);
        let ao_val = ao_sample.r;
        let contact_val = ao_sample.g;
        let vol_shaft = ao_sample.a;
        let lum = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
        let protect = smoothstep(0.55, 2.2, lum) * 0.90;
        let ao_mb = gtao_multibounce(ao_val, hdr);
        let ao_mult = mix(vec3<f32>(1.0), ao_mb, 1.0 - protect);
        let cs_mult = mix(1.0, contact_val, 0.52);
        hdr = hdr * (ao_mult * cs_mult);
        if (post.vol_color.w > 0.001) {
            hdr += warm_vol_tint() * (vol_shaft * post.vol_color.w);
        }
    }
    let bloom = textureSample(bloom_tex, lin_samp, uv).rgb;
    var col = hdr + bloom * (post.params.y * 0.42);
    let p = uv * 2.0 - 1.0;
    let vig = 1.0 - dot(p, p) * 0.060;
    col = col * clamp(vig, 0.82, 1.0);
    return agx_tonemap(col * post.params.x * 1.12);
}

fn hdr_luma(c: vec3<f32>) -> f32 {
    let l = max(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    return l / (1.0 + l);
}

@fragment
fn fs_composite_aa(in: FsOut) -> @location(0) vec4<f32> {
    let inv = post.texel.xy;
    let uv = in.uv;
    let exp_s = post.params.x * 1.12;
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    var c_hdr = textureSampleLevel(hdr_tex, lin_samp, uv, 0.0).rgb;
    let n_hdr = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( 0.0, -inv.y), 0.0).rgb;
    let s_hdr = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( 0.0,  inv.y), 0.0).rgb;
    let w_hdr = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(-inv.x,  0.0), 0.0).rgb;
    let e_hdr = textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( inv.x,  0.0), 0.0).rgb;

    let lm = hdr_luma(c_hdr);
    let ln = hdr_luma(n_hdr);
    let ls = hdr_luma(s_hdr);
    let lww = hdr_luma(w_hdr);
    let le = hdr_luma(e_hdr);
    let lmax = max(lm, max(max(ln, ls), max(lww, le)));
    let lmin = min(lm, min(min(ln, ls), min(lww, le)));
    let contrast = lmax - lmin;
    if (contrast > max(0.020, lmax * 0.075)) {
        let lnw = hdr_luma(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(-inv.x, -inv.y), 0.0).rgb);
        let lne = hdr_luma(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( inv.x, -inv.y), 0.0).rgb);
        let lsw = hdr_luma(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(-inv.x,  inv.y), 0.0).rgb);
        let lse = hdr_luma(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( inv.x,  inv.y), 0.0).rgb);
        let edge_h = abs(-2.0 * lww + lnw + lsw) + abs(-2.0 * lm + ln + ls) * 2.0 + abs(-2.0 * le + lne + lse);
        let edge_v = abs(-2.0 * ln + lnw + lne) + abs(-2.0 * lm + lww + le) * 2.0 + abs(-2.0 * ls + lsw + lse);
        let is_horiz = edge_h >= edge_v;

        let l1 = select(lww, ln, is_horiz);
        let l2 = select(le, ls, is_horiz);
        let g1 = abs(l1 - lm);
        let g2 = abs(l2 - lm);
        let step_dir = select(select(1.0, -1.0, g1 >= g2), select(1.0, -1.0, g1 >= g2), is_horiz);
        let perp = select(vec2<f32>(inv.x, 0.0), vec2<f32>(0.0, inv.y), is_horiz) * step_dir;
        let tang = select(vec2<f32>(0.0, inv.y), vec2<f32>(inv.x, 0.0), is_horiz);

        let avg_l = (2.0 * (ln + ls + lww + le) + (lnw + lne + lsw + lse)) * (1.0 / 12.0);
        let sub = clamp(abs(avg_l - lm) / max(contrast, 1e-4), 0.0, 1.0);
        let sub_s = (-2.0 * sub + 3.0) * sub * sub;
        let aa_off = max(sub_s * sub_s * 0.65, 0.35);
        let aa1 = textureSampleLevel(hdr_tex, lin_samp, uv + perp * aa_off, 0.0).rgb;
        let t1 = textureSampleLevel(hdr_tex, lin_samp, uv + perp * 0.5 + tang * 1.25, 0.0).rgb;
        let t2 = textureSampleLevel(hdr_tex, lin_samp, uv + perp * 0.5 - tang * 1.25, 0.0).rgb;
        c_hdr = mix(c_hdr, aa1 * 0.55 + (t1 + t2) * 0.225, clamp(contrast * 2.4, 0.25, 0.85));
    } else if (post.texel.z > 0.01 && contrast > 0.004) {
        let avg = (n_hdr + s_hdr + w_hdr + e_hdr) * 0.25;
        let detail = c_hdr - avg;
        let mx = max(max(c_hdr, avg), vec3<f32>(0.02));
        c_hdr = max(c_hdr + detail * (0.18 * post.texel.z) * clamp(1.0 / (1.0 + mx), vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.0));
    }

    if (post.texel.w > 0.5) {
        let ao_sample = textureSampleLevel(ao_tex, lin_samp, uv, 0.0);
        let ao_val = ao_sample.r;
        let contact_val = ao_sample.g;
        let vol_shaft = ao_sample.a;
        let lum = dot(c_hdr, lw);
        let protect = smoothstep(0.55, 2.2, lum) * 0.88;
        let ao_mb = gtao_multibounce(ao_val, c_hdr);
        let ao_mult = mix(vec3<f32>(1.0), ao_mb, 1.0 - protect);
        let cs_mult = mix(1.0, contact_val, 0.52);
        c_hdr = c_hdr * (ao_mult * cs_mult);
        if (post.vol_color.w > 0.001) {
            c_hdr += warm_vol_tint() * (vol_shaft * post.vol_color.w);
        }
    }
    let bloom = textureSampleLevel(bloom_tex, lin_samp, uv, 0.0).rgb;
    var col = c_hdr + bloom * (post.params.y * 0.42);
    let p = uv * 2.0 - 1.0;
    let vig = 1.0 - dot(p, p) * 0.060;
    col = col * clamp(vig, 0.82, 1.0);
    let mapped = agx_tonemap(col * exp_s);
    // Dither in sRGB space BEFORE encoding back to linear (prevents shadow sand amplification!)
    let dither = (dither_hash(in.clip_pos.xy) - 0.5) * (0.75 / 255.0);
    let srgb_out = clamp(linear_to_srgb(mapped) + dither, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb_to_linear(srgb_out), 1.0);
}

fn fast_luma_map(c: vec3<f32>, exposure: f32) -> vec3<f32> {
    let x = max(c * exposure, vec3<f32>(0.0));
    return linear_to_srgb(x / (x + vec3<f32>(1.0)));
}

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    let mapped = combine_and_tonemap(in.uv);
    var srgb = linear_to_srgb(mapped);
    if (post.texel.z > 0.01) {
        let inv = post.texel.xy;
        let uv = in.uv;
        let exposure = post.params.x * 1.12;
        let c0 = fast_luma_map(textureSampleLevel(hdr_tex, lin_samp, uv, 0.0).rgb, exposure);
        let n = fast_luma_map(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(0.0, -inv.y), 0.0).rgb, exposure);
        let s = fast_luma_map(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(0.0,  inv.y), 0.0).rgb, exposure);
        let w = fast_luma_map(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>(-inv.x, 0.0), 0.0).rgb, exposure);
        let e = fast_luma_map(textureSampleLevel(hdr_tex, lin_samp, uv + vec2<f32>( inv.x, 0.0), 0.0).rgb, exposure);
        let detail = c0 - (n + s + w + e) * 0.25;
        let amp = clamp(1.0 - length(detail) * 2.0, 0.0, 1.0);
        srgb = clamp(srgb + detail * (0.36 * post.texel.z * amp), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let dither = (dither_hash(in.clip_pos.xy) - 0.5) * (0.75 / 255.0);
    let srgb_out = clamp(srgb + dither, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb_to_linear(srgb_out), 1.0);
}

@fragment
fn fs_tonemap_luma(in: FsOut) -> @location(0) vec4<f32> {
    let mapped = combine_and_tonemap(in.uv);
    let srgb = linear_to_srgb(mapped);
    let luma = dot(srgb, vec3<f32>(0.299, 0.587, 0.114));
    return vec4<f32>(srgb, luma);
}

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
