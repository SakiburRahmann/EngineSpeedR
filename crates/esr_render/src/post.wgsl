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

@fragment
fn fs_bright(in: FsOut) -> @location(0) vec4<f32> {
    let col = textureSample(hdr_tex, lin_samp, in.uv).rgb;
    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let th = post.params.z;
    let contrib = max(luma - th, 0.0) / max(luma, 0.001);
    return vec4<f32>(col * contrib, 1.0);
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

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, lin_samp, in.uv).rgb;
    let bloom = textureSample(bloom_tex, lin_samp, in.uv).rgb;
    var col = hdr + bloom * post.params.y;
    // Very subtle cinematic vignette
    let p = in.uv * 2.0 - 1.0;
    let vig = 1.0 - dot(p, p) * 0.09;
    col = col * clamp(vig, 0.72, 1.0);
    let mapped = aces_tonemap(col * post.params.x);
    return vec4<f32>(mapped, 1.0);
}
