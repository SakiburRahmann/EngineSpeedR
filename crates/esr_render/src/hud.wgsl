@group(0) @binding(0) var hud_atlas: texture_2d<f32>;
@group(0) @binding(1) var hud_sampler: sampler;

struct HudVert {
    @location(0) pos: vec2<f32>,   // NDC [-1..1]
    @location(1) uv: vec2<f32>,    // atlas UV (solid white block for rects)
    @location(2) color: vec4<f32>, // linear-ish RGBA color
};

struct HudOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_hud(in: HudVert) -> HudOut {
    var out: HudOut;
    out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_hud(in: HudOut) -> @location(0) vec4<f32> {
    let cov = textureSample(hud_atlas, hud_sampler, in.uv).r;
    if (cov < 0.01) {
        discard;
    }
    return vec4<f32>(in.color.rgb, in.color.a * cov);
}
