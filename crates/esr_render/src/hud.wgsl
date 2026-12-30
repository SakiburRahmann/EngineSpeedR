struct HudVert {
    @location(0) pos: vec2<f32>,   // NDC [-1..1]
    @location(1) color: vec4<f32>, // sRGB-ish linear alpha color
};

struct HudOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_hud(in: HudVert) -> HudOut {
    var out: HudOut;
    out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_hud(in: HudOut) -> @location(0) vec4<f32> {
    return in.color;
}
