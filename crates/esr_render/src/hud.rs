use bytemuck::{Pod, Zeroable};
use esr_core::HudState;

use crate::font::glyph_5x7;

pub const ATLAS_W: u32 = 128;
pub const ATLAS_H: u32 = 64;
const ATLAS_CELL: u32 = 8;
const ATLAS_COLS: u32 = ATLAS_W / ATLAS_CELL;
pub const SOLID_UV: [f32; 2] = [4.0 / ATLAS_W as f32, 60.0 / ATLAS_H as f32];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct HudVert {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

pub fn create_hud_font_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    let mut pixels = vec![0u8; (ATLAS_W * ATLAS_H) as usize];
    for code in 32u8..=95u8 {
        let idx = (code - 32) as u32;
        let col = idx % ATLAS_COLS;
        let row = idx / ATLAS_COLS;
        let ox = col * ATLAS_CELL;
        let oy = row * ATLAS_CELL;
        let glyph = glyph_5x7(code as char);
        for (ry, row_bits) in glyph.iter().enumerate() {
            for cx in 0..5u32 {
                if (row_bits >> (4 - cx)) & 1 == 1 {
                    let px = ox + cx;
                    let py = oy + ry as u32;
                    pixels[(py * ATLAS_W + px) as usize] = 255;
                }
            }
        }
    }
    // Solid white 8x8 block at cell (0, 7) for bars, backdrops, and crosshair with zero branching.
    for dy in 0..ATLAS_CELL {
        for dx in 0..ATLAS_CELL {
            let py = 7 * ATLAS_CELL + dy;
            pixels[(py * ATLAS_W + dx) as usize] = 255;
        }
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_hud_font_atlas"),
        size: wgpu::Extent3d {
            width: ATLAS_W,
            height: ATLAS_H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(ATLAS_W),
            rows_per_image: Some(ATLAS_H),
        },
        wgpu::Extent3d {
            width: ATLAS_W,
            height: ATLAS_H,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

pub fn glyph_uv_rect(ch: char) -> (f32, f32, f32, f32) {
    let up = ch.to_ascii_uppercase();
    let code = if (32..=95).contains(&(up as u32)) {
        up as u32
    } else {
        b' ' as u32
    };
    let idx = code - 32;
    let col = idx % ATLAS_COLS;
    let row = idx / ATLAS_COLS;
    let x0 = (col * ATLAS_CELL) as f32;
    let y0 = (row * ATLAS_CELL) as f32;
    (
        x0 / ATLAS_W as f32,
        y0 / ATLAS_H as f32,
        (x0 + 5.0) / ATLAS_W as f32,
        (y0 + 7.0) / ATLAS_H as f32,
    )
}

/// Fill `verts` in place so rendering reuses one scratch buffer with zero per-frame allocations.
pub fn build_hud_vertices_into(hud: &HudState, width: f32, height: f32, verts: &mut Vec<HudVert>) {
    verts.clear();
    let push_quad = |verts: &mut Vec<HudVert>,
                     x_px: f32,
                     y_px: f32,
                     w_px: f32,
                     h_px: f32,
                     u0: f32,
                     v0: f32,
                     u1: f32,
                     v1: f32,
                     color: [f32; 4]| {
        let x0 = (x_px / width) * 2.0 - 1.0;
        let x1 = ((x_px + w_px) / width) * 2.0 - 1.0;
        let y0 = 1.0 - (y_px / height) * 2.0;
        let y1 = 1.0 - ((y_px + h_px) / height) * 2.0;
        verts.push(HudVert { pos: [x0, y0], uv: [u0, v0], color });
        verts.push(HudVert { pos: [x1, y0], uv: [u1, v0], color });
        verts.push(HudVert { pos: [x1, y1], uv: [u1, v1], color });
        verts.push(HudVert { pos: [x0, y0], uv: [u0, v0], color });
        verts.push(HudVert { pos: [x1, y1], uv: [u1, v1], color });
        verts.push(HudVert { pos: [x0, y1], uv: [u0, v1], color });
    };
    let push_rect = |verts: &mut Vec<HudVert>,
                     x_px: f32,
                     y_px: f32,
                     w_px: f32,
                     h_px: f32,
                     color: [f32; 4]| {
        push_quad(
            verts,
            x_px,
            y_px,
            w_px,
            h_px,
            SOLID_UV[0],
            SOLID_UV[1],
            SOLID_UV[0],
            SOLID_UV[1],
            color,
        );
    };

    for bar in &hud.bars {
        let bx = bar.x * width;
        let by = bar.y * height;
        let bw = bar.width * width;
        let bh = bar.height * height;
        push_rect(verts, bx - 2.0, by - 2.0, bw + 4.0, bh + 4.0, [0.02, 0.04, 0.08, 0.85]);
        push_rect(verts, bx, by, bw, bh, bar.bg_color);
        push_rect(verts, bx, by, bw * bar.value.clamp(0.0, 1.0), bh, bar.fill_color);
    }

    for item in &hud.texts {
        let px_size = (item.scale * 3.0).max(2.0);
        let char_w = 6.0 * px_size;
        let glyph_w = 5.0 * px_size;
        let text_h = 7.0 * px_size;
        let text_w = (item.text.chars().count() as f32) * char_w;
        let ox = item.x * width;
        let oy = item.y * height;
        push_rect(verts, ox - 8.0, oy - 6.0, text_w + 14.0, text_h + 12.0, [0.02, 0.04, 0.09, 0.62]);
        for (ci, ch) in item.text.chars().enumerate() {
            if ch == ' ' {
                continue;
            }
            let (u0, v0, u1, v1) = glyph_uv_rect(ch);
            let gx = ox + (ci as f32) * char_w;
            push_quad(verts, gx, oy, glyph_w, text_h, u0, v0, u1, v1, item.color);
        }
    }

    if hud.crosshair {
        let cx = width * 0.5;
        let cy = height * 0.5;
        let c = [0.95, 0.98, 1.0, 0.85];
        push_rect(verts, cx - 10.0, cy - 1.0, 7.0, 2.0, c);
        push_rect(verts, cx + 3.0, cy - 1.0, 7.0, 2.0, c);
        push_rect(verts, cx - 1.0, cy - 10.0, 2.0, 7.0, c);
        push_rect(verts, cx - 1.0, cy + 3.0, 2.0, 7.0, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_atlas_emits_one_quad_per_character_and_reuses_buffer() {
        let mut hud = HudState::default();
        hud.set_text("score", "ABCD".to_string(), 0.02, 0.02, 1.0, [1.0, 1.0, 1.0, 1.0]);
        let mut verts = Vec::new();
        build_hud_vertices_into(&hud, 1280.0, 720.0, &mut verts);
        assert_eq!(verts.len(), 30);
        // Second call clears and reuses capacity.
        let cap = verts.capacity();
        build_hud_vertices_into(&hud, 1280.0, 720.0, &mut verts);
        assert_eq!(verts.len(), 30);
        assert_eq!(verts.capacity(), cap);
    }
}
