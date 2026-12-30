/// CPU texture preprocessing (downscale + mipmap chain generation) and GPU upload
/// designed for tight 512 MB iGPU VRAM budgets.
#[derive(Clone, Debug)]
pub struct RawTextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub is_srgb: bool,
    pub is_normal: bool,
}

impl RawTextureData {
    pub fn solid(r: u8, g: u8, b: u8, a: u8, is_srgb: bool, is_normal: bool) -> Self {
        Self {
            width: 1,
            height: 1,
            rgba: vec![r, g, b, a],
            is_srgb,
            is_normal,
        }
    }
}

pub struct MipLevel {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

fn srgb_byte_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_byte(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Recommended max glTF texture dimension to stay safely inside VRAM budget.
pub fn recommended_max_tex_dim(device_type: wgpu::DeviceType) -> u32 {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => 2048,
        _ => 1024,
    }
}

/// Clamp oversized textures with fast bilinear/area downscaling so iGPUs never OOM.
pub fn downscale_if_needed(src: &RawTextureData, max_dim: u32) -> RawTextureData {
    let max_d = max_dim.max(1);
    if src.width <= max_d && src.height <= max_d {
        return src.clone();
    }
    let scale = (max_d as f32) / (src.width.max(src.height) as f32);
    let nw = ((src.width as f32) * scale).round().max(1.0) as u32;
    let nh = ((src.height as f32) * scale).round().max(1.0) as u32;
    let mut out = vec![0u8; (nw * nh * 4) as usize];

    for y in 0..nh {
        let sy0 = ((y as u64) * (src.height as u64) / (nh as u64)) as u32;
        let sy1 = ((((y + 1) as u64) * (src.height as u64)).div_ceil(nh as u64) as u32)
            .max(sy0 + 1)
            .min(src.height);
        for x in 0..nw {
            let sx0 = ((x as u64) * (src.width as u64) / (nw as u64)) as u32;
            let sx1 = ((((x + 1) as u64) * (src.width as u64)).div_ceil(nw as u64) as u32)
                .max(sx0 + 1)
                .min(src.width);
            let mut acc = [0.0f32; 4];
            let mut cnt = 0.0f32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let i = ((sy * src.width + sx) * 4) as usize;
                    if src.is_srgb {
                        acc[0] += srgb_byte_to_linear(src.rgba[i]);
                        acc[1] += srgb_byte_to_linear(src.rgba[i + 1]);
                        acc[2] += srgb_byte_to_linear(src.rgba[i + 2]);
                    } else if src.is_normal {
                        acc[0] += (src.rgba[i] as f32 / 255.0) * 2.0 - 1.0;
                        acc[1] += (src.rgba[i + 1] as f32 / 255.0) * 2.0 - 1.0;
                        acc[2] += (src.rgba[i + 2] as f32 / 255.0) * 2.0 - 1.0;
                    } else {
                        acc[0] += src.rgba[i] as f32 / 255.0;
                        acc[1] += src.rgba[i + 1] as f32 / 255.0;
                        acc[2] += src.rgba[i + 2] as f32 / 255.0;
                    }
                    acc[3] += src.rgba[i + 3] as f32 / 255.0;
                    cnt += 1.0;
                }
            }
            let oi = ((y * nw + x) * 4) as usize;
            let inv = 1.0 / cnt.max(1.0);
            if src.is_srgb {
                out[oi] = linear_to_srgb_byte(acc[0] * inv);
                out[oi + 1] = linear_to_srgb_byte(acc[1] * inv);
                out[oi + 2] = linear_to_srgb_byte(acc[2] * inv);
            } else if src.is_normal {
                let n = glam::Vec3::new(acc[0], acc[1], acc[2]).normalize_or(glam::Vec3::Z);
                out[oi] = ((n.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[oi + 1] = ((n.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[oi + 2] = ((n.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                out[oi] = (acc[0] * inv * 255.0).round().clamp(0.0, 255.0) as u8;
                out[oi + 1] = (acc[1] * inv * 255.0).round().clamp(0.0, 255.0) as u8;
                out[oi + 2] = (acc[2] * inv * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            out[oi + 3] = (acc[3] * inv * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    RawTextureData {
        width: nw,
        height: nh,
        rgba: out,
        is_srgb: src.is_srgb,
        is_normal: src.is_normal,
    }
}

/// Generate a complete mipmap chain (linear-light correct for sRGB, renormalized for normals).
pub fn build_mipmap_chain(src: &RawTextureData, max_dim: u32) -> (Vec<MipLevel>, usize) {
    let base = downscale_if_needed(src, max_dim);
    let mut total_bytes = base.rgba.len();
    let mut levels = vec![MipLevel {
        width: base.width,
        height: base.height,
        rgba: base.rgba,
    }];
    while levels.last().is_some_and(|l| l.width > 1 || l.height > 1) {
        let prev = levels.last().unwrap();
        let nw = (prev.width / 2).max(1);
        let nh = (prev.height / 2).max(1);
        let mut rgba = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            let y0 = (y * 2).min(prev.height - 1);
            let y1 = (y0 + 1).min(prev.height - 1);
            for x in 0..nw {
                let x0 = (x * 2).min(prev.width - 1);
                let x1 = (x0 + 1).min(prev.width - 1);
                let coords = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
                let mut acc = [0.0f32; 4];
                for &(cx, cy) in &coords {
                    let i = ((cy * prev.width + cx) * 4) as usize;
                    if src.is_srgb {
                        acc[0] += srgb_byte_to_linear(prev.rgba[i]);
                        acc[1] += srgb_byte_to_linear(prev.rgba[i + 1]);
                        acc[2] += srgb_byte_to_linear(prev.rgba[i + 2]);
                    } else if src.is_normal {
                        acc[0] += (prev.rgba[i] as f32 / 255.0) * 2.0 - 1.0;
                        acc[1] += (prev.rgba[i + 1] as f32 / 255.0) * 2.0 - 1.0;
                        acc[2] += (prev.rgba[i + 2] as f32 / 255.0) * 2.0 - 1.0;
                    } else {
                        acc[0] += prev.rgba[i] as f32 / 255.0;
                        acc[1] += prev.rgba[i + 1] as f32 / 255.0;
                        acc[2] += prev.rgba[i + 2] as f32 / 255.0;
                    }
                    acc[3] += prev.rgba[i + 3] as f32 / 255.0;
                }
                let oi = ((y * nw + x) * 4) as usize;
                if src.is_srgb {
                    rgba[oi] = linear_to_srgb_byte(acc[0] * 0.25);
                    rgba[oi + 1] = linear_to_srgb_byte(acc[1] * 0.25);
                    rgba[oi + 2] = linear_to_srgb_byte(acc[2] * 0.25);
                } else if src.is_normal {
                    let n = glam::Vec3::new(acc[0], acc[1], acc[2]).normalize_or(glam::Vec3::Z);
                    rgba[oi] = ((n.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[oi + 1] = ((n.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[oi + 2] = ((n.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                } else {
                    rgba[oi] = (acc[0] * 0.25 * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[oi + 1] = (acc[1] * 0.25 * 255.0).round().clamp(0.0, 255.0) as u8;
                    rgba[oi + 2] = (acc[2] * 0.25 * 255.0).round().clamp(0.0, 255.0) as u8;
                }
                rgba[oi + 3] = (acc[3] * 0.25 * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        total_bytes += rgba.len();
        levels.push(MipLevel { width: nw, height: nh, rgba });
    }
    (levels, total_bytes)
}

pub fn upload_mipmapped_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    src: &RawTextureData,
    max_dim: u32,
) -> (wgpu::Texture, wgpu::TextureView, usize) {
    let (levels, bytes) = build_mipmap_chain(src, max_dim);
    let format = if src.is_srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: levels[0].width,
            height: levels[0].height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (mip_idx, lvl) in levels.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip_idx as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &lvl.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(lvl.width * 4),
                rows_per_image: Some(lvl.height),
            },
            wgpu::Extent3d {
                width: lvl.width,
                height: lvl.height,
                depth_or_array_layers: 1,
            },
        );
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mipmap_chain_downscales_and_renormalizes_normals() {
        let mut rgba = Vec::with_capacity(64 * 64 * 4);
        for _ in 0..(64 * 64) {
            rgba.extend_from_slice(&[200, 128, 220, 255]);
        }
        let src = RawTextureData {
            width: 64,
            height: 64,
            rgba,
            is_srgb: false,
            is_normal: true,
        };
        let (levels, bytes) = build_mipmap_chain(&src, 32);
        assert_eq!(levels[0].width, 32);
        assert_eq!(levels.last().unwrap().width, 1);
        assert_eq!(levels.len(), 6); // 32, 16, 8, 4, 2, 1
        assert!(bytes > 32 * 32 * 4);
        // Bottom mip normal should stay unit length in [0,1] encoded space
        let p = &levels.last().unwrap().rgba;
        let nx = p[0] as f32 / 255.0 * 2.0 - 1.0;
        let ny = p[1] as f32 / 255.0 * 2.0 - 1.0;
        let nz = p[2] as f32 / 255.0 * 2.0 - 1.0;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((len - 1.0).abs() < 0.05);
    }
}
