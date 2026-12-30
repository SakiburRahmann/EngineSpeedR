use anyhow::{Context, Result};
use esr_core::{EngineWorld, QualityPreset};
use std::path::Path;

use crate::{default_backends, RenderStats, Renderer};

pub struct HeadlessContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: Renderer,
    target_tex: wgpu::Texture,
    target_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

impl HeadlessContext {
    pub fn new(width: u32, height: u32, quality: QualityPreset) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: default_backends(),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .context("No compatible GPU adapter found")?;
        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("esr_headless_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))
        .context("Failed to create GPU device")?;

        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let renderer = Renderer::new(&device, &queue, &adapter_info, format, width, height, quality);
        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("esr_headless_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_readback"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            renderer,
            target_tex,
            target_view,
            readback_buf,
            padded_bytes_per_row,
        })
    }

    pub fn render_to_png(
        &mut self,
        world: &mut EngineWorld,
        output: impl AsRef<Path>,
    ) -> Result<RenderStats> {
        let stats = self
            .renderer
            .render_to_view(&self.device, &self.queue, &self.target_view, world);
        let w = self.renderer.width;
        let h = self.renderer.height;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("esr_copy_enc"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().context("GPU readback channel closed")??;

        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        let row_bytes = (w * 4) as usize;
        for row in 0..h as usize {
            let start = row * self.padded_bytes_per_row as usize;
            pixels.extend_from_slice(&data[start..start + row_bytes]);
        }
        drop(data);
        self.readback_buf.unmap();

        let out_path = output.as_ref();
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        image::save_buffer(out_path, &pixels, w, h, image::ColorType::Rgba8)
            .with_context(|| format!("Failed to save screenshot '{}'", out_path.display()))?;
        Ok(stats)
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BenchReport {
    pub gpu: String,
    pub backend: String,
    pub width: u32,
    pub height: u32,
    pub quality: String,
    pub render_scale: f32,
    pub warmup_frames: u32,
    pub frames: u32,
    pub avg_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub avg_fps: f64,
    pub p95_fps: f64,
    pub mtri_per_sec: f64,
    pub stats: RenderStats,
}

impl HeadlessContext {
    /// Measure real steady-state GPU frame time & FPS (warm pipelines, zero readback or PNG I/O).
    pub fn benchmark(
        &mut self,
        world: &mut EngineWorld,
        warmup_frames: u32,
        frames: u32,
    ) -> BenchReport {
        let frames = frames.max(1);
        for _ in 0..warmup_frames {
            self.renderer
                .render_to_view(&self.device, &self.queue, &self.target_view, world);
        }
        self.device.poll(wgpu::Maintain::Wait);

        let mut times_ms = Vec::with_capacity(frames as usize);
        let mut last_stats = RenderStats::default();
        for _ in 0..frames {
            let t0 = std::time::Instant::now();
            last_stats =
                self.renderer
                    .render_to_view(&self.device, &self.queue, &self.target_view, world);
            self.device.poll(wgpu::Maintain::Wait);
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let sum: f64 = times_ms.iter().sum();
        let avg_ms = sum / (times_ms.len() as f64);
        let pct = |p: f64| -> f64 {
            let idx = ((times_ms.len() as f64 - 1.0) * p).round().clamp(0.0, (times_ms.len() - 1) as f64) as usize;
            times_ms[idx]
        };
        let p50_ms = pct(0.50);
        let p95_ms = pct(0.95);
        let p99_ms = pct(0.99);
        let min_ms = *times_ms.first().unwrap_or(&avg_ms);
        let max_ms = *times_ms.last().unwrap_or(&avg_ms);
        let avg_fps = if avg_ms > 0.0001 { 1000.0 / avg_ms } else { 0.0 };
        let p95_fps = if p95_ms > 0.0001 { 1000.0 / p95_ms } else { 0.0 };
        let mtri_per_sec = (last_stats.triangles as f64) * avg_fps / 1_000_000.0;
        let round2 = |v: f64| (v * 100.0).round() / 100.0;

        BenchReport {
            gpu: self.renderer.adapter_name.clone(),
            backend: self.renderer.backend_name.clone(),
            width: self.renderer.width,
            height: self.renderer.height,
            quality: self.renderer.quality.label().to_string(),
            render_scale: self.renderer.render_scale,
            warmup_frames,
            frames,
            avg_ms: round2(avg_ms),
            p50_ms: round2(p50_ms),
            p95_ms: round2(p95_ms),
            p99_ms: round2(p99_ms),
            min_ms: round2(min_ms),
            max_ms: round2(max_ms),
            avg_fps: round2(avg_fps),
            p95_fps: round2(p95_fps),
            mtri_per_sec: round2(mtri_per_sec),
            stats: last_stats,
        }
    }
}
