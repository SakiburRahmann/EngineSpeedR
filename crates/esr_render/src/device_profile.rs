/// Dynamic, hardware-agnostic runtime device profiler & quality tuner.
/// Inspects actual GPU adapter capabilities (`wgpu::AdapterInfo`, `wgpu::Limits`)
/// and host CPU core count so the engine automatically adapts to any desktop,
/// laptop, integrated GPU, discrete GPU, mobile/WebGPU, or software device
/// without hardcoding any specific hardware model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceTier {
    /// Software rasterizer, virtual GPU, or very tight hardware limits.
    Minimal,
    /// Integrated / shared-memory GPU (laptop APUs, UHD/Iris, mobile-class).
    Integrated,
    /// Mid-range discrete GPU.
    Mainstream,
    /// High-end discrete GPU with ample memory and texture bandwidth.
    Enthusiast,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceProfile {
    pub tier: DeviceTier,
    /// Near CSM shadow map resolution (covers room / foreground around camera).
    pub csm_near_res: u32,
    /// Far CSM shadow map resolution (sized independently to save VRAM).
    pub csm_far_res: u32,
    /// Environment cubemap face resolution (power-of-two, GPU-rendered with Rg11b10Ufloat when available).
    pub env_cube_size: u32,
    /// Divisor for AO / contact buffers relative to internal resolution (1, 2, or 4).
    pub ao_divisor: u32,
    /// Divisor for Bloom buffers relative to internal resolution (2 or 4).
    pub bloom_divisor: u32,
    /// Shadow PCF filter mode: 0 = 4-tap bilinear, 1 = 8-tap rotated Vogel, 2 = Early-out PCSS 12-tap Vogel, 3 = Early-out PCSS 16-tap Vogel.
    pub shadow_filter_mode: u32,
    /// Volumetric sun-shaft raymarch step count (0 disables).
    pub vol_steps: u32,
    /// Initial render scale recommendation when DRS is enabled.
    pub recommended_scale: f32,
    /// Number of usable CPU worker threads detected.
    pub cpu_threads: usize,
}

impl DeviceProfile {
    pub fn tier_name(self) -> &'static str {
        match self.tier {
            DeviceTier::Minimal => "minimal",
            DeviceTier::Integrated => "integrated",
            DeviceTier::Mainstream => "mainstream",
            DeviceTier::Enthusiast => "enthusiast",
        }
    }

    pub fn env_mip_count(self) -> u32 {
        self.env_cube_size.max(1).ilog2() + 1
    }

    pub fn ao_size(self, rw: u32, rh: u32) -> (u32, u32) {
        let eff_div = if (rw > 1920 || rh > 1080) && matches!(self.tier, DeviceTier::Minimal | DeviceTier::Integrated) {
            self.ao_divisor.max(4)
        } else if rw > 1920 || rh > 1080 {
            self.ao_divisor.max(2)
        } else {
            self.ao_divisor.max(1)
        };
        ((rw / eff_div).max(1), (rh / eff_div).max(1))
    }

    /// Quarter-res volumetric buffer (half of AO size on Integrated/Mainstream) for silky-smooth, ultra-cheap 3D shafts.
    pub fn vol_size(self, rw: u32, rh: u32) -> (u32, u32) {
        let (aw, ah) = self.ao_size(rw, rh);
        let div = if aw > 640 || ah > 360 { 2 } else { 1 };
        ((aw / div).max(1), (ah / div).max(1))
    }

    pub fn bloom_size(self, rw: u32, rh: u32) -> (u32, u32) {
        let eff_div = if rw > 1920 || rh > 1080 {
            self.bloom_divisor.max(4)
        } else {
            self.bloom_divisor.max(2)
        };
        ((rw / eff_div).max(1), (rh / eff_div).max(1))
    }
}

/// Classify a GPU purely from portable `wgpu::AdapterInfo` and `wgpu::Limits`.
pub fn classify_device(adapter_info: &wgpu::AdapterInfo, max_tex_2d: u32, max_buf_bytes: u64) -> DeviceTier {
    if max_tex_2d < 4096 || max_buf_bytes < 128 * 1024 * 1024 {
        return DeviceTier::Minimal;
    }
    match adapter_info.device_type {
        wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu => DeviceTier::Minimal,
        wgpu::DeviceType::IntegratedGpu => DeviceTier::Integrated,
        wgpu::DeviceType::DiscreteGpu => {
            if max_tex_2d >= 16384 && max_buf_bytes >= 1024 * 1024 * 1024 {
                DeviceTier::Enthusiast
            } else {
                DeviceTier::Mainstream
            }
        }
        wgpu::DeviceType::Other => {
            if max_tex_2d >= 8192 && max_buf_bytes >= 512 * 1024 * 1024 {
                DeviceTier::Mainstream
            } else {
                DeviceTier::Integrated
            }
        }
    }
}

/// Compute a balanced `DeviceProfile` for the active GPU, limits, host CPU count, and user quality level (`0=low, 1=med, 2=high`).
pub fn build_profile(
    adapter_info: &wgpu::AdapterInfo,
    limits: &wgpu::Limits,
    quality_level: u8,
) -> DeviceProfile {
    let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let tier = classify_device(adapter_info, limits.max_texture_dimension_2d, limits.max_buffer_size);
    let cap_tex = |want: u32| -> u32 {
        let clamped = want.min(limits.max_texture_dimension_2d.max(512));
        1u32 << clamped.ilog2()
    };

    let (c0_want, c1_want, env_want, ao_div, bloom_div, shadow_mode, vol_steps, rec_scale) =
        match (tier, quality_level) {
            // --- Minimal (software / virtual / very constrained limits) ---
            (DeviceTier::Minimal, 0) => (512, 512, 128, 4, 4, 0, 0, 0.75),
            (DeviceTier::Minimal, 1) => (1024, 512, 128, 4, 4, 1, 0, 0.85),
            (DeviceTier::Minimal, _) => (1024, 512, 256, 4, 4, 1, 8, 1.0),

            // --- Integrated (laptop APUs, UHD/Iris, mobile-class unified memory) ---
            // GPU-rendered 512x512 Rg11b10Ufloat cubemap is only 8 MB total (all 10 mips!) — 4x sharper reflections!
            (DeviceTier::Integrated, 0) => (1024, 512, 256, 4, 4, 0, 0, 1.0),
            (DeviceTier::Integrated, 1) => (2048, 1024, 256, 2, 2, 1, 10, 1.0),
            (DeviceTier::Integrated, _) => (4096, 1024, 512, 2, 2, 2, 12, 1.0),

            // --- Mainstream discrete GPU ---
            (DeviceTier::Mainstream, 0) => (2048, 1024, 256, 2, 2, 1, 0, 1.0),
            (DeviceTier::Mainstream, 1) => (2048, 1024, 512, 2, 2, 2, 12, 1.0),
            (DeviceTier::Mainstream, _) => (4096, 2048, 512, 2, 2, 3, 16, 1.0),

            // --- Enthusiast discrete GPU ---
            (DeviceTier::Enthusiast, 0) => (2048, 1024, 256, 2, 2, 1, 0, 1.0),
            (DeviceTier::Enthusiast, 1) => (4096, 2048, 512, 2, 2, 2, 14, 1.0),
            (DeviceTier::Enthusiast, _) => (4096, 4096, 512, 1, 2, 3, 18, 1.0),
        };

    DeviceProfile {
        tier,
        csm_near_res: cap_tex(c0_want),
        csm_far_res: cap_tex(c1_want),
        env_cube_size: cap_tex(env_want),
        ao_divisor: ao_div,
        bloom_divisor: bloom_div,
        shadow_filter_mode: shadow_mode,
        vol_steps,
        recommended_scale: rec_scale,
        cpu_threads,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_info(device_type: wgpu::DeviceType) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: "Test GPU".to_string(),
            vendor: 0,
            device: 0,
            device_type,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        }
    }

    #[test]
    fn integrated_gpu_splits_csm_resolutions_to_save_vram() {
        let mut limits = wgpu::Limits::default();
        limits.max_texture_dimension_2d = 16384;
        limits.max_buffer_size = 512 * 1024 * 1024;
        let p = build_profile(&fake_info(wgpu::DeviceType::IntegratedGpu), &limits, 2);
        assert_eq!(p.tier, DeviceTier::Integrated);
        assert_eq!(p.csm_near_res, 4096);
        assert!(p.csm_far_res <= 1024);
        assert!(p.csm_far_res < p.csm_near_res);
        assert_eq!(p.env_cube_size, 512);
    }

    #[test]
    fn minimal_or_tight_limits_never_exceed_device_caps() {
        let mut limits = wgpu::Limits::default();
        limits.max_texture_dimension_2d = 2048;
        limits.max_buffer_size = 64 * 1024 * 1024;
        let p = build_profile(&fake_info(wgpu::DeviceType::DiscreteGpu), &limits, 2);
        assert_eq!(p.tier, DeviceTier::Minimal);
        assert!(p.csm_near_res <= 2048);
        assert!(p.csm_far_res <= 2048);
        assert!(p.env_cube_size <= 2048);
    }

    #[test]
    fn enthusiast_discrete_gpu_gets_top_tier_filter_and_far_csm() {
        let mut limits = wgpu::Limits::default();
        limits.max_texture_dimension_2d = 16384;
        limits.max_buffer_size = 2 * 1024 * 1024 * 1024;
        let p = build_profile(&fake_info(wgpu::DeviceType::DiscreteGpu), &limits, 2);
        assert_eq!(p.tier, DeviceTier::Enthusiast);
        assert_eq!(p.csm_near_res, 4096);
        assert_eq!(p.csm_far_res, 4096);
        assert_eq!(p.shadow_filter_mode, 3);
    }
}
