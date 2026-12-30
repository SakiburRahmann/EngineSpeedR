/// Adaptive Dynamic Resolution Scaling (DRS) controller.
/// Uses an EMA frame time with hysteresis and cooldown so internal render targets
/// never thrash every frame on integrated GPUs.
#[derive(Clone, Debug)]
pub struct DrsController {
    target_fps: f32,
    min_scale: f32,
    max_scale: f32,
    ema_ms: f32,
    cooldown: u32,
    current_scale: f32,
    enabled: bool,
}

impl DrsController {
    pub fn new(initial_scale: f32, target_fps: u32) -> Self {
        let clamped = initial_scale.clamp(0.5, 1.0);
        Self {
            target_fps: target_fps as f32,
            min_scale: 0.5,
            max_scale: 1.0,
            ema_ms: if target_fps > 0 { 1000.0 / target_fps as f32 } else { 16.67 },
            cooldown: 0,
            current_scale: clamped,
            enabled: target_fps > 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn target_fps(&self) -> u32 {
        self.target_fps as u32
    }

    pub fn current_scale(&self) -> f32 {
        self.current_scale
    }

    pub fn set_manual_scale(&mut self, scale: f32) -> f32 {
        self.enabled = false;
        self.current_scale = snap_scale(scale.clamp(self.min_scale, self.max_scale));
        self.cooldown = 0;
        self.current_scale
    }

    pub fn toggle_enabled(&mut self, default_target_fps: u32) -> bool {
        if self.enabled {
            self.enabled = false;
        } else {
            self.target_fps = default_target_fps.max(30) as f32;
            self.ema_ms = 1000.0 / self.target_fps;
            self.cooldown = 10;
            self.enabled = true;
        }
        self.enabled
    }

    /// Feed the latest frame duration in milliseconds.
    /// Returns `Some(new_scale)` when the renderer should resize internal targets.
    pub fn update(&mut self, frame_ms: f32) -> Option<f32> {
        if !self.enabled || self.target_fps <= 0.0 || !frame_ms.is_finite() || frame_ms <= 0.0 {
            return None;
        }
        let sample = frame_ms.clamp(0.5, 250.0);
        self.ema_ms = self.ema_ms * 0.85 + sample * 0.15;
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let budget_ms = 1000.0 / self.target_fps;
        let next = if self.ema_ms > budget_ms * 1.12 && self.current_scale > self.min_scale {
            // Drop faster if frame time is severely over budget
            let step = if self.ema_ms > budget_ms * 1.45 { 0.10 } else { 0.05 };
            snap_scale((self.current_scale - step).max(self.min_scale))
        } else if self.ema_ms < budget_ms * 0.78 && self.current_scale < self.max_scale {
            snap_scale((self.current_scale + 0.05).min(self.max_scale))
        } else {
            return None;
        };
        if (next - self.current_scale).abs() < 0.01 {
            return None;
        }
        self.current_scale = next;
        self.cooldown = 18;
        Some(next)
    }
}

fn snap_scale(s: f32) -> f32 {
    ((s * 20.0).round() / 20.0).clamp(0.5, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drs_scales_down_when_over_budget_and_respects_cooldown() {
        let mut drs = DrsController::new(1.0, 60);
        let mut first_drop = None;
        for _ in 0..30 {
            if let Some(s) = drs.update(28.0) {
                first_drop = Some(s);
                break;
            }
        }
        assert!(first_drop.is_some());
        assert!(first_drop.unwrap() < 1.0);
        // Immediately after resize, cooldown prevents thrashing
        assert_eq!(drs.update(28.0), None);
    }

    #[test]
    fn drs_scales_back_up_with_headroom_and_clamps() {
        let mut drs = DrsController::new(0.6, 60);
        for _ in 0..200 {
            drs.update(6.0);
        }
        assert_eq!(drs.current_scale(), 1.0);
        // Manual override disables DRS
        assert_eq!(drs.set_manual_scale(0.3), 0.5);
        assert!(!drs.is_enabled());
        assert_eq!(drs.update(40.0), None);
    }
}
