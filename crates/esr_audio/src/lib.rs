use esr_core::AudioEvent;
use rodio::{OutputStream, OutputStreamHandle, Sink, Source};
use std::f32::consts::TAU;
use std::time::Duration;

/// Procedural audio source — zero external WAV files needed for crisp game SFX.
struct SynthSfx {
    sample_rate: u32,
    sample_idx: u64,
    total_samples: u64,
    f_start: f32,
    f_end: f32,
    volume: f32,
    noise_mix: f32,
    rng: u32,
}

impl SynthSfx {
    fn new(f_start: f32, f_end: f32, duration_sec: f32, volume: f32, noise_mix: f32) -> Self {
        let sample_rate = 44100;
        Self {
            sample_rate,
            sample_idx: 0,
            total_samples: (duration_sec * sample_rate as f32).max(64.0) as u64,
            f_start,
            f_end,
            volume: volume.clamp(0.0, 1.0),
            noise_mix: noise_mix.clamp(0.0, 1.0),
            rng: 0x1234_5678,
        }
    }
}

impl Iterator for SynthSfx {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        if self.sample_idx >= self.total_samples {
            return None;
        }
        let t = (self.sample_idx as f32) / (self.total_samples as f32);
        let time_sec = (self.sample_idx as f32) / (self.sample_rate as f32);
        let freq = self.f_start + (self.f_end - self.f_start) * t;
        let tone = (time_sec * freq * TAU).sin();

        // Simple xorshift noise
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        let noise = ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0;

        let env = (1.0 - t).powf(1.8) * (t * 40.0).min(1.0);
        let sample = (tone * (1.0 - self.noise_mix) + noise * self.noise_mix) * env * self.volume * 0.35;
        self.sample_idx += 1;
        Some(sample)
    }
}

impl Source for SynthSfx {
    fn current_frame_len(&self) -> Option<usize> {
        Some((self.total_samples - self.sample_idx) as usize)
    }
    fn channels(&self) -> u16 {
        1
    }
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f32(
            (self.total_samples as f32) / (self.sample_rate as f32),
        ))
    }
}

/// Lightweight audio engine. Gracefully no-ops in headless mode or when no audio device exists.
pub struct AudioEngine {
    _stream: Option<OutputStream>,
    handle: Option<OutputStreamHandle>,
    pub muted: bool,
}

impl AudioEngine {
    pub fn new(enabled: bool) -> Self {
        if !enabled {
            return Self {
                _stream: None,
                handle: None,
                muted: true,
            };
        }
        match OutputStream::try_default() {
            Ok((stream, handle)) => Self {
                _stream: Some(stream),
                handle: Some(handle),
                muted: false,
            },
            Err(_) => Self {
                _stream: None,
                handle: None,
                muted: true,
            },
        }
    }

    pub fn play_sfx(&self, name: &str, volume: f32) {
        if self.muted {
            return;
        }
        let Some(handle) = &self.handle else {
            return;
        };
        let sfx = match name.to_ascii_lowercase().as_str() {
            "jump" => SynthSfx::new(220.0, 520.0, 0.16, volume, 0.04),
            "collect" | "coin" => SynthSfx::new(587.0, 1175.0, 0.22, volume, 0.02),
            "impact" | "hit" => SynthSfx::new(140.0, 48.0, 0.12, volume, 0.45),
            "laser" | "blast" => SynthSfx::new(920.0, 180.0, 0.18, volume, 0.15),
            "explosion" | "boom" => SynthSfx::new(110.0, 28.0, 0.42, volume, 0.72),
            "victory" | "win" => SynthSfx::new(440.0, 880.0, 0.55, volume, 0.02),
            _ => SynthSfx::new(440.0, 440.0, 0.10, volume, 0.0),
        };
        if let Ok(sink) = Sink::try_new(handle) {
            sink.append(sfx);
            sink.detach();
        }
    }

    pub fn flush(&self, queue: &mut Vec<AudioEvent>) {
        for ev in queue.drain(..) {
            if let AudioEvent::Sfx { name, volume } = ev {
                self.play_sfx(&name, volume);
            }
        }
    }
}
