use esr_core::AudioEvent;
use rodio::{OutputStream, OutputStreamHandle, Sink, Source};
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

const MAX_CONCURRENT_VOICES: usize = 16;

/// Procedural audio source using true phase accumulation so pitch sweeps stay exact.
struct SynthSfx {
    sample_rate: u32,
    sample_idx: u64,
    total_samples: u64,
    phase: f32,
    f_start: f32,
    f_end: f32,
    volume: f32,
    noise_mix: f32,
    rng: u32,
    active_voices: Option<Arc<AtomicUsize>>,
}

impl Drop for SynthSfx {
    fn drop(&mut self) {
        if let Some(counter) = self.active_voices.take() {
            counter.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl SynthSfx {
    fn new(
        f_start: f32,
        f_end: f32,
        duration_sec: f32,
        volume: f32,
        noise_mix: f32,
        active_voices: Option<Arc<AtomicUsize>>,
    ) -> Self {
        let sample_rate = 44100;
        Self {
            sample_rate,
            sample_idx: 0,
            total_samples: (duration_sec * sample_rate as f32).max(64.0) as u64,
            phase: 0.0,
            f_start,
            f_end,
            volume: volume.clamp(0.0, 1.0),
            noise_mix: noise_mix.clamp(0.0, 1.0),
            rng: 0x1234_5678,
            active_voices,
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
        let freq = self.f_start + (self.f_end - self.f_start) * t;
        // Phase accumulation guarantees exact instantaneous frequency during sweeps.
        let tone = self.phase.sin();
        self.phase = (self.phase + (freq * TAU) / (self.sample_rate as f32)).rem_euclid(TAU);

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

/// Lightweight audio engine with voice capping and headless no-op fallback.
pub struct AudioEngine {
    _stream: Option<OutputStream>,
    handle: Option<OutputStreamHandle>,
    active_voices: Arc<AtomicUsize>,
    pub muted: bool,
}

impl AudioEngine {
    pub fn new(enabled: bool) -> Self {
        let active_voices = Arc::new(AtomicUsize::new(0));
        if !enabled {
            return Self {
                _stream: None,
                handle: None,
                active_voices,
                muted: true,
            };
        }
        match OutputStream::try_default() {
            Ok((stream, handle)) => Self {
                _stream: Some(stream),
                handle: Some(handle),
                active_voices,
                muted: false,
            },
            Err(_) => Self {
                _stream: None,
                handle: None,
                active_voices,
                muted: true,
            },
        }
    }

    pub fn active_voice_count(&self) -> usize {
        self.active_voices.load(Ordering::Acquire)
    }

    fn try_acquire_voice(&self) -> Option<Arc<AtomicUsize>> {
        let cur = self.active_voices.load(Ordering::Acquire);
        if cur >= MAX_CONCURRENT_VOICES {
            return None;
        }
        self.active_voices.fetch_add(1, Ordering::AcqRel);
        Some(Arc::clone(&self.active_voices))
    }

    pub fn play_sfx(&self, name: &str, volume: f32) {
        if self.muted {
            return;
        }
        let Some(handle) = &self.handle else {
            return;
        };
        let Some(voice_token) = self.try_acquire_voice() else {
            return;
        };
        let sfx = match name.to_ascii_lowercase().as_str() {
            "jump" => SynthSfx::new(220.0, 520.0, 0.16, volume, 0.04, Some(voice_token)),
            "collect" | "coin" => SynthSfx::new(587.0, 1175.0, 0.22, volume, 0.02, Some(voice_token)),
            "impact" | "hit" => SynthSfx::new(140.0, 48.0, 0.12, volume, 0.45, Some(voice_token)),
            "laser" | "blast" => SynthSfx::new(920.0, 180.0, 0.18, volume, 0.15, Some(voice_token)),
            "explosion" | "boom" => SynthSfx::new(110.0, 28.0, 0.42, volume, 0.72, Some(voice_token)),
            "victory" | "win" => SynthSfx::new(440.0, 880.0, 0.55, volume, 0.02, Some(voice_token)),
            _ => SynthSfx::new(440.0, 440.0, 0.10, volume, 0.0, Some(voice_token)),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_accumulation_keeps_sweep_frequency_accurate() {
        // Linear sweep 220 -> 520 Hz over 0.5s has average frequency 370 Hz -> ~185 full cycles.
        // The old time_sec * freq * TAU formula overshot to ~370+ cycles at the tail!
        let sfx = SynthSfx::new(220.0, 520.0, 0.5, 1.0, 0.0, None);
        let samples: Vec<f32> = sfx.collect();
        // Count positive-going zero crossings in the final 0.05s (should be ~25-26 crossings around ~505 Hz).
        let tail = &samples[samples.len() - 2205..];
        let crossings = tail.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        assert!(
            (22..=28).contains(&crossings),
            "expected ~25 cycles in final 50ms (~505 Hz), got {crossings}"
        );
    }

    #[test]
    fn voice_token_releases_on_drop() {
        let counter = Arc::new(AtomicUsize::new(1));
        {
            let _sfx = SynthSfx::new(440.0, 440.0, 0.05, 1.0, 0.0, Some(Arc::clone(&counter)));
            assert_eq!(counter.load(Ordering::Acquire), 1);
        }
        assert_eq!(counter.load(Ordering::Acquire), 0);
    }
}
