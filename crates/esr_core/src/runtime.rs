use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Unified input state used identically in live windows AND headless automated playtests.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    pub keys_down: HashSet<String>,
    pub keys_pressed: HashSet<String>,
    pub mouse_buttons: HashSet<String>,
    pub mouse_delta: [f32; 2],
}

impl InputState {
    pub fn set_key(&mut self, key: &str, down: bool) {
        let k = key.to_ascii_lowercase();
        if down {
            if !self.keys_down.contains(&k) {
                self.keys_pressed.insert(k.clone());
            }
            self.keys_down.insert(k);
        } else {
            self.keys_down.remove(&k);
        }
    }

    pub fn is_down(&self, key: &str) -> bool {
        self.keys_down.contains(&key.to_ascii_lowercase())
    }

    pub fn is_pressed(&self, key: &str) -> bool {
        self.keys_pressed.contains(&key.to_ascii_lowercase())
    }

    pub fn end_frame(&mut self) {
        self.keys_pressed.clear();
        self.mouse_delta = [0.0, 0.0];
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CollisionEvent {
    pub a: String,
    pub b: String,
    pub sensor: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum AudioEvent {
    Sfx { name: String, volume: f32 },
    File { path: String, volume: f32 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Particle {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub color: [f32; 4],
    pub size: f32,
    pub age: f32,
    pub lifetime: f32,
    pub gravity_scale: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ParticleSystem {
    pub particles: Vec<Particle>,
    pub rng_state: u64,
}

impl ParticleSystem {
    pub fn new() -> Self {
        Self {
            particles: Vec::with_capacity(512),
            rng_state: 0x9e3779b97f4a7c15,
        }
    }

    fn rand_f32(&mut self) -> f32 {
        // Deterministic xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545f4914f6cdd1d);
        ((v >> 40) as f32) / ((1u64 << 24) as f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn burst(
        &mut self,
        origin: [f32; 3],
        count: usize,
        color: [f32; 3],
        speed: f32,
        size: f32,
        lifetime: f32,
        gravity_scale: f32,
    ) {
        let cap = 2048usize;
        for _ in 0..count {
            if self.particles.len() >= cap {
                self.particles.swap_remove(0);
            }
            let theta = self.rand_f32() * std::f32::consts::TAU;
            let elev = (self.rand_f32() - 0.15) * std::f32::consts::PI * 0.65;
            let spd = speed * (0.35 + self.rand_f32() * 0.85);
            let vx = theta.cos() * elev.cos() * spd;
            let vy = elev.sin().max(0.1) * spd;
            let vz = theta.sin() * elev.cos() * spd;
            let p_size = size * (0.65 + self.rand_f32() * 0.7);
            let p_life = lifetime * (0.6 + self.rand_f32() * 0.6);
            self.particles.push(Particle {
                position: origin,
                velocity: [vx, vy, vz],
                color: [color[0], color[1], color[2], 1.0],
                size: p_size,
                age: 0.0,
                lifetime: p_life,
                gravity_scale,
            });
        }
    }

    pub fn step(&mut self, dt: f32) {
        let mut i = 0;
        while i < self.particles.len() {
            let p = &mut self.particles[i];
            p.age += dt;
            if p.age >= p.lifetime {
                self.particles.swap_remove(i);
                continue;
            }
            p.velocity[1] -= 9.81 * p.gravity_scale * dt;
            p.position[0] += p.velocity[0] * dt;
            p.position[1] += p.velocity[1] * dt;
            p.position[2] += p.velocity[2] * dt;
            let life_t = 1.0 - (p.age / p.lifetime);
            p.color[3] = life_t.clamp(0.0, 1.0);
            i += 1;
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HudTextItem {
    pub id: String,
    pub text: String,
    /// Normalized screen coords [0..1] from top-left
    pub x: f32,
    pub y: f32,
    pub scale: f32,
    pub color: [f32; 4],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HudBarItem {
    pub id: String,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub value: f32, // 0..1
    pub fill_color: [f32; 4],
    pub bg_color: [f32; 4],
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HudState {
    pub texts: Vec<HudTextItem>,
    pub bars: Vec<HudBarItem>,
    pub crosshair: bool,
}

impl HudState {
    pub fn set_text(&mut self, id: &str, text: String, x: f32, y: f32, scale: f32, color: [f32; 4]) {
        if let Some(item) = self.texts.iter_mut().find(|t| t.id == id) {
            item.text = text;
            item.x = x;
            item.y = y;
            item.scale = scale;
            item.color = color;
        } else {
            self.texts.push(HudTextItem {
                id: id.to_string(),
                text,
                x,
                y,
                scale,
                color,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_bar(
        &mut self,
        id: &str,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        value: f32,
        fill_color: [f32; 4],
        bg_color: [f32; 4],
    ) {
        let v = value.clamp(0.0, 1.0);
        if let Some(item) = self.bars.iter_mut().find(|b| b.id == id) {
            item.x = x;
            item.y = y;
            item.width = width;
            item.height = height;
            item.value = v;
            item.fill_color = fill_color;
            item.bg_color = bg_color;
        } else {
            self.bars.push(HudBarItem {
                id: id.to_string(),
                x,
                y,
                width,
                height,
                value: v,
                fill_color,
                bg_color,
            });
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GameVars {
    pub numbers: HashMap<String, f64>,
    pub strings: HashMap<String, String>,
}

/// Scripted input event for automated deterministic agent playtests.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlaytestStep {
    pub tick: u64,
    #[serde(default)]
    pub hold_keys: Vec<String>,
    #[serde(default)]
    pub release_keys: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlaytestScript {
    pub total_ticks: u64,
    #[serde(default)]
    pub steps: Vec<PlaytestStep>,
}
