use anyhow::{Context, Result};
use esr_audio::AudioEngine;
use esr_core::{EngineWorld, QualityPreset};
use esr_physics::PhysicsWorld;
use esr_render::Renderer;
use esr_script::ScriptRuntime;
use glam::Vec3;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
}

fn key_name(code: KeyCode) -> Option<&'static str> {
    match code {
        KeyCode::KeyW => Some("w"),
        KeyCode::KeyA => Some("a"),
        KeyCode::KeyS => Some("s"),
        KeyCode::KeyD => Some("d"),
        KeyCode::KeyQ => Some("q"),
        KeyCode::KeyE => Some("e"),
        KeyCode::KeyF => Some("f"),
        KeyCode::Space => Some("space"),
        KeyCode::ShiftLeft | KeyCode::ShiftRight => Some("shift"),
        KeyCode::ArrowUp => Some("up"),
        KeyCode::ArrowDown => Some("down"),
        KeyCode::ArrowLeft => Some("left"),
        KeyCode::ArrowRight => Some("right"),
        _ => None,
    }
}

struct LiveApp {
    scene_path: PathBuf,
    world: EngineWorld,
    physics: PhysicsWorld,
    scripts: ScriptRuntime,
    audio: AudioEngine,
    quality: QualityPreset,
    gpu: Option<GpuState>,

    yaw: f32,
    pitch: f32,
    cam_pos: Vec3,
    keys: HashSet<KeyCode>,
    right_mouse_down: bool,

    last_frame: Instant,
    accumulator: f32,
    fps_timer: Instant,
    fps_frames: u32,
    title_base: String,
    scene_mtime: Option<std::time::SystemTime>,
    hot_reload_check: Instant,
}

impl LiveApp {
    fn new(scene_path: PathBuf, quality_override: Option<QualityPreset>) -> Result<Self> {
        let mut world = EngineWorld::load_scene(&scene_path)?;
        let quality = quality_override.unwrap_or(world.environment.quality);
        world.environment.quality = quality;
        let physics = PhysicsWorld::from_engine_world(&mut world);
        let script_path = world
            .metadata
            .script
            .as_deref()
            .map(|s| ScriptRuntime::resolve_script_path(&scene_path, s));
        let scripts = ScriptRuntime::new(script_path)?;
        let audio = AudioEngine::new(true);

        let cam_pos = Vec3::from_array(world.camera.position);
        let cam_target = Vec3::from_array(world.camera.target);
        let dir = (cam_target - cam_pos).normalize_or_zero();
        let pitch = dir.y.clamp(-0.99, 0.99).asin();
        let yaw = dir.z.atan2(dir.x);
        let title_base = format!("EngineSpeedR — {}", world.metadata.name);
        let scene_mtime = std::fs::metadata(&scene_path).and_then(|m| m.modified()).ok();

        Ok(Self {
            scene_path,
            world,
            physics,
            scripts,
            audio,
            quality,
            gpu: None,
            yaw,
            pitch,
            cam_pos,
            keys: HashSet::new(),
            right_mouse_down: false,
            last_frame: Instant::now(),
            accumulator: 0.0,
            fps_timer: Instant::now(),
            fps_frames: 0,
            title_base,
            scene_mtime,
            hot_reload_check: Instant::now(),
        })
    }

    fn reload_scene(&mut self) {
        match EngineWorld::load_scene(&self.scene_path) {
            Ok(mut w) => {
                w.environment.quality = self.quality;
                let p = PhysicsWorld::from_engine_world(&mut w);
                let sp = w
                    .metadata
                    .script
                    .as_deref()
                    .map(|s| ScriptRuntime::resolve_script_path(&self.scene_path, s));
                if let Ok(sc) = ScriptRuntime::new(sp) {
                    self.scripts = sc;
                }
                self.world = w;
                self.physics = p;
                self.cam_pos = Vec3::from_array(self.world.camera.position);
                let dir = (Vec3::from_array(self.world.camera.target) - self.cam_pos)
                    .normalize_or_zero();
                self.pitch = dir.y.clamp(-0.99, 0.99).asin();
                self.yaw = dir.z.atan2(dir.x);
                self.title_base = format!("EngineSpeedR — {}", self.world.metadata.name);
                self.scene_mtime = std::fs::metadata(&self.scene_path)
                    .and_then(|m| m.modified())
                    .ok();
                eprintln!("[speedr] Reloaded {}", self.scene_path.display());
            }
            Err(e) => eprintln!("[speedr] Hot-reload skipped: {e}"),
        }
    }

    fn update_free_camera(&mut self, dt: f32) {
        // If scene uses follow_entity camera (game mode), don't fight the follow camera
        if self.world.camera.follow_entity.is_some() {
            return;
        }
        let forward = Vec3::new(
            self.pitch.cos() * self.yaw.cos(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.sin(),
        )
        .normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let speed = if self.keys.contains(&KeyCode::ShiftLeft) { 16.0 } else { 7.0 };
        let mut move_dir = Vec3::ZERO;
        if self.keys.contains(&KeyCode::KeyW) { move_dir += forward; }
        if self.keys.contains(&KeyCode::KeyS) { move_dir -= forward; }
        if self.keys.contains(&KeyCode::KeyD) { move_dir += right; }
        if self.keys.contains(&KeyCode::KeyA) { move_dir -= right; }
        if self.keys.contains(&KeyCode::KeyE) || self.keys.contains(&KeyCode::Space) { move_dir += Vec3::Y; }
        if self.keys.contains(&KeyCode::KeyQ) { move_dir -= Vec3::Y; }
        if move_dir.length_squared() > 0.0 {
            self.cam_pos += move_dir.normalize() * speed * dt;
        }
        let target = self.cam_pos + forward * 10.0;
        self.world.camera.position = [self.cam_pos.x, self.cam_pos.y, self.cam_pos.z];
        self.world.camera.target = [target.x, target.y, target.z];
    }

    fn set_quality(&mut self, q: QualityPreset) {
        self.quality = q;
        self.world.environment.quality = q;
        if let Some(gpu) = &mut self.gpu {
            gpu.renderer.set_quality(&gpu.device, q);
        }
        eprintln!("[speedr] Quality preset -> {}", q.label());
    }
}

impl ApplicationHandler for LiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(&self.title_base)
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: esr_render::default_backends(),
            ..Default::default()
        });
        let surface = instance.create_surface(window.clone()).expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("GPU adapter");
        let adapter_info = adapter.get_info();
        eprintln!(
            "[speedr] GPU: {} ({:?}) | Quality: {}",
            adapter_info.name,
            adapter_info.backend,
            self.quality.label()
        );

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("esr_window_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))
        .expect("GPU device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);

        let renderer = Renderer::new(&device, &adapter_info, format, config.width, config.height, self.quality);
        self.gpu = Some(GpuState { window, surface, config, device, queue, renderer });
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = &mut self.gpu {
                    if new_size.width > 0 && new_size.height > 0 {
                        gpu.config.width = new_size.width;
                        gpu.config.height = new_size.height;
                        gpu.surface.configure(&gpu.device, &gpu.config);
                        gpu.renderer.resize(&gpu.device, new_size.width, new_size.height);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Right || button == MouseButton::Left {
                    self.right_mouse_down = state == ElementState::Pressed;
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    if let Some(name) = key_name(code) {
                        self.world.input.set_key(name, pressed);
                    }
                    if pressed {
                        if code == KeyCode::Escape {
                            event_loop.exit();
                        } else if code == KeyCode::F5 || code == KeyCode::KeyR {
                            self.reload_scene();
                        } else if code == KeyCode::Digit1 {
                            self.set_quality(QualityPreset::Low);
                        } else if code == KeyCode::Digit2 {
                            self.set_quality(QualityPreset::Medium);
                        } else if code == KeyCode::Digit3 {
                            self.set_quality(QualityPreset::High);
                        } else if code == KeyCode::KeyM {
                            self.audio.muted = !self.audio.muted;
                        }
                        self.keys.insert(code);
                    } else {
                        self.keys.remove(&code);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().min(0.1);
                self.last_frame = now;

                if now - self.hot_reload_check > Duration::from_millis(400) {
                    self.hot_reload_check = now;
                    if self.scripts.check_hot_reload() {
                        eprintln!("[speedr] Script hot-reloaded!");
                    }
                    if let Ok(meta) = std::fs::metadata(&self.scene_path) {
                        if let Ok(mtime) = meta.modified() {
                            if self.scene_mtime != Some(mtime) {
                                self.reload_scene();
                            }
                        }
                    }
                }

                self.update_free_camera(dt);

                let fixed_dt = self.world.fixed_dt();
                self.accumulator += dt;
                let mut steps = 0;
                while self.accumulator >= fixed_dt && steps < 4 {
                    self.scripts.run_tick(&mut self.world, &mut self.physics);
                    self.physics.step(&mut self.world);
                    self.audio.flush(&mut self.world.audio_queue);
                    self.world.input.end_frame();
                    self.accumulator -= fixed_dt;
                    steps += 1;
                }

                if let Some(gpu) = &mut self.gpu {
                    if gpu.config.width == 0 || gpu.config.height == 0 || gpu.window.is_minimized().unwrap_or(false) {
                        return;
                    }
                    let frame = match gpu.surface.get_current_texture() {
                        Ok(f) => f,
                        Err(wgpu::SurfaceError::Lost) => {
                            gpu.surface.configure(&gpu.device, &gpu.config);
                            return;
                        }
                        Err(wgpu::SurfaceError::OutOfMemory) => {
                            event_loop.exit();
                            return;
                        }
                        Err(_) => return,
                    };
                    let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let stats = gpu.renderer.render_to_view(&gpu.device, &gpu.queue, &view, &mut self.world);
                    frame.present();

                    self.fps_frames += 1;
                    if now - self.fps_timer >= Duration::from_millis(500) {
                        let fps = self.fps_frames as f32 / (now - self.fps_timer).as_secs_f32();
                        gpu.window.set_title(&format!(
                            "{} | {:.0} FPS | {} draws ({} culled) | {} tris | {} lights | {} ptcl | AA:{} | Q:{} | F5/R Reload | M Mute",
                            self.title_base,
                            fps,
                            stats.draws,
                            stats.culled,
                            stats.triangles,
                            stats.point_lights,
                            stats.particles,
                            stats.aa_mode,
                            self.quality.label(),
                        ));
                        self.fps_frames = 0;
                        self.fps_timer = now;
                    }
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: winit::event::DeviceId, event: DeviceEvent) {
        if self.right_mouse_down && self.world.camera.follow_entity.is_none() {
            if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
                self.yaw += (dx as f32) * 0.0032;
                self.pitch = (self.pitch - (dy as f32) * 0.0032).clamp(-1.45, 1.45);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            if !gpu.window.is_minimized().unwrap_or(false) {
                gpu.window.request_redraw();
            }
        }
    }
}

pub fn run_window(scene_path: PathBuf, quality_override: Option<QualityPreset>) -> Result<()> {
    let event_loop = EventLoop::new().context("Failed to create window event loop")?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = LiveApp::new(scene_path, quality_override)?;
    event_loop.run_app(&mut app).context("Event loop error")?;
    Ok(())
}
