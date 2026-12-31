use anyhow::{Context, Result};
use esr_audio::AudioEngine;
use esr_core::{EngineWorld, QualityPreset};
use esr_physics::PhysicsWorld;
use esr_render::{DrsController, Renderer};
use esr_script::ScriptRuntime;
use glam::Vec3;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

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

fn initial_orbit_from_offset(offset: [f32; 3]) -> (f32, f32, f32) {
    let v = Vec3::from_array(offset);
    let dist = v.length().max(2.0);
    let pitch = (v.y / dist).clamp(-0.98, 0.98).asin();
    let yaw = v.x.atan2(v.z);
    (yaw, pitch, dist)
}

struct LiveApp {
    scene_path: PathBuf,
    world: EngineWorld,
    physics: PhysicsWorld,
    scripts: ScriptRuntime,
    audio: AudioEngine,
    quality: QualityPreset,
    drs: DrsController,
    default_target_fps: u32,
    gpu: Option<GpuState>,

    // Free-cam state (scenes without follow_entity)
    yaw: f32,
    pitch: f32,
    cam_pos: Vec3,

    // Third-person orbit camera state (scenes with follow_entity)
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_dist: f32,

    keys: HashSet<KeyCode>,
    mouse_down: bool,
    cursor_captured: bool,
    focused: bool,

    last_frame: Instant,
    accumulator: f32,
    fps_timer: Instant,
    fps_frames: u32,
    title_base: String,
    scene_mtime: Option<std::time::SystemTime>,
    hot_reload_check: Instant,
}

impl LiveApp {
    fn new(scene_path: PathBuf, quality_override: Option<QualityPreset>, initial_scale: f32, target_fps: u32) -> Result<Self> {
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
        let (orbit_yaw, orbit_pitch, orbit_dist) = initial_orbit_from_offset(world.camera.follow_offset);
        let title_base = format!("EngineSpeedR — {}", world.metadata.name);
        let scene_mtime = std::fs::metadata(&scene_path).and_then(|m| m.modified()).ok();

        Ok(Self {
            scene_path,
            world,
            physics,
            scripts,
            audio,
            quality,
            drs: DrsController::new(initial_scale, target_fps),
            default_target_fps: target_fps.max(60),
            gpu: None,
            yaw,
            pitch,
            cam_pos,
            orbit_yaw,
            orbit_pitch,
            orbit_dist,
            keys: HashSet::new(),
            mouse_down: false,
            cursor_captured: false,
            focused: true,
            last_frame: Instant::now(),
            accumulator: 0.0,
            fps_timer: Instant::now(),
            fps_frames: 0,
            title_base,
            scene_mtime,
            hot_reload_check: Instant::now(),
        })
    }

    fn set_cursor_captured(&mut self, capture: bool) {
        self.cursor_captured = capture;
        if let Some(gpu) = &self.gpu {
            if capture {
                if gpu.window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                    let _ = gpu.window.set_cursor_grab(CursorGrabMode::Confined);
                }
                gpu.window.set_cursor_visible(false);
            } else {
                let _ = gpu.window.set_cursor_grab(CursorGrabMode::None);
                gpu.window.set_cursor_visible(true);
            }
        }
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
                let (oy, op, od) = initial_orbit_from_offset(w.camera.follow_offset);
                self.orbit_yaw = oy;
                self.orbit_pitch = op;
                self.orbit_dist = od;
                self.world = w;
                self.physics = p;
                self.cam_pos = Vec3::from_array(self.world.camera.position);
                let dir = (Vec3::from_array(self.world.camera.target) - self.cam_pos)
                    .normalize_or_zero();
                self.pitch = dir.y.clamp(-0.99, 0.99).asin();
                self.yaw = dir.z.atan2(dir.x);
                if let Some(gpu) = &mut self.gpu {
                    gpu.renderer.reset_scene_caches();
                }
                self.title_base = format!("EngineSpeedR — {}", self.world.metadata.name);
                self.scene_mtime = std::fs::metadata(&self.scene_path)
                    .and_then(|m| m.modified())
                    .ok();
                eprintln!("[speedr] Reloaded {}", self.scene_path.display());
            }
            Err(e) => eprintln!("[speedr] Hot-reload skipped: {e}"),
        }
    }

    fn update_camera(&mut self, dt: f32) {
        if self.world.camera.follow_entity.is_some() {
            let offset = Vec3::new(
                self.orbit_dist * self.orbit_pitch.cos() * self.orbit_yaw.sin(),
                self.orbit_dist * self.orbit_pitch.sin(),
                self.orbit_dist * self.orbit_pitch.cos() * self.orbit_yaw.cos(),
            );
            self.world.camera.follow_offset = [offset.x, offset.y, offset.z];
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
                required_features: adapter.features() & wgpu::Features::RG11B10UFLOAT_RENDERABLE,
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

        let mut renderer = Renderer::new(&device, &queue, &adapter_info, format, config.width, config.height, self.quality);
        renderer.set_render_scale(&device, self.drs.current_scale());
        self.gpu = Some(GpuState { window, surface, config, device, queue, renderer });
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(focused) => {
                self.focused = focused;
                if focused {
                    self.last_frame = Instant::now();
                    event_loop.set_control_flow(ControlFlow::Wait);
                    if let Some(gpu) = &self.gpu {
                        gpu.window.request_redraw();
                    }
                } else {
                    self.mouse_down = false;
                    self.keys.clear();
                    if self.cursor_captured {
                        self.set_cursor_captured(false);
                    }
                }
            }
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
                if button == MouseButton::Left || button == MouseButton::Right {
                    let pressed = state == ElementState::Pressed;
                    self.mouse_down = pressed;
                    if pressed && !self.cursor_captured {
                        self.set_cursor_captured(true);
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.world.camera.follow_entity.is_some() {
                    let scroll = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.02,
                    };
                    self.orbit_dist = (self.orbit_dist - scroll * 1.1).clamp(3.8, 28.0);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    if let Some(name) = key_name(code) {
                        self.world.input.set_key(name, pressed);
                    }
                    if pressed {
                        if code == KeyCode::Tab {
                            self.set_cursor_captured(!self.cursor_captured);
                        } else if code == KeyCode::Escape {
                            if self.cursor_captured {
                                self.set_cursor_captured(false);
                            } else {
                                event_loop.exit();
                            }
                        } else if code == KeyCode::F5
                            || (code == KeyCode::KeyR
                                && (self.keys.contains(&KeyCode::ControlLeft)
                                    || self.keys.contains(&KeyCode::ControlRight)))
                        {
                            self.reload_scene();
                        } else if code == KeyCode::Digit1 {
                            self.set_quality(QualityPreset::Low);
                        } else if code == KeyCode::Digit2 {
                            self.set_quality(QualityPreset::Medium);
                        } else if code == KeyCode::Digit3 {
                            self.set_quality(QualityPreset::High);
                        } else if code == KeyCode::KeyM {
                            self.audio.muted = !self.audio.muted;
                        } else if code == KeyCode::Minus {
                            let next = self.drs.set_manual_scale(self.drs.current_scale() - 0.05);
                            if let Some(gpu) = &mut self.gpu {
                                gpu.renderer.set_render_scale(&gpu.device, next);
                            }
                        } else if code == KeyCode::Equal {
                            let next = self.drs.set_manual_scale(self.drs.current_scale() + 0.05);
                            if let Some(gpu) = &mut self.gpu {
                                gpu.renderer.set_render_scale(&gpu.device, next);
                            }
                        } else if code == KeyCode::Digit0 {
                            let on = self.drs.toggle_enabled(self.default_target_fps);
                            eprintln!("[speedr] Auto-DRS -> {}", if on { "ON" } else { "OFF" });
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

                self.update_camera(dt);

                let fixed_dt = self.world.fixed_dt();
                self.accumulator = (self.accumulator + dt).min(fixed_dt * 4.0);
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
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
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
                    let render_start = Instant::now();
                    let stats = gpu.renderer.render_to_view(&gpu.device, &gpu.queue, &view, &mut self.world);
                    frame.present();
                    let frame_ms = render_start.elapsed().as_secs_f32() * 1000.0;
                    if let Some(next_scale) = self.drs.update(frame_ms) {
                        gpu.renderer.set_render_scale(&gpu.device, next_scale);
                    }

                    self.fps_frames += 1;
                    if now - self.fps_timer >= Duration::from_millis(500) {
                        let fps = self.fps_frames as f32 / (now - self.fps_timer).as_secs_f32();
                        let look_hint = if self.cursor_captured { "Look:ON (Tab/Esc unlock)" } else { "Click to Look" };
                        gpu.window.set_title(&format!(
                            "{} | {:.0} FPS | S:{:.0}%{} | {} draws ({} culled) | {} tris | {} lights | Q:{} | {}",
                            self.title_base,
                            fps,
                            stats.render_scale * 100.0,
                            if self.drs.is_enabled() { " DRS" } else { "" },
                            stats.draws,
                            stats.culled,
                            stats.triangles,
                            stats.point_lights,
                            self.quality.label(),
                            look_hint,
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
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if !self.cursor_captured && !self.mouse_down {
                return;
            }
            let sens = 0.0036;
            if self.world.camera.follow_entity.is_some() {
                self.orbit_yaw -= (dx as f32) * sens;
                self.orbit_pitch = (self.orbit_pitch + (dy as f32) * sens).clamp(0.10, 1.38);
            } else {
                self.yaw += (dx as f32) * sens;
                self.pitch = (self.pitch - (dy as f32) * sens).clamp(-1.45, 1.45);
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            if gpu.window.is_minimized().unwrap_or(false) || !self.focused {
                event_loop.set_control_flow(ControlFlow::wait_duration(Duration::from_millis(120)));
            } else {
                event_loop.set_control_flow(ControlFlow::Wait);
                gpu.window.request_redraw();
            }
        }
    }
}

pub fn run_window(scene_path: PathBuf, quality_override: Option<QualityPreset>, initial_scale: f32, target_fps: u32) -> Result<()> {
    let event_loop = EventLoop::new().context("Failed to create window event loop")?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = LiveApp::new(scene_path, quality_override, initial_scale, target_fps)?;
    event_loop.run_app(&mut app).context("Event loop error")?;
    Ok(())
}