use anyhow::{anyhow, Context, Result};
use esr_audio::AudioEngine;
use esr_core::{
    BodyType, EngineWorld, EntityDef, Material, MaterialDef, MeshShape, Name, PhysicsDef,
    PointLight, QualityPreset, RigidBody, SceneFile, Tags, Transform,
};
use esr_physics::PhysicsWorld;
use esr_render::{DrsController, HeadlessContext, RenderStats, Renderer};
use esr_script::ScriptRuntime;
use glam::{Quat, Vec3};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::rpc;

const VIEWPORT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const MAX_LOGS: usize = 300;
const AGENT_HIGHLIGHT_SECS: f32 = 3.5;

// --- Unreal-inspired dark palette ---
const BG_DEEP: egui::Color32 = egui::Color32::from_rgb(14, 16, 20);
const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(22, 25, 31);
const BG_HEADER: egui::Color32 = egui::Color32::from_rgb(28, 32, 40);
const BG_INPUT: egui::Color32 = egui::Color32::from_rgb(33, 38, 48);
const BORDER_SUBTLE: egui::Color32 = egui::Color32::from_rgb(46, 52, 64);
const TEXT_MAIN: egui::Color32 = egui::Color32::from_rgb(230, 234, 240);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(144, 154, 170);
const ACCENT_BLUE: egui::Color32 = egui::Color32::from_rgb(59, 130, 246);
const ACCENT_GREEN: egui::Color32 = egui::Color32::from_rgb(34, 197, 94);
const ACCENT_AMBER: egui::Color32 = egui::Color32::from_rgb(245, 158, 11);
const ACCENT_CYAN: egui::Color32 = egui::Color32::from_rgb(34, 211, 238);
const ACCENT_RED: egui::Color32 = egui::Color32::from_rgb(239, 68, 68);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditorMode {
    Edit,
    Playing,
    Paused,
}

impl EditorMode {
    fn label(self) -> &'static str {
        match self {
            Self::Edit => "EDIT",
            Self::Playing => "PLAYING",
            Self::Paused => "PAUSED",
        }
    }
    fn color(self) -> egui::Color32 {
        match self {
            Self::Edit => ACCENT_BLUE,
            Self::Playing => ACCENT_GREEN,
            Self::Paused => ACCENT_AMBER,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogKind {
    Engine,
    Agent,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
struct LogEntry {
    elapsed_sec: f32,
    kind: LogKind,
    text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogFilter {
    All,
    Agent,
    Engine,
    Issues,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InspectorTab {
    Entity,
    World,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BottomTab {
    Console,
    Scripts,
    Scenes,
}

#[derive(Clone, Copy, Debug)]
enum EditorEvent {
    Wake,
}

enum BridgeRequest {
    Health {
        reply: Sender<String>,
    },
    State {
        reply: Sender<String>,
    },
    Rpc {
        body: String,
        reply: Sender<String>,
    },
}

fn spawn_agent_bridge(
    port: u16,
    tx: Sender<BridgeRequest>,
    proxy: EventLoopProxy<EditorEvent>,
) -> std::io::Result<String> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr)?;
    let bound = listener.local_addr()?.to_string();
    std::thread::Builder::new()
        .name("esr_agent_bridge".into())
        .spawn(move || {
            for stream in listener.incoming() {
                if let Ok(stream) = stream {
                    let tx_c = tx.clone();
                    let proxy_c = proxy.clone();
                    let _ = handle_http_client(stream, tx_c, proxy_c);
                }
            }
        })?;
    Ok(bound)
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => return None,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = find_subseq(&buf, b"\r\n\r\n") {
                    header_end = pos + 4;
                    break;
                }
                if buf.len() > 64 * 1024 {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
    let header_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = header_str.lines();
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_ascii_uppercase();
    let path = parts.next()?.to_string();

    let mut content_length: usize = 0;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }
    content_length = content_length.min(2 * 1024 * 1024);

    while buf.len() < header_end + content_length {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(_) => break,
        }
    }
    let body_end = (header_end + content_length).min(buf.len());
    let body = String::from_utf8_lossy(&buf[header_end..body_end]).to_string();
    Some((method, path, body))
}

fn find_subseq(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn handle_http_client(
    mut stream: TcpStream,
    tx: Sender<BridgeRequest>,
    proxy: EventLoopProxy<EditorEvent>,
) -> std::io::Result<()> {
    let Some((method, path, body)) = read_http_request(&mut stream) else {
        return Ok(());
    };
    let clean_path = path.split('?').next().unwrap_or("/");
    if method == "OPTIONS" {
        return write_http_json(&mut stream, "204 No Content", "");
    }
    let (rtx, rrx) = mpsc::channel();
    let req = match (method.as_str(), clean_path) {
        ("GET", "/health") | ("GET", "/") => BridgeRequest::Health { reply: rtx },
        ("GET", "/state") => BridgeRequest::State { reply: rtx },
        ("POST", "/rpc") => BridgeRequest::Rpc { body, reply: rtx },
        _ => {
            return write_http_json(
                &mut stream,
                "404 Not Found",
                r#"{"error":"Use GET /health, GET /state, or POST /rpc"}"#,
            );
        }
    };
    if tx.send(req).is_err() {
        return write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"Editor closing"}"#);
    }
    let _ = proxy.send_event(EditorEvent::Wake);
    match rrx.recv_timeout(Duration::from_secs(20)) {
        Ok(json_body) => write_http_json(&mut stream, "200 OK", &json_body),
        Err(_) => write_http_json(
            &mut stream,
            "504 Gateway Timeout",
            r#"{"error":"Editor main loop timed out"}"#,
        ),
    }
}

struct GpuViewport {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    tex_id: egui::TextureId,
    width: u32,
    height: u32,
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    viewport: GpuViewport,
}

impl GpuViewport {
    fn create_tex(device: &wgpu::Device, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("esr_editor_viewport"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VIEWPORT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn new(device: &wgpu::Device, egui_renderer: &mut egui_wgpu::Renderer, width: u32, height: u32) -> Self {
        let w = width.max(64);
        let h = height.max(64);
        let (tex, view) = Self::create_tex(device, w, h);
        let tex_id = egui_renderer.register_native_texture(device, &view, wgpu::FilterMode::Linear);
        Self {
            tex,
            view,
            tex_id,
            width: w,
            height: h,
        }
    }

    fn resize(
        &mut self,
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) {
        let w = width.max(64);
        let h = height.max(64);
        if w == self.width && h == self.height {
            return;
        }
        let (tex, view) = Self::create_tex(device, w, h);
        egui_renderer.update_egui_texture_from_wgpu_texture(
            device,
            &view,
            wgpu::FilterMode::Linear,
            self.tex_id,
        );
        self.tex = tex;
        self.view = view;
        self.width = w;
        self.height = h;
    }

    fn save_png(&self, device: &wgpu::Device, queue: &wgpu::Queue, output: &Path) -> Result<()> {
        let w = self.width;
        let h = self.height;
        let unpadded = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_editor_vp_readback"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("esr_editor_vp_copy"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().context("Viewport readback closed")??;

        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        let row_bytes = (w * 4) as usize;
        for row in 0..h as usize {
            let start = row * padded as usize;
            pixels.extend_from_slice(&data[start..start + row_bytes]);
        }
        drop(data);
        buf.unmap();

        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        image::save_buffer(output, &pixels, w, h, image::ColorType::Rgba8)
            .with_context(|| format!("Failed to save '{}'", output.display()))?;
        Ok(())
    }
}

fn game_key_name(code: KeyCode) -> Option<&'static str> {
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

fn scan_scenes() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir("scenes") {
        for entry in rd.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.ends_with(".scene.toml") {
                    out.push(p);
                }
            }
        }
    }
    out.sort();
    out
}

fn camera_angles_from_world(world: &EngineWorld) -> (Vec3, f32, f32) {
    let pos = Vec3::from_array(world.camera.position);
    let target = Vec3::from_array(world.camera.target);
    let dir = (target - pos).normalize_or(Vec3::NEG_Z);
    let pitch = dir.y.clamp(-0.99, 0.99).asin();
    let yaw = dir.z.atan2(dir.x);
    (pos, yaw, pitch)
}

fn apply_editor_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.dark_mode = true;
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_DEEP;
    visuals.faint_bg_color = BG_HEADER;
    visuals.code_bg_color = BG_DEEP;
    visuals.window_stroke = egui::Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.window_corner_radius = egui::CornerRadius::same(4);
    visuals.selection.bg_fill = egui::Color32::from_rgb(37, 99, 235);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(248, 250, 252));

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, TEXT_MAIN);
    visuals.widgets.noninteractive.corner_radius = egui::CornerRadius::same(3);

    visuals.widgets.inactive.bg_fill = BG_INPUT;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, TEXT_MAIN);
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(3);

    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(48, 56, 70);
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT_BLUE);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(3);

    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(56, 82, 128);
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT_BLUE);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    visuals.widgets.active.corner_radius = egui::CornerRadius::same(3);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(6.0, 4.0);
    style.spacing.button_padding = egui::vec2(7.0, 3.0);
    style.spacing.window_margin = egui::Margin::same(6);
    style.spacing.indent = 12.0;
    ctx.set_style(style);
}

#[derive(Clone, Copy)]
struct PendingActions {
    save: bool,
    reload: bool,
    play: bool,
    pause: bool,
    stop: bool,
    step_ticks: u64,
    reload_script: bool,
    focus_selected: bool,
    duplicate_selected: bool,
    delete_selected: bool,
    spawn_kind: Option<&'static str>,
    set_quality: Option<QualityPreset>,
    set_scale: Option<f32>,
    toggle_drs: bool,
    load_scene: Option<usize>,
    refresh_scenes: bool,
    physics_sync: bool,
}

impl Default for PendingActions {
    fn default() -> Self {
        Self {
            save: false,
            reload: false,
            play: false,
            pause: false,
            stop: false,
            step_ticks: 0,
            reload_script: false,
            focus_selected: false,
            duplicate_selected: false,
            delete_selected: false,
            spawn_kind: None,
            set_quality: None,
            set_scale: None,
            toggle_drs: false,
            load_scene: None,
            refresh_scenes: false,
            physics_sync: false,
        }
    }
}

struct EditorApp {
    scene_path: PathBuf,
    scenes: Vec<PathBuf>,
    world: EngineWorld,
    physics: PhysicsWorld,
    scripts: ScriptRuntime,
    audio: AudioEngine,
    headless_rpc: Option<HeadlessContext>,

    mode: EditorMode,
    edit_snapshot: Option<SceneFile>,
    edit_cam_backup: Option<(Vec3, f32, f32)>,

    quality: QualityPreset,
    drs: DrsController,
    default_target_fps: u32,
    auto_reload: bool,

    // Editor camera
    cam_pos: Vec3,
    yaw: f32,
    pitch: f32,
    keys: HashSet<KeyCode>,
    rmb_down: bool,
    lmb_down: bool,
    cursor_captured: bool,
    viewport_hovered: bool,
    viewport_focused: bool,
    desired_vp_size: (u32, u32),

    // UI state
    selected: Option<String>,
    outliner_search: String,
    inspector_tab: InspectorTab,
    bottom_tab: BottomTab,
    bottom_open: bool,
    log_filter: LogFilter,
    logs: VecDeque<LogEntry>,
    start_time: Instant,
    tags_buffer: String,
    tags_entity: Option<String>,

    // Live telemetry
    last_stats: RenderStats,
    last_frame: Instant,
    accumulator: f32,
    fps_timer: Instant,
    fps_frames: u32,
    fps_display: f32,
    frame_ms_ema: f32,

    // Hot-reload tracking
    scene_mtime: Option<SystemTime>,
    hot_reload_check: Instant,

    // AI Agent bridge
    bridge_addr: String,
    bridge_port: u16,
    rpc_rx: Option<Receiver<BridgeRequest>>,
    agent_last_time: Option<Instant>,
    agent_last_method: String,
    agent_highlights: HashMap<String, Instant>,
    agent_cmd_count: u64,

    // GPU
    gpu: Option<GpuState>,
}

impl EditorApp {
    fn new(
        scene_path: PathBuf,
        quality_override: Option<QualityPreset>,
        initial_scale: f32,
        port: u16,
        target_fps: u32,
        proxy: EventLoopProxy<EditorEvent>,
    ) -> Result<Self> {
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
        let (cam_pos, yaw, pitch) = camera_angles_from_world(&world);
        let scene_mtime = std::fs::metadata(&scene_path).and_then(|m| m.modified()).ok();
        let mut scenes = scan_scenes();
        if !scenes.iter().any(|p| p == &scene_path) && scene_path.exists() {
            scenes.push(scene_path.clone());
            scenes.sort();
        }

        let (rpc_tx, rpc_rx) = mpsc::channel();
        let (bridge_addr, bridge_ok_msg, bridge_err) =
            match spawn_agent_bridge(port, rpc_tx, proxy.clone()) {
                Ok(bound) => (bound.clone(), Some(format!("AI agent live bridge listening at http://{bound}/rpc")), None),
                Err(e) => (
                    format!("unavailable ({e})"),
                    None,
                    Some(format!("Agent bridge port {port} failed to bind: {e}")),
                ),
            };

        let mut logs = VecDeque::with_capacity(MAX_LOGS);
        logs.push_back(LogEntry {
            elapsed_sec: 0.0,
            kind: LogKind::Engine,
            text: format!("Loaded scene '{}' ({})", world.metadata.name, scene_path.display()),
        });
        if let Some(m) = bridge_ok_msg {
            logs.push_back(LogEntry { elapsed_sec: 0.0, kind: LogKind::Agent, text: m });
        }
        if let Some(e) = bridge_err {
            logs.push_back(LogEntry { elapsed_sec: 0.0, kind: LogKind::Error, text: e });
        }

        Ok(Self {
            scene_path,
            scenes,
            world,
            physics,
            scripts,
            audio,
            headless_rpc: None,
            mode: EditorMode::Edit,
            edit_snapshot: None,
            edit_cam_backup: None,
            quality,
            drs: DrsController::new(initial_scale, target_fps),
            default_target_fps: target_fps.max(60),
            auto_reload: true,
            cam_pos,
            yaw,
            pitch,
            keys: HashSet::new(),
            rmb_down: false,
            lmb_down: false,
            cursor_captured: false,
            viewport_hovered: false,
            viewport_focused: false,
            desired_vp_size: (960, 560),
            selected: None,
            outliner_search: String::new(),
            inspector_tab: InspectorTab::Entity,
            bottom_tab: BottomTab::Console,
            bottom_open: true,
            log_filter: LogFilter::All,
            logs,
            start_time: Instant::now(),
            tags_buffer: String::new(),
            tags_entity: None,
            last_stats: RenderStats::default(),
            last_frame: Instant::now(),
            accumulator: 0.0,
            fps_timer: Instant::now(),
            fps_frames: 0,
            fps_display: 0.0,
            frame_ms_ema: 16.6,
            scene_mtime,
            hot_reload_check: Instant::now(),
            bridge_addr,
            bridge_port: port,
            rpc_rx: Some(rpc_rx),
            agent_last_time: None,
            agent_last_method: String::new(),
            agent_highlights: HashMap::new(),
            agent_cmd_count: 0,
            gpu: None,
        })
    }

    fn log(&mut self, kind: LogKind, text: impl Into<String>) {
        if self.logs.len() >= MAX_LOGS {
            self.logs.pop_front();
        }
        self.logs.push_back(LogEntry {
            elapsed_sec: self.start_time.elapsed().as_secs_f32(),
            kind,
            text: text.into(),
        });
    }

    fn mark_agent_touch(&mut self, method: &str, entity: Option<&str>) {
        self.agent_last_time = Some(Instant::now());
        self.agent_last_method = method.to_string();
        self.agent_cmd_count += 1;
        if let Some(name) = entity {
            self.agent_highlights.insert(name.to_string(), Instant::now());
        }
    }

    fn is_agent_active(&self) -> bool {
        self.agent_last_time
            .map(|t| t.elapsed() < Duration::from_secs(3))
            .unwrap_or(false)
    }

    fn load_scene_path(&mut self, path: PathBuf) -> Result<()> {
        let mut w = EngineWorld::load_scene(&path)?;
        w.environment.quality = self.quality;
        let p = PhysicsWorld::from_engine_world(&mut w);
        let sp = w
            .metadata
            .script
            .as_deref()
            .map(|s| ScriptRuntime::resolve_script_path(&path, s));
        let sc = ScriptRuntime::new(sp)?;
        let (pos, yaw, pitch) = camera_angles_from_world(&w);
        self.scene_path = path.clone();
        self.world = w;
        self.physics = p;
        self.scripts = sc;
        self.mode = EditorMode::Edit;
        self.edit_snapshot = None;
        self.edit_cam_backup = None;
        self.cam_pos = pos;
        self.yaw = yaw;
        self.pitch = pitch;
        self.selected = None;
        self.tags_entity = None;
        self.scene_mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        if let Some(gpu) = &mut self.gpu {
            gpu.renderer.reset_scene_caches();
            gpu.window.set_title(&format!("EngineSpeedR Studio — {}", self.world.metadata.name));
        }
        self.log(
            LogKind::Engine,
            format!("Loaded '{}' ({})", self.world.metadata.name, path.display()),
        );
        Ok(())
    }

    fn reload_scene(&mut self) {
        let path = self.scene_path.clone();
        if let Err(e) = self.load_scene_path(path) {
            self.log(LogKind::Error, format!("Reload failed: {e}"));
        }
    }

    fn save_scene(&mut self) -> Result<()> {
        // If playing, warn and save current state (or edit snapshot? Save current scene cleanly)
        let sf = self.world.to_scene_file();
        sf.save(&self.scene_path)?;
        self.scene_mtime = std::fs::metadata(&self.scene_path).and_then(|m| m.modified()).ok();
        self.log(LogKind::Engine, format!("Saved scene to {}", self.scene_path.display()));
        Ok(())
    }

    fn set_cursor_capture(&mut self, captured: bool) {
        self.cursor_captured = captured;
        if let Some(gpu) = &self.gpu {
            if captured {
                let grabbed = gpu
                    .window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| gpu.window.set_cursor_grab(CursorGrabMode::Confined));
                if grabbed.is_err() {
                    self.cursor_captured = false;
                }
                gpu.window.set_cursor_visible(!self.cursor_captured);
            } else {
                let _ = gpu.window.set_cursor_grab(CursorGrabMode::None);
                gpu.window.set_cursor_visible(true);
            }
        }
    }

    fn enter_play(&mut self) {
        if self.mode == EditorMode::Playing {
            self.viewport_focused = true;
            self.set_cursor_capture(true);
            return;
        }
        if self.mode == EditorMode::Edit {
            self.edit_snapshot = Some(self.world.to_scene_file());
            self.edit_cam_backup = Some((self.cam_pos, self.yaw, self.pitch));
            self.log(LogKind::Engine, "PLAY started — mouse look active (Tab/Esc to release cursor)");
        } else {
            self.log(LogKind::Engine, "PLAY resumed");
        }
        self.mode = EditorMode::Playing;
        self.viewport_focused = true;
        self.set_cursor_capture(true);
        self.last_frame = Instant::now();
    }

    fn pause_play(&mut self) {
        if self.mode == EditorMode::Playing {
            self.set_cursor_capture(false);
            self.mode = EditorMode::Paused;
            self.log(LogKind::Engine, "Simulation PAUSED");
        }
    }

    fn stop_play(&mut self) {
        if self.mode == EditorMode::Edit {
            return;
        }
        if let Some(snap) = self.edit_snapshot.take() {
            match EngineWorld::from_scene(&snap) {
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
                    if let Some(gpu) = &mut self.gpu {
                        gpu.renderer.reset_scene_caches();
                    }
                }
                Err(e) => self.log(LogKind::Error, format!("Failed to restore edit snapshot: {e}")),
            }
        }
        if let Some((pos, yaw, pitch)) = self.edit_cam_backup.take() {
            self.cam_pos = pos;
            self.yaw = yaw;
            self.pitch = pitch;
            self.sync_camera_to_world();
        }
        self.set_cursor_capture(false);
        self.lmb_down = false;
        self.rmb_down = false;
        self.world.input.keys_down.clear();
        self.mode = EditorMode::Edit;
        self.log(LogKind::Engine, "STOP — restored pre-play scene state");
    }

    fn step_ticks(&mut self, count: u64) {
        if self.mode == EditorMode::Edit {
            self.edit_snapshot = Some(self.world.to_scene_file());
            self.edit_cam_backup = Some((self.cam_pos, self.yaw, self.pitch));
            self.mode = EditorMode::Paused;
        }
        for _ in 0..count {
            self.scripts.run_tick(&mut self.world, &mut self.physics);
            self.physics.step(&mut self.world);
            self.audio.flush(&mut self.world.audio_queue);
            self.world.input.end_frame();
        }
        self.log(LogKind::Engine, format!("Stepped +{count} tick(s) -> tick {}", self.world.tick));
    }

    fn sync_camera_to_world(&mut self) {
        let forward = Vec3::new(
            self.pitch.cos() * self.yaw.cos(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.sin(),
        )
        .normalize_or(Vec3::NEG_Z);
        let target = self.cam_pos + forward * 10.0;
        self.world.camera.position = [self.cam_pos.x, self.cam_pos.y, self.cam_pos.z];
        self.world.camera.target = [target.x, target.y, target.z];
    }

    fn focus_entity(&mut self, name: &str) {
        let Some(entity) = self.world.find_entity(name) else {
            return;
        };
        let Some(tf) = self.world.ecs.get::<Transform>(entity).copied() else {
            return;
        };
        let radius = self
            .world
            .ecs
            .get::<MeshShape>(entity)
            .map(|m| match m {
                MeshShape::Box { size } => Vec3::from_array(*size).length() * 0.5,
                MeshShape::Sphere { radius } => *radius,
                MeshShape::Cylinder { radius, height } => radius.max(height * 0.5),
                MeshShape::Plane { size } => size[0].max(size[1]) * 0.4,
                MeshShape::Gltf { .. } => 2.0,
            })
            .unwrap_or(1.2)
            .max(0.8);
        let back = Vec3::new(
            -self.pitch.cos() * self.yaw.cos(),
            -self.pitch.sin() * 0.5 + 0.35,
            -self.pitch.cos() * self.yaw.sin(),
        )
        .normalize_or(Vec3::new(0.0, 0.35, 1.0));
        self.cam_pos = tf.position + back * (radius * 3.4 + 2.0);
        let dir = (tf.position - self.cam_pos).normalize_or(Vec3::NEG_Z);
        self.pitch = dir.y.clamp(-0.99, 0.99).asin();
        self.yaw = dir.z.atan2(dir.x);
        self.sync_camera_to_world();
        self.log(LogKind::Engine, format!("Focused camera on '{name}'"));
    }

    fn spawn_preset(&mut self, kind: &str) {
        let forward = Vec3::new(
            self.pitch.cos() * self.yaw.cos(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.sin(),
        )
        .normalize_or(Vec3::NEG_Z);
        let pos = self.cam_pos + forward * 4.5;
        let base_name = match kind {
            "sphere" => "sphere",
            "cylinder" => "cylinder",
            "light" => "point_light",
            _ => "box",
        };
        let mut idx = 1u32;
        let name = loop {
            let cand = format!("{base_name}_{idx}");
            if self.world.find_entity(&cand).is_none() {
                break cand;
            }
            idx += 1;
        };
        let def = match kind {
            "sphere" => EntityDef {
                name: name.clone(),
                tags: vec!["prop".into()],
                position: [pos.x, pos.y.max(0.5), pos.z],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
                mesh: Some(MeshShape::Sphere { radius: 0.45 }),
                material: Some(MaterialDef {
                    color: [0.22, 0.62, 0.95],
                    metallic: 0.35,
                    roughness: 0.25,
                    ..Default::default()
                }),
                physics: Some(PhysicsDef::default()),
                point_light: None,
                spin: None,
                bob: None,
                patrol: None,
            },
            "cylinder" => EntityDef {
                name: name.clone(),
                tags: vec!["prop".into()],
                position: [pos.x, pos.y.max(0.6), pos.z],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
                mesh: Some(MeshShape::Cylinder { radius: 0.38, height: 1.1 }),
                material: Some(MaterialDef {
                    color: [0.88, 0.56, 0.22],
                    metallic: 0.15,
                    roughness: 0.42,
                    ..Default::default()
                }),
                physics: Some(PhysicsDef::default()),
                point_light: None,
                spin: None,
                bob: None,
                patrol: None,
            },
            "light" => EntityDef {
                name: name.clone(),
                tags: vec!["light".into()],
                position: [pos.x, pos.y.max(1.2), pos.z],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
                mesh: Some(MeshShape::Sphere { radius: 0.12 }),
                material: Some(MaterialDef {
                    color: [1.0, 0.92, 0.72],
                    emissive: [1.0, 0.85, 0.58],
                    emissive_strength: 6.0,
                    cast_shadow: Some(false),
                    ..Default::default()
                }),
                physics: None,
                point_light: Some(PointLight {
                    color: [1.0, 0.88, 0.66],
                    intensity: 10.0,
                    range: 12.0,
                    spot_dir: None,
                    inner_cone_deg: None,
                    outer_cone_deg: None,
                }),
                spin: None,
                bob: None,
                patrol: None,
            },
            _ => EntityDef {
                name: name.clone(),
                tags: vec!["prop".into()],
                position: [pos.x, pos.y.max(0.5), pos.z],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
                mesh: Some(MeshShape::Box { size: [0.9, 0.9, 0.9] }),
                material: Some(MaterialDef {
                    color: [0.82, 0.84, 0.86],
                    metallic: 0.0,
                    roughness: 0.48,
                    ..Default::default()
                }),
                physics: Some(PhysicsDef::default()),
                point_light: None,
                spin: None,
                bob: None,
                patrol: None,
            },
        };
        self.world.spawn_def(def);
        self.physics.sync_incremental(&mut self.world);
        self.selected = Some(name.clone());
        self.inspector_tab = InspectorTab::Entity;
        self.log(LogKind::Engine, format!("Spawned '{name}' ({kind})"));
    }

    fn set_quality(&mut self, q: QualityPreset) {
        self.quality = q;
        self.world.environment.quality = q;
        if let Some(gpu) = &mut self.gpu {
            gpu.renderer.set_quality(&gpu.device, q);
        }
        self.log(LogKind::Engine, format!("Quality -> {}", q.label()));
    }

    fn set_scale(&mut self, s: f32) {
        let clamped = self.drs.set_manual_scale(s);
        if let Some(gpu) = &mut self.gpu {
            gpu.renderer.set_render_scale(&gpu.device, clamped);
        }
    }

    fn process_rpc_queue(&mut self) {
        let Some(rx) = self.rpc_rx.take() else {
            return;
        };
        while let Ok(req) = rx.try_recv() {
            match req {
                BridgeRequest::Health { reply } => {
                    let payload = json!({
                        "ok": true,
                        "engine": "EngineSpeedR Studio",
                        "version": env!("CARGO_PKG_VERSION"),
                        "mode": self.mode.label(),
                        "scene": self.scene_path.display().to_string(),
                        "scene_name": self.world.metadata.name,
                        "tick": self.world.tick,
                        "fps": (self.fps_display * 10.0).round() / 10.0,
                        "quality": self.quality.label(),
                        "port": self.bridge_port
                    });
                    let _ = reply.send(payload.to_string());
                }
                BridgeRequest::State { reply } => {
                    let recent_logs: Vec<Value> = self
                        .logs
                        .iter()
                        .rev()
                        .take(15)
                        .map(|l| {
                            json!({
                                "t": (l.elapsed_sec * 100.0).round() / 100.0,
                                "kind": format!("{:?}", l.kind).to_ascii_lowercase(),
                                "text": l.text
                            })
                        })
                        .collect();
                    let payload = json!({
                        "mode": self.mode.label(),
                        "selected": self.selected,
                        "quality": self.quality.label(),
                        "render_scale": self.drs.current_scale(),
                        "fps": (self.fps_display * 10.0).round() / 10.0,
                        "frame_ms": (self.frame_ms_ema * 100.0).round() / 100.0,
                        "stats": self.last_stats,
                        "script_error": self.scripts.last_error,
                        "agent_commands": self.agent_cmd_count,
                        "recent_logs": recent_logs,
                        "world": self.world.snapshot(),
                    });
                    let _ = reply.send(payload.to_string());
                }
                BridgeRequest::Rpc { body, reply } => {
                    let resp = self.handle_rpc_body(&body);
                    let _ = reply.send(resp);
                }
            }
        }
        self.rpc_rx = Some(rx);
    }

    fn handle_rpc_body(&mut self, body: &str) -> String {
        let req: Value = match serde_json::from_str(body) {
            Ok(v) => v,
            Err(e) => {
                return json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                })
                .to_string();
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let target_entity = params
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        self.mark_agent_touch(method, target_entity.as_deref());

        let result = self.dispatch_editor_or_world(method, &params);
        match result {
            Ok(val) => {
                if method != "world.inspect" && method != "editor.status" && method != "engine.info" {
                    let summary = if let Some(n) = target_entity.as_deref() {
                        format!("{method} ({n})")
                    } else if method == "editor.log" {
                        params
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string()
                    } else {
                        method.to_string()
                    };
                    self.log(LogKind::Agent, summary);
                }
                json!({ "jsonrpc": "2.0", "id": id, "result": val }).to_string()
            }
            Err(e) => {
                self.log(LogKind::Error, format!("Agent {method} failed: {e}"));
                json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": e.to_string() } }).to_string()
            }
        }
    }

    fn dispatch_editor_or_world(&mut self, method: &str, params: &Value) -> Result<Value> {
        match method {
            "editor.status" => Ok(json!({
                "mode": self.mode.label(),
                "scene_path": self.scene_path.display().to_string(),
                "scene_name": self.world.metadata.name,
                "selected": self.selected,
                "quality": self.quality.label(),
                "render_scale": self.drs.current_scale(),
                "fps": (self.fps_display * 10.0).round() / 10.0,
                "frame_ms": (self.frame_ms_ema * 100.0).round() / 100.0,
                "viewport_size": self.gpu.as_ref().map(|g| [g.viewport.width, g.viewport.height]),
                "stats": self.last_stats,
                "tick": self.world.tick,
                "script_error": self.scripts.last_error,
                "bridge": format!("http://{}/rpc", self.bridge_addr),
                "methods": [
                    "editor.status", "editor.play", "editor.pause", "editor.stop",
                    "editor.select", "editor.focus", "editor.load_scene",
                    "editor.set_quality", "editor.set_scale", "editor.log",
                    "editor.screenshot_viewport"
                ]
            })),
            "editor.play" => {
                self.enter_play();
                Ok(json!({ "mode": self.mode.label() }))
            }
            "editor.pause" => {
                self.pause_play();
                Ok(json!({ "mode": self.mode.label() }))
            }
            "editor.stop" => {
                self.stop_play();
                Ok(json!({ "mode": self.mode.label() }))
            }
            "editor.select" => {
                let name = params.get("name").and_then(|v| v.as_str()).map(|s| s.to_string());
                if let Some(ref n) = name {
                    if self.world.find_entity(n).is_none() {
                        return Err(anyhow!("Entity '{n}' not found"));
                    }
                    self.inspector_tab = InspectorTab::Entity;
                }
                self.selected = name.clone();
                Ok(json!({ "selected": name }))
            }
            "editor.focus" => {
                let name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing 'name'"))?;
                if self.world.find_entity(name).is_none() {
                    return Err(anyhow!("Entity '{name}' not found"));
                }
                self.selected = Some(name.to_string());
                self.focus_entity(name);
                Ok(json!({ "focused": name, "camera": self.world.camera }))
            }
            "editor.load_scene" => {
                let path = params
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing 'path'"))?;
                self.load_scene_path(PathBuf::from(path))?;
                Ok(json!({ "loaded": path, "scene_name": self.world.metadata.name }))
            }
            "editor.set_quality" => {
                let q_str = params
                    .get("quality")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing 'quality'"))?;
                let q = QualityPreset::parse(q_str)?;
                self.set_quality(q);
                Ok(json!({ "quality": q.label() }))
            }
            "editor.set_scale" => {
                let s = params
                    .get("scale")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| anyhow!("Missing 'scale'"))? as f32;
                self.set_scale(s);
                Ok(json!({ "render_scale": self.drs.current_scale() }))
            }
            "editor.log" => {
                let level = params.get("level").and_then(|v| v.as_str()).unwrap_or("agent");
                let msg = params.get("message").and_then(|v| v.as_str()).unwrap_or("");
                let kind = match level {
                    "warn" => LogKind::Warn,
                    "error" => LogKind::Error,
                    "engine" | "info" => LogKind::Engine,
                    _ => LogKind::Agent,
                };
                if level != "agent" {
                    self.log(kind, msg);
                }
                Ok(json!({ "logged": true }))
            }
            "editor.screenshot_viewport" => {
                let out_str = params
                    .get("output")
                    .and_then(|v| v.as_str())
                    .unwrap_or("editor_viewport.png");
                let out_path = PathBuf::from(out_str);
                let Some(gpu) = &mut self.gpu else {
                    return Err(anyhow!("GPU viewport not initialized yet"));
                };
                // Render fresh frame before readback so recent mutations appear immediately
                gpu.renderer
                    .render_to_view(&gpu.device, &gpu.queue, &gpu.viewport.view, &mut self.world);
                gpu.viewport.save_png(&gpu.device, &gpu.queue, &out_path)?;
                Ok(json!({
                    "output": out_path.display().to_string(),
                    "width": gpu.viewport.width,
                    "height": gpu.viewport.height,
                    "tick": self.world.tick
                }))
            }
            other => {
                let res = rpc::dispatch(
                    other,
                    params,
                    &self.scene_path,
                    &mut self.world,
                    &mut self.physics,
                    &mut self.scripts,
                    &mut self.headless_rpc,
                )?;
                if other == "world.set_camera" {
                    let (pos, yaw, pitch) = camera_angles_from_world(&self.world);
                    self.cam_pos = pos;
                    self.yaw = yaw;
                    self.pitch = pitch;
                } else if other == "world.reset" {
                    self.world.environment.quality = self.quality;
                    let (pos, yaw, pitch) = camera_angles_from_world(&self.world);
                    self.cam_pos = pos;
                    self.yaw = yaw;
                    self.pitch = pitch;
                    self.mode = EditorMode::Edit;
                    self.edit_snapshot = None;
                    if let Some(gpu) = &mut self.gpu {
                        gpu.renderer.reset_scene_caches();
                    }
                } else if other == "world.set_environment" {
                    self.quality = self.world.environment.quality;
                    if let Some(gpu) = &mut self.gpu {
                        gpu.renderer.set_quality(&gpu.device, self.quality);
                    }
                } else if other == "world.spawn" || other == "world.duplicate" {
                    if let Some(n) = res
                        .get("spawned")
                        .or_else(|| res.get("duplicated"))
                        .and_then(|v| v.as_str())
                    {
                        self.agent_highlights.insert(n.to_string(), Instant::now());
                        self.selected = Some(n.to_string());
                    }
                } else if other == "world.save" {
                    self.scene_mtime = std::fs::metadata(&self.scene_path)
                        .and_then(|m| m.modified())
                        .ok();
                } else if other == "world.delete" {
                    if let Some(n) = params.get("name").and_then(|v| v.as_str()) {
                        if self.selected.as_deref() == Some(n) {
                            self.selected = None;
                        }
                    }
                }
                Ok(res)
            }
        }
    }

    fn update_fly_camera(&mut self, dt: f32) {
        let text_focused = self
            .gpu
            .as_ref()
            .map(|g| g.egui_ctx.wants_keyboard_input())
            .unwrap_or(false);
        if text_focused {
            return;
        }
        // In Play mode with a follow_entity player controller, let the player script drive the camera.
        let script_drives_cam = self.mode == EditorMode::Playing && self.world.camera.follow_entity.is_some();
        if script_drives_cam {
            return;
        }
        let can_fly = self.cursor_captured
            || self.rmb_down
            || self.lmb_down
            || self.viewport_focused
            || self.viewport_hovered
            || self.mode == EditorMode::Playing;
        if !can_fly {
            return;
        }
        let forward = Vec3::new(
            self.pitch.cos() * self.yaw.cos(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.sin(),
        )
        .normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let speed = if self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight) {
            14.0
        } else {
            5.5
        };
        let mut mv = Vec3::ZERO;
        if self.keys.contains(&KeyCode::KeyW) || self.keys.contains(&KeyCode::ArrowUp) { mv += forward; }
        if self.keys.contains(&KeyCode::KeyS) || self.keys.contains(&KeyCode::ArrowDown) { mv -= forward; }
        if self.keys.contains(&KeyCode::KeyD) || self.keys.contains(&KeyCode::ArrowRight) { mv += right; }
        if self.keys.contains(&KeyCode::KeyA) || self.keys.contains(&KeyCode::ArrowLeft) { mv -= right; }
        if self.keys.contains(&KeyCode::KeyE) || self.keys.contains(&KeyCode::Space) { mv += Vec3::Y; }
        if self.keys.contains(&KeyCode::KeyQ) { mv -= Vec3::Y; }
        if mv.length_squared() > 0.0 {
            self.cam_pos += mv.normalize() * speed * dt;
            self.sync_camera_to_world();
        }
    }

    fn apply_actions(&mut self, act: PendingActions) {
        if act.save {
            if let Err(e) = self.save_scene() {
                self.log(LogKind::Error, format!("Save failed: {e}"));
            }
        }
        if act.reload {
            self.reload_scene();
        }
        if act.play {
            self.enter_play();
        }
        if act.pause {
            self.pause_play();
        }
        if act.stop {
            self.stop_play();
        }
        if act.step_ticks > 0 {
            self.step_ticks(act.step_ticks);
        }
        if act.reload_script {
            match self.scripts.reload() {
                Ok(true) => self.log(LogKind::Engine, "Script reloaded cleanly"),
                Ok(false) => self.log(LogKind::Warn, "No script attached to reload"),
                Err(e) => self.log(LogKind::Error, format!("Script reload error: {e}")),
            }
        }
        if act.focus_selected {
            if let Some(n) = self.selected.clone() {
                self.focus_entity(&n);
            }
        }
        if act.duplicate_selected {
            if let Some(n) = self.selected.clone() {
                match self.dispatch_editor_or_world("world.duplicate", &json!({ "name": n })) {
                    Ok(v) => {
                        if let Some(nn) = v.get("duplicated").and_then(|x| x.as_str()) {
                            self.selected = Some(nn.to_string());
                            self.log(LogKind::Engine, format!("Duplicated '{n}' -> '{nn}'"));
                        }
                    }
                    Err(e) => self.log(LogKind::Error, format!("Duplicate failed: {e}")),
                }
            }
        }
        if act.delete_selected {
            if let Some(n) = self.selected.clone() {
                if self.world.delete_entity_by_name(&n) {
                    self.physics.sync_incremental(&mut self.world);
                    self.selected = None;
                    self.log(LogKind::Engine, format!("Deleted '{n}'"));
                }
            }
        }
        if let Some(kind) = act.spawn_kind {
            self.spawn_preset(kind);
        }
        if let Some(q) = act.set_quality {
            self.set_quality(q);
        }
        if let Some(s) = act.set_scale {
            self.set_scale(s);
        }
        if act.toggle_drs {
            let on = self.drs.toggle_enabled(self.default_target_fps);
            self.log(LogKind::Engine, format!("Auto-DRS -> {}", if on { "ON" } else { "OFF" }));
        }
        if act.refresh_scenes {
            self.scenes = scan_scenes();
        }
        if let Some(idx) = act.load_scene {
            if let Some(p) = self.scenes.get(idx).cloned() {
                if let Err(e) = self.load_scene_path(p) {
                    self.log(LogKind::Error, format!("Failed to load scene: {e}"));
                }
            }
        }
        if act.physics_sync {
            self.physics.sync_from_ecs(&mut self.world);
        }
    }

    fn draw_ui(&mut self, ctx: &egui::Context, vp_tex_id: egui::TextureId, vp_size: (u32, u32)) -> (PendingActions, (u32, u32)) {
        let mut act = PendingActions::default();
        let mut new_vp_size = vp_size;
        let now = Instant::now();
        let agent_active = self.is_agent_active();
        let pixels_per_point = ctx.pixels_per_point();

        // --- TOP TOOLBAR ---
        egui::TopBottomPanel::top("esr_toolbar")
            .exact_height(40.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_HEADER)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // Brand badge
                    ui.colored_label(ACCENT_BLUE, egui::RichText::new("ENGINESPEEDR").strong().size(13.0));
                    ui.colored_label(TEXT_MUTED, egui::RichText::new("STUDIO").size(11.0));
                    ui.separator();

                    // Scene selector dropdown
                    let current_label = self
                        .scene_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("scene");
                    egui::ComboBox::from_id_salt("scene_picker")
                        .width(155.0)
                        .selected_text(current_label)
                        .show_ui(ui, |ui| {
                            for (idx, p) in self.scenes.iter().enumerate() {
                                let label = p.file_name().and_then(|s| s.to_str()).unwrap_or("scene");
                                if ui.selectable_label(p == &self.scene_path, label).clicked() {
                                    act.load_scene = Some(idx);
                                }
                            }
                        });

                    if ui.button("Save").on_hover_text("Save current scene to .scene.toml").clicked() {
                        act.save = true;
                    }
                    if ui.button("Reload").on_hover_text("Reload scene from disk").clicked() {
                        act.reload = true;
                    }
                    ui.separator();

                    // Transport controls (Unreal PIE style)
                    let play_color = if self.mode == EditorMode::Playing {
                        ACCENT_GREEN
                    } else {
                        egui::Color32::from_rgb(28, 92, 52)
                    };
                    if ui
                        .add(egui::Button::new(egui::RichText::new("PLAY").strong().color(egui::Color32::WHITE)).fill(play_color))
                        .clicked()
                    {
                        act.play = true;
                    }
                    let pause_color = if self.mode == EditorMode::Paused {
                        ACCENT_AMBER
                    } else {
                        BG_INPUT
                    };
                    if ui
                        .add(egui::Button::new(egui::RichText::new("PAUSE").color(if self.mode == EditorMode::Paused { BG_DEEP } else { TEXT_MAIN })).fill(pause_color))
                        .clicked()
                    {
                        act.pause = true;
                    }
                    if ui.button("+1").on_hover_text("Step 1 fixed physics tick").clicked() {
                        act.step_ticks = 1;
                    }
                    if ui.button("+10").on_hover_text("Step 10 fixed physics ticks").clicked() {
                        act.step_ticks = 10;
                    }
                    let stop_enabled = self.mode != EditorMode::Edit;
                    let stop_fill = if stop_enabled {
                        egui::Color32::from_rgb(138, 36, 36)
                    } else {
                        BG_INPUT
                    };
                    if ui
                        .add_enabled(
                            stop_enabled,
                            egui::Button::new(egui::RichText::new("STOP").strong().color(if stop_enabled { egui::Color32::WHITE } else { TEXT_MUTED })).fill(stop_fill),
                        )
                        .clicked()
                    {
                        act.stop = true;
                    }

                    ui.separator();

                    // Quality preset
                    for (q, label) in [
                        (QualityPreset::Low, "Low"),
                        (QualityPreset::Medium, "Med"),
                        (QualityPreset::High, "High"),
                    ] {
                        let selected = self.quality == q;
                        let resp = ui.selectable_label(selected, label);
                        if resp.clicked() && !selected {
                            act.set_quality = Some(q);
                        }
                    }

                    ui.separator();
                    let mut scale_pct = (self.drs.current_scale() * 100.0).round() as i32;
                    if ui
                        .add(egui::DragValue::new(&mut scale_pct).range(50..=100).speed(1).suffix("%"))
                        .on_hover_text("Internal render resolution scale")
                        .changed()
                    {
                        act.set_scale = Some((scale_pct as f32) / 100.0);
                    }
                    let drs_label = if self.drs.is_enabled() { "DRS:ON" } else { "DRS" };
                    if ui.selectable_label(self.drs.is_enabled(), drs_label).clicked() {
                        act.toggle_drs = true;
                    }

                    // Right-aligned live stats + Agent badge
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let badge_bg = if agent_active {
                            egui::Color32::from_rgba_unmultiplied(245, 158, 11, 45)
                        } else {
                            BG_INPUT
                        };
                        let badge_stroke = if agent_active { ACCENT_AMBER } else { BORDER_SUBTLE };
                        egui::Frame::new()
                            .fill(badge_bg)
                            .stroke(egui::Stroke::new(1.0_f32, badge_stroke))
                            .corner_radius(egui::CornerRadius::same(10))
                            .inner_margin(egui::Margin::symmetric(8, 2))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), egui::Sense::hover());
                                    let dot_color = if agent_active { ACCENT_AMBER } else { ACCENT_GREEN };
                                    ui.painter().circle_filled(dot_rect.center(), 3.2, dot_color);
                                    let lbl = if agent_active {
                                        format!("AGENT LIVE :{}", self.bridge_port)
                                    } else {
                                        format!("AGENT :{}", self.bridge_port)
                                    };
                                    ui.colored_label(
                                        if agent_active { ACCENT_AMBER } else { TEXT_MAIN },
                                        egui::RichText::new(lbl).size(11.0).strong(),
                                    );
                                });
                            });

                        ui.separator();
                        ui.colored_label(
                            TEXT_MUTED,
                            egui::RichText::new(format!(
                                "{:.0} FPS  {:.1}ms  {} draws  {}k tris",
                                self.fps_display,
                                self.frame_ms_ema,
                                self.last_stats.draws,
                                self.last_stats.triangles / 1000
                            ))
                            .monospace()
                            .size(11.0),
                        );
                    });
                });
            });

        // --- BOTTOM PANEL (Console / Scripts / Scenes) ---
        if self.bottom_open {
            egui::TopBottomPanel::bottom("esr_bottom")
                .resizable(true)
                .default_height(168.0)
                .min_height(90.0)
                .max_height(360.0)
                .frame(
                    egui::Frame::new()
                        .fill(BG_PANEL)
                        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .inner_margin(egui::Margin::symmetric(8, 5)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.bottom_tab, BottomTab::Console, "Output & Agent Log");
                        ui.selectable_value(&mut self.bottom_tab, BottomTab::Scripts, "Scripts");
                        ui.selectable_value(&mut self.bottom_tab, BottomTab::Scenes, "Scenes");
                        ui.separator();
                        if self.bottom_tab == BottomTab::Console {
                            ui.selectable_value(&mut self.log_filter, LogFilter::All, "All");
                            ui.selectable_value(&mut self.log_filter, LogFilter::Agent, "Agent");
                            ui.selectable_value(&mut self.log_filter, LogFilter::Engine, "Engine");
                            ui.selectable_value(&mut self.log_filter, LogFilter::Issues, "Warn/Err");
                            if ui.small_button("Clear").clicked() {
                                self.logs.clear();
                            }
                        } else if self.bottom_tab == BottomTab::Scenes {
                            if ui.small_button("Refresh").clicked() {
                                act.refresh_scenes = true;
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Hide").clicked() {
                                self.bottom_open = false;
                            }
                            ui.checkbox(&mut self.auto_reload, "Auto-Reload");
                        });
                    });
                    ui.separator();

                    match self.bottom_tab {
                        BottomTab::Console => {
                            egui::ScrollArea::vertical()
                                .id_salt("console_scroll")
                                .auto_shrink([false, false])
                                .stick_to_bottom(true)
                                .show(ui, |ui| {
                                    for entry in &self.logs {
                                        let show = match self.log_filter {
                                            LogFilter::All => true,
                                            LogFilter::Agent => entry.kind == LogKind::Agent,
                                            LogFilter::Engine => entry.kind == LogKind::Engine,
                                            LogFilter::Issues => matches!(entry.kind, LogKind::Warn | LogKind::Error),
                                        };
                                        if !show {
                                            continue;
                                        }
                                        let (tag, col) = match entry.kind {
                                            LogKind::Engine => ("ENG", TEXT_MUTED),
                                            LogKind::Agent => ("AGT", ACCENT_CYAN),
                                            LogKind::Warn => ("WRN", ACCENT_AMBER),
                                            LogKind::Error => ("ERR", ACCENT_RED),
                                        };
                                        ui.horizontal(|ui| {
                                            ui.colored_label(
                                                TEXT_MUTED,
                                                egui::RichText::new(format!("[{:6.1}s]", entry.elapsed_sec))
                                                    .monospace()
                                                    .size(11.0),
                                            );
                                            ui.colored_label(col, egui::RichText::new(tag).monospace().strong().size(11.0));
                                            let text_col = if entry.kind == LogKind::Error {
                                                ACCENT_RED
                                            } else if entry.kind == LogKind::Agent {
                                                egui::Color32::from_rgb(205, 240, 250)
                                            } else {
                                                TEXT_MAIN
                                            };
                                            ui.colored_label(text_col, egui::RichText::new(&entry.text).monospace().size(11.0));
                                        });
                                    }
                                });
                        }
                        BottomTab::Scripts => {
                            ui.vertical(|ui| {
                                let sp = self
                                    .world
                                    .metadata
                                    .script
                                    .as_deref()
                                    .unwrap_or("(none)");
                                ui.horizontal(|ui| {
                                    ui.label("Active script:");
                                    ui.colored_label(ACCENT_BLUE, egui::RichText::new(sp).monospace());
                                    if ui.button("Reload Script").clicked() {
                                        act.reload_script = true;
                                    }
                                });
                                ui.add_space(4.0);
                                if let Some(err) = &self.scripts.last_error {
                                    ui.colored_label(ACCENT_RED, egui::RichText::new(format!("Script error: {err}")).monospace().size(11.0));
                                } else {
                                    ui.colored_label(ACCENT_GREEN, "No script errors. Hot-reload active.");
                                }
                                ui.add_space(4.0);
                                ui.colored_label(
                                    TEXT_MUTED,
                                    format!(
                                        "Live AI endpoint: http://{}/rpc  |  Total agent calls: {}",
                                        self.bridge_addr, self.agent_cmd_count
                                    ),
                                );
                            });
                        }
                        BottomTab::Scenes => {
                            ui.horizontal_wrapped(|ui| {
                                for (idx, p) in self.scenes.iter().enumerate() {
                                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("scene");
                                    let active = p == &self.scene_path;
                                    let fill = if active {
                                        egui::Color32::from_rgb(38, 68, 118)
                                    } else {
                                        BG_INPUT
                                    };
                                    if ui
                                        .add(
                                            egui::Button::new(egui::RichText::new(name).color(TEXT_MAIN))
                                                .fill(fill)
                                                .min_size(egui::vec2(160.0, 42.0)),
                                        )
                                        .clicked()
                                    {
                                        act.load_scene = Some(idx);
                                    }
                                }
                            });
                        }
                    }
                });
        } else {
            egui::TopBottomPanel::bottom("esr_bottom_collapsed")
                .exact_height(24.0)
                .frame(egui::Frame::new().fill(BG_HEADER).inner_margin(egui::Margin::symmetric(8, 2)))
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        if ui.small_button("Show Output Log").clicked() {
                            self.bottom_open = true;
                        }
                        ui.colored_label(TEXT_MUTED, format!("Agent calls: {} | Mode: {}", self.agent_cmd_count, self.mode.label()));
                    });
                });
        }

        // --- LEFT PANEL: OUTLINER ---
        egui::SidePanel::left("esr_outliner")
            .resizable(true)
            .default_width(235.0)
            .min_width(175.0)
            .max_width(380.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.colored_label(TEXT_MAIN, egui::RichText::new("OUTLINER").strong().size(12.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.menu_button("+ Spawn", |ui| {
                            if ui.button("Box (Dynamic)").clicked() {
                                act.spawn_kind = Some("box");
                                ui.close_menu();
                            }
                            if ui.button("Sphere (Dynamic)").clicked() {
                                act.spawn_kind = Some("sphere");
                                ui.close_menu();
                            }
                            if ui.button("Cylinder (Dynamic)").clicked() {
                                act.spawn_kind = Some("cylinder");
                                ui.close_menu();
                            }
                            if ui.button("Point Light").clicked() {
                                act.spawn_kind = Some("light");
                                ui.close_menu();
                            }
                        });
                    });
                });
                ui.add(
                    egui::TextEdit::singleline(&mut self.outliner_search)
                        .hint_text("Filter entities...")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(3.0);

                // Collect sorted rows
                let query_l = self.outliner_search.trim().to_ascii_lowercase();
                let mut rows: Vec<(String, &'static str, egui::Color32, Option<&'static str>)> = Vec::new();
                {
                    let mut q = self
                        .world
                        .ecs
                        .query::<(&Name, Option<&MeshShape>, Option<&PointLight>, Option<&RigidBody>)>();
                    for (name, mesh, pl, rb) in q.iter(&self.world.ecs) {
                        if !query_l.is_empty() && !name.0.to_ascii_lowercase().contains(&query_l) {
                            continue;
                        }
                        let (kind_tag, dot_col) = if pl.is_some() {
                            ("LGT", ACCENT_AMBER)
                        } else if let Some(b) = rb {
                            match b.body_type {
                                BodyType::Dynamic => ("DYN", ACCENT_GREEN),
                                BodyType::Kinematic => ("KIN", ACCENT_CYAN),
                                BodyType::Static => ("STC", egui::Color32::from_rgb(130, 145, 168)),
                            }
                        } else if mesh.is_some() {
                            ("MSH", ACCENT_BLUE)
                        } else {
                            ("OBJ", TEXT_MUTED)
                        };
                        let badge = if pl.is_some() {
                            Some("LGT")
                        } else {
                            rb.map(|b| match b.body_type {
                                BodyType::Dynamic => "DYN",
                                BodyType::Kinematic => "KIN",
                                BodyType::Static => "",
                            })
                            .filter(|s| !s.is_empty())
                        };
                        let _ = kind_tag;
                        rows.push((name.0.clone(), kind_tag, dot_col, badge));
                    }
                }
                rows.sort_by(|a, b| a.0.cmp(&b.0));

                ui.colored_label(TEXT_MUTED, egui::RichText::new(format!("{} entities", rows.len())).size(10.5));
                ui.separator();

                let list_h = (ui.available_height() - 32.0).max(60.0);
                egui::ScrollArea::vertical()
                    .id_salt("outliner_list")
                    .max_height(list_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for (name, _k, dot_col, badge) in rows {
                            let is_sel = self.selected.as_deref() == Some(name.as_str());
                            let is_agent_hot = self
                                .agent_highlights
                                .get(&name)
                                .map(|t| now.duration_since(*t).as_secs_f32() < AGENT_HIGHLIGHT_SECS)
                                .unwrap_or(false);
                            let bg = if is_sel {
                                egui::Color32::from_rgba_unmultiplied(59, 130, 246, 85)
                            } else if is_agent_hot {
                                egui::Color32::from_rgba_unmultiplied(245, 158, 11, 40)
                            } else {
                                egui::Color32::TRANSPARENT
                            };
                            let (rect, resp) = ui.allocate_exact_size(
                                egui::vec2(ui.available_width(), 22.0),
                                egui::Sense::click(),
                            );
                            if bg != egui::Color32::TRANSPARENT || resp.hovered() {
                                let fill = if bg != egui::Color32::TRANSPARENT {
                                    bg
                                } else {
                                    BG_INPUT
                                };
                                ui.painter().rect_filled(rect, 3.0, fill);
                            }
                            if is_agent_hot {
                                ui.painter().rect_filled(
                                    egui::Rect::from_min_size(rect.min, egui::vec2(3.0, rect.height())),
                                    1.0,
                                    ACCENT_AMBER,
                                );
                            }
                            ui.painter().circle_filled(
                                egui::pos2(rect.min.x + 10.0, rect.center().y),
                                3.4,
                                dot_col,
                            );
                            ui.painter().text(
                                egui::pos2(rect.min.x + 20.0, rect.center().y),
                                egui::Align2::LEFT_CENTER,
                                &name,
                                egui::FontId::proportional(12.0),
                                if is_sel { egui::Color32::WHITE } else { TEXT_MAIN },
                            );
                            if let Some(b) = badge {
                                ui.painter().text(
                                    egui::pos2(rect.max.x - 6.0, rect.center().y),
                                    egui::Align2::RIGHT_CENTER,
                                    b,
                                    egui::FontId::monospace(9.5),
                                    dot_col,
                                );
                            }
                            if resp.clicked() {
                                self.selected = Some(name.clone());
                                self.inspector_tab = InspectorTab::Entity;
                            }
                            if resp.double_clicked() {
                                self.selected = Some(name);
                                act.focus_selected = true;
                            }
                        }
                    });

                ui.separator();
                ui.horizontal(|ui| {
                    let has_sel = self.selected.is_some();
                    if ui.add_enabled(has_sel, egui::Button::new("Focus")).clicked() {
                        act.focus_selected = true;
                    }
                    if ui.add_enabled(has_sel, egui::Button::new("Dup")).clicked() {
                        act.duplicate_selected = true;
                    }
                    if ui
                        .add_enabled(
                            has_sel,
                            egui::Button::new(egui::RichText::new("Del").color(if has_sel { ACCENT_RED } else { TEXT_MUTED })),
                        )
                        .clicked()
                    {
                        act.delete_selected = true;
                    }
                });
            });

        // --- RIGHT PANEL: DETAILS / INSPECTOR ---
        egui::SidePanel::right("esr_details")
            .resizable(true)
            .default_width(292.0)
            .min_width(220.0)
            .max_width(440.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.colored_label(TEXT_MAIN, egui::RichText::new("DETAILS").strong().size(12.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.selectable_value(&mut self.inspector_tab, InspectorTab::World, "World");
                        ui.selectable_value(&mut self.inspector_tab, InspectorTab::Entity, "Entity");
                    });
                });
                ui.separator();

                egui::ScrollArea::vertical()
                    .id_salt("details_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.inspector_tab {
                        InspectorTab::Entity => {
                            let Some(sel_name) = self.selected.clone() else {
                                ui.add_space(16.0);
                                ui.colored_label(TEXT_MUTED, "Select an entity in the Outliner to inspect and edit it live.");
                                ui.add_space(8.0);
                                ui.colored_label(TEXT_MUTED, "Or switch to World tab to adjust Sun, Sky, Fog, and Exposure.");
                                return;
                            };
                            let Some(entity) = self.world.find_entity(&sel_name) else {
                                self.selected = None;
                                return;
                            };

                            ui.horizontal(|ui| {
                                ui.colored_label(ACCENT_BLUE, egui::RichText::new(&sel_name).strong().size(14.0));
                            });
                            if self.tags_entity.as_deref() != Some(sel_name.as_str()) {
                                self.tags_buffer = self
                                    .world
                                    .ecs
                                    .get::<Tags>(entity)
                                    .map(|t| t.0.join(", "))
                                    .unwrap_or_default();
                                self.tags_entity = Some(sel_name.clone());
                            }
                            ui.horizontal(|ui| {
                                ui.label("Tags");
                                if ui.text_edit_singleline(&mut self.tags_buffer).changed() {
                                    let parsed: Vec<String> = self
                                        .tags_buffer
                                        .split(',')
                                        .map(|s| s.trim().to_string())
                                        .filter(|s| !s.is_empty())
                                        .collect();
                                    if let Some(mut tags) = self.world.ecs.get_mut::<Tags>(entity) {
                                        tags.0 = parsed;
                                    }
                                }
                            });
                            ui.add_space(4.0);

                            // Transform
                            egui::CollapsingHeader::new(egui::RichText::new("Transform").strong())
                                .default_open(true)
                                .show(ui, |ui| {
                                    if let Some(mut tf) = self.world.ecs.get_mut::<Transform>(entity) {
                                        let mut changed = false;
                                        changed |= drag_vec3(ui, "Pos", &mut tf.position, 0.05, None);
                                        let mut euler = tf.to_euler_deg();
                                        if drag_arr3(ui, "Rot", &mut euler, 0.5, None) {
                                            tf.rotation = Quat::from_euler(
                                                glam::EulerRot::YXZ,
                                                euler[1].to_radians(),
                                                euler[0].to_radians(),
                                                euler[2].to_radians(),
                                            );
                                            changed = true;
                                        }
                                        changed |= drag_vec3(ui, "Scale", &mut tf.scale, 0.02, Some(0.01));
                                        if changed {
                                            act.physics_sync = true;
                                        }
                                    }
                                });

                            // Material
                            let has_mat = self.world.ecs.get::<Material>(entity).is_some();
                            if has_mat {
                                egui::CollapsingHeader::new(egui::RichText::new("Material").strong())
                                    .default_open(true)
                                    .show(ui, |ui| {
                                        if let Some(mut mat) = self.world.ecs.get_mut::<Material>(entity) {
                                            ui.horizontal(|ui| {
                                                ui.label("Base Color");
                                                ui.color_edit_button_rgb(&mut mat.color);
                                            });
                                            ui.add(egui::Slider::new(&mut mat.roughness, 0.04..=1.0).text("Roughness"));
                                            ui.add(egui::Slider::new(&mut mat.metallic, 0.0..=1.0).text("Metallic"));
                                            ui.horizontal(|ui| {
                                                ui.label("Emissive");
                                                ui.color_edit_button_rgb(&mut mat.emissive);
                                                ui.add(egui::DragValue::new(&mut mat.emissive_strength).range(0.0..=40.0).speed(0.1).prefix("x"));
                                            });
                                            ui.checkbox(&mut mat.checker, "Checker pattern");
                                            if mat.checker {
                                                ui.horizontal(|ui| {
                                                    ui.label("Checker");
                                                    ui.color_edit_button_rgb(&mut mat.checker_color);
                                                    ui.add(egui::DragValue::new(&mut mat.checker_scale).range(0.05..=20.0).speed(0.05));
                                                });
                                            }
                                        }
                                    });
                            }

                            // Point Light
                            if self.world.ecs.get::<PointLight>(entity).is_some() {
                                egui::CollapsingHeader::new(egui::RichText::new("Point Light").strong())
                                    .default_open(true)
                                    .show(ui, |ui| {
                                        if let Some(mut pl) = self.world.ecs.get_mut::<PointLight>(entity) {
                                            ui.horizontal(|ui| {
                                                ui.label("Color");
                                                ui.color_edit_button_rgb(&mut pl.color);
                                            });
                                            ui.add(egui::Slider::new(&mut pl.intensity, 0.0..=60.0).text("Intensity"));
                                            ui.add(egui::Slider::new(&mut pl.range, 0.5..=60.0).text("Range"));
                                            let mut is_spot = pl.spot_dir.is_some();
                                            if ui.checkbox(&mut is_spot, "Spotlight cone").changed() {
                                                if is_spot {
                                                    pl.spot_dir = Some([0.0, -1.0, 0.0]);
                                                    pl.inner_cone_deg = Some(20.0);
                                                    pl.outer_cone_deg = Some(35.0);
                                                } else {
                                                    pl.spot_dir = None;
                                                }
                                            }
                                            if let Some(dir) = &mut pl.spot_dir {
                                                drag_arr3(ui, "Dir", dir, 0.02, None);
                                            }
                                        }
                                    });
                            }

                            // RigidBody / Physics
                            if let Some(rb) = self.world.ecs.get::<RigidBody>(entity).cloned() {
                                egui::CollapsingHeader::new(egui::RichText::new("Physics").strong())
                                    .default_open(true)
                                    .show(ui, |ui| {
                                        ui.label(format!("Body: {:?}", rb.body_type));
                                        ui.label(format!(
                                            "Vel: ({:.2}, {:.2}, {:.2})",
                                            rb.linear_velocity[0], rb.linear_velocity[1], rb.linear_velocity[2]
                                        ));
                                        if let Some(mut rbm) = self.world.ecs.get_mut::<RigidBody>(entity) {
                                            if ui.add(egui::DragValue::new(&mut rbm.mass).range(0.05..=500.0).speed(0.1).prefix("Mass: ")).changed() {
                                                act.physics_sync = true;
                                            }
                                            if ui.add(egui::Slider::new(&mut rbm.restitution, 0.0..=1.2).text("Bounce")).changed() {
                                                act.physics_sync = true;
                                            }
                                            if ui.add(egui::Slider::new(&mut rbm.friction, 0.0..=2.0).text("Friction")).changed() {
                                                act.physics_sync = true;
                                            }
                                        }
                                        if rb.body_type == BodyType::Dynamic && ui.button("Jump Impulse (+Y)").clicked() {
                                            if self.mode == EditorMode::Edit {
                                                act.play = true;
                                            }
                                            let _ = self.physics.apply_impulse(entity, [0.0, 6.0 * rb.mass.max(0.5), 0.0]);
                                        }
                                    });
                            }
                        }
                        InspectorTab::World => {
                            egui::CollapsingHeader::new(egui::RichText::new("Sun & Directional Light").strong())
                                .default_open(true)
                                .show(ui, |ui| {
                                    drag_arr3(ui, "Dir", &mut self.world.light.direction, 0.02, None);
                                    ui.horizontal(|ui| {
                                        ui.label("Color");
                                        ui.color_edit_button_rgb(&mut self.world.light.color);
                                    });
                                    ui.add(egui::Slider::new(&mut self.world.light.intensity, 0.0..=16.0).text("Intensity"));
                                    ui.horizontal(|ui| {
                                        ui.label("Amb Sky");
                                        ui.color_edit_button_rgb(&mut self.world.light.ambient_sky);
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("Amb Gnd");
                                        ui.color_edit_button_rgb(&mut self.world.light.ambient_ground);
                                    });
                                    ui.add(egui::Slider::new(&mut self.world.light.ambient_intensity, 0.0..=2.0).text("Ambient"));
                                });

                            egui::CollapsingHeader::new(egui::RichText::new("Sky, Fog & Post").strong())
                                .default_open(true)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label("Sky Zenith");
                                        ui.color_edit_button_rgb(&mut self.world.environment.sky_zenith);
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("Sky Horizon");
                                        ui.color_edit_button_rgb(&mut self.world.environment.sky_horizon);
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("Fog Color");
                                        ui.color_edit_button_rgb(&mut self.world.environment.fog_color);
                                    });
                                    ui.add(egui::Slider::new(&mut self.world.environment.fog_density, 0.0..=0.08).text("Fog"));
                                    ui.add(egui::Slider::new(&mut self.world.environment.exposure, 0.2..=4.0).text("Exposure"));
                                    ui.add(egui::Slider::new(&mut self.world.environment.bloom_strength, 0.0..=1.5).text("Bloom"));
                                    ui.add(egui::Slider::new(&mut self.world.environment.bloom_threshold, 0.2..=4.0).text("Threshold"));
                                });

                            egui::CollapsingHeader::new(egui::RichText::new("Camera").strong())
                                .default_open(true)
                                .show(ui, |ui| {
                                    if drag_arr3(ui, "Pos", &mut self.world.camera.position, 0.1, None) {
                                        let (pos, yaw, pitch) = camera_angles_from_world(&self.world);
                                        self.cam_pos = pos;
                                        self.yaw = yaw;
                                        self.pitch = pitch;
                                    }
                                    ui.add(egui::Slider::new(&mut self.world.camera.fov_deg, 20.0..=110.0).text("FOV"));
                                });

                            egui::CollapsingHeader::new(egui::RichText::new("Engine Hardware").strong())
                                .default_open(false)
                                .show(ui, |ui| {
                                    if let Some(gpu) = &self.gpu {
                                        ui.label(format!("GPU: {}", gpu.renderer.adapter_name));
                                        ui.label(format!("Backend: {}", gpu.renderer.backend_name));
                                        ui.label(format!("Viewport: {}x{}", gpu.viewport.width, gpu.viewport.height));
                                        ui.label(format!("Culled: {}", self.last_stats.culled));
                                        ui.label(format!("Draw calls: {}", self.last_stats.draw_calls));
                                        ui.label(format!("Mesh cache: {} KB", self.last_stats.mesh_cache_bytes / 1024));
                                    }
                                });
                        }
                    });
            });

        // --- CENTER PANEL: LIVE 3D VIEWPORT ---
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_DEEP).inner_margin(egui::Margin::same(2)))
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let pw = ((avail.x * pixels_per_point).round() as u32).max(64);
                let ph = ((avail.y * pixels_per_point).round() as u32).max(64);
                new_vp_size = (pw, ph);

                let img = egui::Image::new(egui::load::SizedTexture::new(vp_tex_id, avail))
                    .sense(egui::Sense::click_and_drag());
                let resp = ui.add(img);
                self.viewport_hovered = resp.hovered();
                if resp.clicked() {
                    self.viewport_focused = true;
                }

                // Overlay badges inside viewport
                let rect = resp.rect;
                let badge_pos = rect.min + egui::vec2(10.0, 10.0);
                let mode_color = self.mode.color();
                let painter = ui.painter_at(rect);

                // Top-left mode pill
                let mode_text = if self.cursor_captured {
                    format!("{}  |  Look:ON (Tab/Esc unlock)", self.mode.label())
                } else if self.mode == EditorMode::Playing {
                    format!("{}  |  Click viewport to look • WASD", self.mode.label())
                } else {
                    format!("{}  |  Drag to look • WASD to fly", self.mode.label())
                };
                let pill_w = (mode_text.len() as f32 * 6.5 + 30.0).clamp(180.0, 320.0);
                let pill_rect = egui::Rect::from_min_size(badge_pos, egui::vec2(pill_w, 22.0));
                painter.rect_filled(
                    pill_rect,
                    4.0,
                    egui::Color32::from_rgba_unmultiplied(12, 14, 18, 195),
                );
                painter.rect_stroke(
                    pill_rect,
                    4.0,
                    egui::Stroke::new(1.0_f32, mode_color),
                    egui::StrokeKind::Inside,
                );
                painter.circle_filled(pill_rect.min + egui::vec2(10.0, 11.0), 3.5, mode_color);
                painter.text(
                    pill_rect.min + egui::vec2(20.0, 11.0),
                    egui::Align2::LEFT_CENTER,
                    mode_text,
                    egui::FontId::monospace(10.5),
                    TEXT_MAIN,
                );

                // Top-right pulsing agent activity pill
                if agent_active {
                    let ag_text = format!("AGENT: {}", self.agent_last_method);
                    let w = (ag_text.len() as f32 * 6.8 + 28.0).clamp(130.0, 320.0);
                    let ag_rect = egui::Rect::from_min_size(
                        egui::pos2(rect.max.x - w - 10.0, rect.min.y + 10.0),
                        egui::vec2(w, 22.0),
                    );
                    painter.rect_filled(
                        ag_rect,
                        4.0,
                        egui::Color32::from_rgba_unmultiplied(40, 28, 8, 220),
                    );
                    painter.rect_stroke(
                        ag_rect,
                        4.0,
                        egui::Stroke::new(1.0_f32, ACCENT_AMBER),
                        egui::StrokeKind::Inside,
                    );
                    painter.circle_filled(ag_rect.min + egui::vec2(10.0, 11.0), 3.5, ACCENT_AMBER);
                    painter.text(
                        ag_rect.min + egui::vec2(20.0, 11.0),
                        egui::Align2::LEFT_CENTER,
                        ag_text,
                        egui::FontId::monospace(10.5),
                        ACCENT_AMBER,
                    );
                }

                // Bottom-left compact camera readout
                let info = format!(
                    "Cam ({:.1}, {:.1}, {:.1}) | {}x{} | Tick {} | Q:{}",
                    self.cam_pos.x,
                    self.cam_pos.y,
                    self.cam_pos.z,
                    vp_size.0,
                    vp_size.1,
                    self.world.tick,
                    self.quality.label()
                );
                let info_rect = egui::Rect::from_min_size(
                    egui::pos2(rect.min.x + 10.0, rect.max.y - 28.0),
                    egui::vec2((info.len() as f32 * 6.3 + 14.0).min(rect.width() - 20.0), 20.0),
                );
                painter.rect_filled(
                    info_rect,
                    3.0,
                    egui::Color32::from_rgba_unmultiplied(12, 14, 18, 210),
                );
                painter.text(
                    info_rect.min + egui::vec2(7.0, 10.0),
                    egui::Align2::LEFT_CENTER,
                    info,
                    egui::FontId::monospace(10.0),
                    TEXT_MUTED,
                );
            });

        (act, new_vp_size)
    }

    fn render_frame(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;

        // 1. Drain any incoming AI agent RPC commands immediately
        self.process_rpc_queue();

        // 2. Check file hot-reload (scene TOML + Rhai script)
        if self.auto_reload && now - self.hot_reload_check > Duration::from_millis(350) {
            self.hot_reload_check = now;
            if self.scripts.check_hot_reload() {
                self.log(LogKind::Engine, "Script hot-reloaded from disk");
            }
            if let Ok(meta) = std::fs::metadata(&self.scene_path) {
                if let Ok(mtime) = meta.modified() {
                    if self.scene_mtime != Some(mtime) {
                        self.log(LogKind::Engine, "Detected .scene.toml change — reloading live");
                        self.reload_scene();
                    }
                }
            }
            // Prune expired agent highlights
            self.agent_highlights
                .retain(|_, t| now.duration_since(*t).as_secs_f32() < AGENT_HIGHLIGHT_SECS);
        }

        // 3. Free-fly camera update (when RMB held)
        self.update_fly_camera(dt);

        // 4. Simulation step when PLAYING
        if self.mode == EditorMode::Playing {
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
        }

        // 5. Render 3D viewport + egui editor shell
        let render_start = Instant::now();
        let (pending, resize_vp) = if let Some(gpu) = self.gpu.as_mut() {
            if gpu.config.width == 0 || gpu.config.height == 0 || gpu.window.is_minimized().unwrap_or(false) {
                return;
            }
            // Ensure renderer & viewport match last desired panel size
            let (dw, dh) = self.desired_vp_size;
            if dw != gpu.viewport.width || dh != gpu.viewport.height {
                gpu.viewport.resize(&gpu.device, &mut gpu.egui_renderer, dw, dh);
                gpu.renderer.resize(&gpu.device, dw, dh);
            }

            // Render 3D scene into offscreen viewport texture
            self.last_stats = gpu.renderer.render_to_view(
                &gpu.device,
                &gpu.queue,
                &gpu.viewport.view,
                &mut self.world,
            );

            // Build egui UI
            let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
            let egui_ctx = gpu.egui_ctx.clone();
            let tex_id = gpu.viewport.tex_id;
            let cur_vp = (gpu.viewport.width, gpu.viewport.height);

            // Temporarily extract gpu to avoid overlapping &mut borrows in draw_ui
            let full_output = {
                let mut ui_act = PendingActions::default();
                let mut ui_vp = cur_vp;
                let out = egui_ctx.run(raw_input, |ctx| {
                    let (a, v) = self.draw_ui(ctx, tex_id, cur_vp);
                    ui_act = a;
                    ui_vp = v;
                });
                (out, ui_act, ui_vp)
            };

            let (output, act, new_vp) = full_output;

            // Present egui frame onto swapchain
            let gpu = self.gpu.as_mut().unwrap();
            gpu.egui_state
                .handle_platform_output(&gpu.window, output.platform_output);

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
            let surface_view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());

            let paint_jobs = gpu.egui_ctx.tessellate(output.shapes, output.pixels_per_point);
            for (id, delta) in &output.textures_delta.set {
                gpu.egui_renderer
                    .update_texture(&gpu.device, &gpu.queue, *id, delta);
            }

            let screen_desc = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [gpu.config.width, gpu.config.height],
                pixels_per_point: output.pixels_per_point,
            };

            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("esr_editor_egui_enc"),
                });
            let user_cmds = gpu.egui_renderer.update_buffers(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &paint_jobs,
                &screen_desc,
            );
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("esr_editor_egui_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.055,
                                g: 0.063,
                                b: 0.078,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });
                let mut pass = pass.forget_lifetime();
                gpu.egui_renderer.render(&mut pass, &paint_jobs, &screen_desc);
            }
            gpu.queue
                .submit(user_cmds.into_iter().chain(std::iter::once(encoder.finish())));
            frame.present();

            for id in &output.textures_delta.free {
                gpu.egui_renderer.free_texture(id);
            }
            (Some(act), Some(new_vp))
        } else {
            (None, None)
        };

        if let Some(vp) = resize_vp {
            self.desired_vp_size = vp;
        }
        if let Some(act) = pending {
            self.apply_actions(act);
        }

        let frame_ms = render_start.elapsed().as_secs_f32() * 1000.0;
        self.frame_ms_ema = self.frame_ms_ema * 0.85 + frame_ms * 0.15;
        if let Some(next_scale) = self.drs.update(frame_ms) {
            if let Some(gpu) = &mut self.gpu {
                gpu.renderer.set_render_scale(&gpu.device, next_scale);
            }
        }
        self.fps_frames += 1;
        if now - self.fps_timer >= Duration::from_millis(450) {
            self.fps_display = self.fps_frames as f32 / (now - self.fps_timer).as_secs_f32();
            self.fps_frames = 0;
            self.fps_timer = now;
        }
    }
}

fn drag_vec3(ui: &mut egui::Ui, label: &str, v: &mut Vec3, speed: f32, min_val: Option<f32>) -> bool {
    let mut arr = [v.x, v.y, v.z];
    let changed = drag_arr3(ui, label, &mut arr, speed, min_val);
    if changed {
        *v = Vec3::from_array(arr);
    }
    changed
}

fn drag_arr3(ui: &mut egui::Ui, label: &str, a: &mut [f32; 3], speed: f32, min_val: Option<f32>) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(38.0, 18.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.colored_label(TEXT_MUTED, egui::RichText::new(label).size(11.0));
            },
        );
        for (i, (axis, col)) in [
            ("X", egui::Color32::from_rgb(239, 108, 108)),
            ("Y", egui::Color32::from_rgb(108, 219, 138)),
            ("Z", egui::Color32::from_rgb(108, 168, 246)),
        ]
        .iter()
        .enumerate()
        {
            ui.colored_label(*col, egui::RichText::new(*axis).strong().size(10.5));
            let mut dv = egui::DragValue::new(&mut a[i]).speed(speed).max_decimals(2);
            if let Some(m) = min_val {
                dv = dv.range(m..=1000.0);
            }
            changed |= ui.add(dv).changed();
        }
    });
    changed
}

impl ApplicationHandler<EditorEvent> for EditorApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(format!("EngineSpeedR Studio — {}", self.world.metadata.name))
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 860.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create editor window"));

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
        self.log(
            LogKind::Engine,
            format!(
                "GPU: {} ({:?}) | Quality: {}",
                adapter_info.name,
                adapter_info.backend,
                self.quality.label()
            ),
        );

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("esr_editor_device"),
                required_features: adapter.features() & wgpu::Features::RG11B10UFLOAT_RENDERABLE,
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))
        .expect("GPU device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);

        let egui_ctx = egui::Context::default();
        apply_editor_theme(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let mut egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);
        let viewport = GpuViewport::new(&device, &mut egui_renderer, 900, 560);
        let mut renderer = Renderer::new(
            &device,
            &queue,
            &adapter_info,
            VIEWPORT_FORMAT,
            viewport.width,
            viewport.height,
            self.quality,
        );
        renderer.set_render_scale(&device, self.drs.current_scale());

        self.desired_vp_size = (viewport.width, viewport.height);
        self.gpu = Some(GpuState {
            window,
            surface,
            config,
            device,
            queue,
            renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
            viewport,
        });
        self.last_frame = Instant::now();
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: EditorEvent) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let mut consumed = false;
        let skip_egui_pointer = self.cursor_captured
            && matches!(
                event,
                WindowEvent::MouseInput { .. } | WindowEvent::CursorMoved { .. }
            );
        if !skip_egui_pointer {
            if let Some(gpu) = &mut self.gpu {
                let resp = gpu.egui_state.on_window_event(&gpu.window, &event);
                consumed = resp.consumed;
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = &mut self.gpu {
                    if new_size.width > 0 && new_size.height > 0 {
                        gpu.config.width = new_size.width;
                        gpu.config.height = new_size.height;
                        gpu.surface.configure(&gpu.device, &gpu.config);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                if button == MouseButton::Right {
                    if pressed && (self.viewport_hovered || self.cursor_captured) {
                        self.rmb_down = true;
                        self.viewport_focused = true;
                    } else if !pressed {
                        self.rmb_down = false;
                    }
                } else if button == MouseButton::Left {
                    if pressed && self.viewport_hovered && !self.cursor_captured {
                        self.viewport_focused = true;
                        if self.mode == EditorMode::Playing {
                            self.set_cursor_capture(true);
                        } else {
                            self.lmb_down = true;
                        }
                    } else if !pressed {
                        self.lmb_down = false;
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.viewport_hovered && !consumed {
                    let scroll = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.02,
                    };
                    let forward = Vec3::new(
                        self.pitch.cos() * self.yaw.cos(),
                        self.pitch.sin(),
                        self.pitch.cos() * self.yaw.sin(),
                    )
                    .normalize_or(Vec3::NEG_Z);
                    self.cam_pos += forward * scroll * 0.9;
                    self.sync_camera_to_world();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    let text_focused = self
                        .gpu
                        .as_ref()
                        .map(|g| g.egui_ctx.wants_keyboard_input())
                        .unwrap_or(false);
                    if pressed {
                        self.keys.insert(code);
                    } else {
                        self.keys.remove(&code);
                    }
                    if !text_focused && self.mode == EditorMode::Playing && (self.viewport_focused || self.viewport_hovered) {
                        if let Some(k) = game_key_name(code) {
                            self.world.input.set_key(k, pressed);
                        }
                    }
                    if pressed && !text_focused {
                        if code == KeyCode::F5 {
                            self.reload_scene();
                        } else if code == KeyCode::KeyS
                            && (self.keys.contains(&KeyCode::ControlLeft)
                                || self.keys.contains(&KeyCode::ControlRight))
                        {
                            if let Err(e) = self.save_scene() {
                                self.log(LogKind::Error, format!("Save failed: {e}"));
                            }
                        } else if code == KeyCode::KeyF && !self.rmb_down {
                            if let Some(n) = self.selected.clone() {
                                self.focus_entity(&n);
                            }
                        } else if code == KeyCode::Tab && self.mode == EditorMode::Playing {
                            self.set_cursor_capture(!self.cursor_captured);
                        } else if code == KeyCode::Escape {
                            if self.cursor_captured {
                                self.set_cursor_capture(false);
                            }
                            self.rmb_down = false;
                            self.lmb_down = false;
                        }
                    }
                }
            }
            WindowEvent::Focused(false) => {
                self.rmb_down = false;
                self.lmb_down = false;
                if self.cursor_captured {
                    self.set_cursor_capture(false);
                }
                self.keys.clear();
            }
            WindowEvent::RedrawRequested => {
                self.render_frame(event_loop);
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: winit::event::DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.cursor_captured || self.rmb_down || self.lmb_down {
                let sens = if self.cursor_captured { 0.0028 } else { 0.0038 };
                self.yaw += (dx as f32) * sens;
                self.pitch = (self.pitch - (dy as f32) * sens).clamp(-1.45, 1.45);
                self.sync_camera_to_world();
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            let active = self.mode == EditorMode::Playing || self.is_agent_active() || self.cursor_captured || self.rmb_down || self.lmb_down || !self.keys.is_empty();
            let interval = if gpu.window.is_minimized().unwrap_or(false) {
                Duration::from_millis(120)
            } else if active {
                Duration::from_millis(8)
            } else {
                Duration::from_millis(24)
            };
            event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + interval));
            gpu.window.request_redraw();
        }
    }
}

pub fn run_editor(
    scene_path: PathBuf,
    quality_override: Option<QualityPreset>,
    initial_scale: f32,
    port: u16,
    target_fps: u32,
) -> Result<()> {
    let event_loop = EventLoop::<EditorEvent>::with_user_event()
        .build()
        .context("Failed to create editor event loop")?;
    let proxy = event_loop.create_proxy();
    let mut app = EditorApp::new(scene_path, quality_override, initial_scale, port, target_fps, proxy)?;
    event_loop.run_app(&mut app).context("Editor event loop error")?;
    Ok(())
}
