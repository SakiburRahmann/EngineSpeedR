mod editor;
mod rpc;
mod window;

use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use esr_core::{EngineWorld, PlaytestScript, QualityPreset, SceneFile};
use esr_physics::PhysicsWorld;
use esr_render::HeadlessContext;
use esr_script::ScriptRuntime;
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "speedr",
    version,
    about = "EngineSpeedR v0.2 — lightweight, low-end-first, AI-native 3D game engine in Rust"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Launch EngineSpeedR Studio — live Unreal-style native desktop editor + real-time AI agent bridge
    Editor {
        scene: PathBuf,
        #[arg(long)]
        quality: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(long, default_value_t = 7878)]
        port: u16,
        #[arg(long, default_value_t = 0)]
        target_fps: u32,
    },
    /// Launch live 3D window (WASD+Space+E gameplay, F5/R reload, 1/2/3 quality, M mute)
    Run {
        scene: PathBuf,
        #[arg(long)]
        quality: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(long, default_value_t = 0)]
        target_fps: u32,
    },
    /// Validate a scene TOML file and emit a JSON report
    Validate { scene: PathBuf },
    /// Inspect world state (entities, lights, particles, HUD, vars, deterministic hash)
    Inspect {
        scene: PathBuf,
        #[arg(long, default_value_t = 0)]
        ticks: u64,
    },
    /// Deterministically step simulation (+ Rhai script) headless
    Step {
        scene: PathBuf,
        #[arg(long, default_value_t = 60)]
        ticks: u64,
        #[arg(long)]
        save: Option<PathBuf>,
    },
    /// Run a scripted automated headless playtest (JSON input timeline) + optional screenshot
    Playtest {
        scene: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(short, long)]
        screenshot: Option<PathBuf>,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long)]
        quality: Option<String>,
    },
    /// Cast a physics ray and report hit entity, distance, point, and normal
    Raycast {
        scene: PathBuf,
        #[arg(long, allow_hyphen_values = true, default_value = "0,10,0")]
        origin: String,
        #[arg(long, allow_hyphen_values = true, default_value = "0,-1,0")]
        dir: String,
        #[arg(long, default_value_t = 100.0)]
        max_dist: f32,
        #[arg(long, default_value_t = 0)]
        ticks: u64,
    },
    /// Render a headless offscreen PNG screenshot (PBR, PCF shadows, point lights, bloom, particles, HUD)
    Screenshot {
        scene: PathBuf,
        #[arg(short, long, default_value = "shot.png")]
        output: PathBuf,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = 0)]
        ticks: u64,
        #[arg(long)]
        quality: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(long, allow_hyphen_values = true)]
        cam_pos: Option<String>,
        #[arg(long, allow_hyphen_values = true)]
        cam_target: Option<String>,
    },
    /// Benchmark real steady-state GPU FPS and frame times (warm pipelines, zero readback)
    Bench {
        scene: PathBuf,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = 15)]
        warmup: u32,
        #[arg(long, default_value_t = 90)]
        frames: u32,
        #[arg(long, default_value_t = 0)]
        ticks: u64,
        #[arg(long)]
        quality: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(long, default_value_t = false)]
        chaos: bool,
        #[arg(long, default_value_t = false)]
        no_lod: bool,
    },
    /// Start built-in native JSON-RPC 2.0 server over stdio for AI agents
    Serve { scene: PathBuf },
}

fn parse_vec3(s: &str) -> Result<[f32; 3]> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| anyhow!("Invalid vec3 '{s}' (expected x,y,z)"))?;
    if parts.len() != 3 {
        return Err(anyhow!("Expected 3 comma-separated floats in '{s}'"));
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Editor {
            scene,
            quality,
            scale,
            port,
            target_fps,
        } => {
            let q = quality.as_deref().map(QualityPreset::parse).transpose()?;
            editor::run_editor(scene, q, scale, port, target_fps)?;
        }
        Command::Run {
            scene,
            quality,
            scale,
            target_fps,
        } => {
            let q = quality.as_deref().map(QualityPreset::parse).transpose()?;
            window::run_window(scene, q, scale, target_fps)?;
        }
        Command::Validate { scene } => {
            let sf = SceneFile::load(&scene)?;
            let report = sf.validate();
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.valid {
                std::process::exit(1);
            }
        }
        Command::Inspect { scene, ticks } => {
            let mut world = EngineWorld::load_scene(&scene)?;
            if ticks > 0 {
                let mut phys = PhysicsWorld::from_engine_world(&mut world);
                let sp = world
                    .metadata
                    .script
                    .as_deref()
                    .map(|s| ScriptRuntime::resolve_script_path(&scene, s));
                let mut sc = ScriptRuntime::new(sp)?;
                for _ in 0..ticks {
                    sc.run_tick(&mut world, &mut phys);
                    phys.step(&mut world);
                    world.audio_queue.clear();
                    world.input.end_frame();
                }
            }
            println!("{}", serde_json::to_string_pretty(&world.snapshot())?);
        }
        Command::Step { scene, ticks, save } => {
            let mut world = EngineWorld::load_scene(&scene)?;
            let mut phys = PhysicsWorld::from_engine_world(&mut world);
            let sp = world
                .metadata
                .script
                .as_deref()
                .map(|s| ScriptRuntime::resolve_script_path(&scene, s));
            let mut sc = ScriptRuntime::new(sp)?;
            let before = world.state_hash();
            let start = std::time::Instant::now();
            for _ in 0..ticks {
                sc.run_tick(&mut world, &mut phys);
                phys.step(&mut world);
                world.audio_queue.clear();
                world.input.end_frame();
            }
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            let after = world.state_hash();
            if let Some(out) = save {
                world.to_scene_file().save(&out)?;
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "scene": scene.display().to_string(),
                    "ticks": ticks,
                    "sim_time_sec": (ticks as f64) / (world.metadata.tick_hz.max(1) as f64),
                    "wall_ms": (elapsed_ms * 100.0).round() / 100.0,
                    "state_hash_before": before,
                    "state_hash_after": after,
                    "changed": before != after,
                    "script_error": sc.last_error,
                    "snapshot": world.snapshot()
                }))?
            );
        }
        Command::Playtest {
            scene,
            inputs,
            screenshot,
            width,
            height,
            quality,
        } => {
            let text = std::fs::read_to_string(&inputs)?;
            let plan: PlaytestScript = serde_json::from_str(&text)?;
            let mut events_by_tick: HashMap<u64, Vec<&esr_core::PlaytestStep>> = HashMap::new();
            for s in &plan.steps {
                events_by_tick.entry(s.tick).or_default().push(s);
            }

            let mut world = EngineWorld::load_scene(&scene)?;
            let q = match quality.as_deref() {
                Some(s) => QualityPreset::parse(s)?,
                None => world.environment.quality,
            };
            world.environment.quality = q;
            let mut phys = PhysicsWorld::from_engine_world(&mut world);
            let sp = world
                .metadata
                .script
                .as_deref()
                .map(|s| ScriptRuntime::resolve_script_path(&scene, s));
            let mut sc = ScriptRuntime::new(sp)?;

            let start = std::time::Instant::now();
            for t in 0..plan.total_ticks {
                if let Some(evs) = events_by_tick.get(&t) {
                    for ev in evs {
                        for k in &ev.hold_keys {
                            world.input.set_key(k, true);
                        }
                        for k in &ev.release_keys {
                            world.input.set_key(k, false);
                        }
                    }
                }
                sc.run_tick(&mut world, &mut phys);
                phys.step(&mut world);
                world.audio_queue.clear();
                world.input.end_frame();
            }
            let sim_ms = start.elapsed().as_secs_f64() * 1000.0;

            let mut render_stats = None;
            if let Some(out) = screenshot {
                let mut ctx = HeadlessContext::new(width, height, q)?;
                render_stats = Some(ctx.render_to_png(&mut world, &out)?);
            }

            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "scene": scene.display().to_string(),
                    "ticks": plan.total_ticks,
                    "sim_time_sec": (plan.total_ticks as f64) / (world.metadata.tick_hz.max(1) as f64),
                    "sim_wall_ms": (sim_ms * 100.0).round() / 100.0,
                    "script_error": sc.last_error,
                    "state_hash": world.state_hash(),
                    "vars": world.vars,
                    "hud": world.hud,
                    "particles": world.particles.particles.len(),
                    "render_stats": render_stats
                }))?
            );
        }
        Command::Raycast {
            scene,
            origin,
            dir,
            max_dist,
            ticks,
        } => {
            let mut world = EngineWorld::load_scene(&scene)?;
            let mut phys = PhysicsWorld::from_engine_world(&mut world);
            if ticks > 0 {
                phys.step_n(&mut world, ticks);
            }
            let hit = phys.raycast(&world, parse_vec3(&origin)?, parse_vec3(&dir)?, max_dist);
            println!("{}", serde_json::to_string_pretty(&json!({ "hit": hit }))?);
        }
        Command::Screenshot {
            scene,
            output,
            width,
            height,
            ticks,
            quality,
            scale,
            cam_pos,
            cam_target,
        } => {
            let mut world = EngineWorld::load_scene(&scene)?;
            let q = match quality.as_deref() {
                Some(s) => QualityPreset::parse(s)?,
                None => world.environment.quality,
            };
            world.environment.quality = q;
            if let Some(p) = cam_pos {
                world.camera.position = parse_vec3(&p)?;
            }
            if let Some(t) = cam_target {
                world.camera.target = parse_vec3(&t)?;
            }
            let mut phys = PhysicsWorld::from_engine_world(&mut world);
            let sp = world
                .metadata
                .script
                .as_deref()
                .map(|s| ScriptRuntime::resolve_script_path(&scene, s));
            let mut sc = ScriptRuntime::new(sp)?;
            for _ in 0..ticks {
                sc.run_tick(&mut world, &mut phys);
                phys.step(&mut world);
                world.input.end_frame();
            }
            let start = std::time::Instant::now();
            let mut ctx = HeadlessContext::new(width, height, q)?;
            ctx.renderer.set_render_scale(&ctx.device, scale);
            let stats = ctx.render_to_png(&mut world, &output)?;
            let render_ms = start.elapsed().as_secs_f64() * 1000.0;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "output": output.display().to_string(),
                    "width": width,
                    "height": height,
                    "ticks": ticks,
                    "quality": q.label(),
                    "gpu": ctx.renderer.adapter_name,
                    "backend": ctx.renderer.backend_name,
                    "render_ms": (render_ms * 100.0).round() / 100.0,
                    "stats": stats,
                    "script_error": sc.last_error,
                    "state_hash": world.state_hash()
                }))?
            );
        }
        Command::Bench {
            scene,
            width,
            height,
            warmup,
            frames,
            ticks,
            quality,
            scale,
            chaos,
            no_lod,
        } => {
            let mut world = EngineWorld::load_scene(&scene)?;
            let q = match quality.as_deref() {
                Some(s) => QualityPreset::parse(s)?,
                None => world.environment.quality,
            };
            world.environment.quality = q;
            let mut phys = PhysicsWorld::from_engine_world(&mut world);
            let sp = world
                .metadata
                .script
                .as_deref()
                .map(|s| ScriptRuntime::resolve_script_path(&scene, s));
            let mut sc = ScriptRuntime::new(sp)?;
            for _ in 0..ticks {
                sc.run_tick(&mut world, &mut phys);
                phys.step(&mut world);
                world.audio_queue.clear();
                world.input.end_frame();
            }
            let base_cam_pos = glam::Vec3::from_array(world.camera.position);
            let base_cam_tgt = glam::Vec3::from_array(world.camera.target);
            let base_radius = (base_cam_pos - base_cam_tgt).length().max(10.0);
            let base_height = base_cam_pos.y;
            let mut ctx = HeadlessContext::new(width, height, q)?;
            ctx.renderer.set_render_scale(&ctx.device, scale);
            ctx.renderer.lod_enabled = !no_lod;
            let report = ctx.benchmark_with_step(&mut world, warmup, frames, chaos, |w, f_idx| {
                let t = (f_idx as f32) * 0.095;
                let orbit_r = base_radius * (0.78 + 0.25 * (t * 0.65).sin());
                w.camera.position = [
                    base_cam_tgt.x + t.cos() * orbit_r,
                    base_height + (t * 1.3).sin() * 3.5,
                    base_cam_tgt.z + t.sin() * orbit_r,
                ];
                w.camera.target = [
                    base_cam_tgt.x + (t * 0.8).sin() * 4.5,
                    base_cam_tgt.y + (t * 0.5).cos() * 1.2,
                    base_cam_tgt.z + (t * 0.8).cos() * 4.5,
                ];
                if f_idx % 12 == 0 {
                    let bx = (t * 1.7).sin() * 10.0;
                    let bz = (t * 1.3).cos() * 10.0;
                    w.particles
                        .burst([bx, 1.5, bz], 48, [1.0, 0.55, 0.15], 10.0, 0.30, 1.4, 0.4);
                }
                w.particles.step(1.0 / 60.0);
                let sun_a = 0.45 + (t * 0.18).sin() * 0.22;
                w.light.direction = [-sun_a.cos() * 0.65, -0.72, -sun_a.sin() * 0.65];
                sc.run_tick(w, &mut phys);
                phys.step(w);
                w.collision_events.clear();
                w.audio_queue.clear();
                w.input.end_frame();
            });
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Serve { scene } => {
            rpc::serve_stdio(scene)?;
        }
    }
    Ok(())
}
