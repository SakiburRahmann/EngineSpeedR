mod rpc;
mod window;

use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use esr_core::{EngineWorld, QualityPreset, SceneFile};
use esr_physics::PhysicsWorld;
use esr_render::HeadlessContext;
use serde_json::json;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "speedr",
    version,
    about = "EngineSpeedR — lightweight, low-end-first, AI-native 3D game engine in Rust"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Launch a live 3D window (WASD+Drag camera, F5/R hot-reload, 1/2/3 quality)
    Run {
        scene: PathBuf,
        #[arg(long)]
        quality: Option<String>,
    },
    /// Validate a scene TOML file and emit a JSON report
    Validate { scene: PathBuf },
    /// Inspect world state (entities, components, bounds, deterministic hash)
    Inspect {
        scene: PathBuf,
        #[arg(long, default_value_t = 0)]
        ticks: u64,
    },
    /// Deterministically step simulation headless and report state hashes
    Step {
        scene: PathBuf,
        #[arg(long, default_value_t = 60)]
        ticks: u64,
        #[arg(long)]
        save: Option<PathBuf>,
    },
    /// Cast a physics ray and report hit entity, distance, point, and normal
    Raycast {
        scene: PathBuf,
        #[arg(long, default_value = "0,10,0")]
        origin: String,
        #[arg(long, default_value = "0,-1,0")]
        dir: String,
        #[arg(long, default_value_t = 100.0)]
        max_dist: f32,
        #[arg(long, default_value_t = 0)]
        ticks: u64,
    },
    /// Render a headless offscreen PNG screenshot (no window required)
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
        #[arg(long)]
        cam_pos: Option<String>,
        #[arg(long)]
        cam_target: Option<String>,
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
        Command::Run { scene, quality } => {
            let q = quality.as_deref().map(QualityPreset::parse).transpose()?;
            window::run_window(scene, q)?;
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
                phys.step_n(&mut world, ticks);
            }
            println!("{}", serde_json::to_string_pretty(&world.snapshot())?);
        }
        Command::Step { scene, ticks, save } => {
            let mut world = EngineWorld::load_scene(&scene)?;
            let mut phys = PhysicsWorld::from_engine_world(&mut world);
            let before = world.state_hash();
            let start = std::time::Instant::now();
            phys.step_n(&mut world, ticks);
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
                    "snapshot": world.snapshot()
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
            if ticks > 0 {
                let mut phys = PhysicsWorld::from_engine_world(&mut world);
                phys.step_n(&mut world, ticks);
            }
            let start = std::time::Instant::now();
            let mut ctx = HeadlessContext::new(width, height, q)?;
            let draws = ctx.render_to_png(&mut world, &output)?;
            let render_ms = start.elapsed().as_secs_f64() * 1000.0;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "output": output.display().to_string(),
                    "width": width,
                    "height": height,
                    "draws": draws,
                    "ticks": ticks,
                    "quality": q.label(),
                    "gpu": ctx.renderer.adapter_name,
                    "backend": ctx.renderer.backend_name,
                    "render_ms": (render_ms * 100.0).round() / 100.0,
                    "state_hash": world.state_hash()
                }))?
            );
        }
        Command::Serve { scene } => {
            rpc::serve_stdio(scene)?;
        }
    }
    Ok(())
}
