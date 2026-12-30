use anyhow::{anyhow, Result};
use esr_core::{EngineWorld, EntityDef, QualityPreset, SceneFile, Transform};
use esr_physics::PhysicsWorld;
use esr_render::HeadlessContext;
use glam::{Quat, Vec3};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

/// Built-in native JSON-RPC 2.0 server over stdio.
/// Zero external middleware required — agents talk straight to the engine binary.
pub fn serve_stdio(scene_path: PathBuf) -> Result<()> {
    let mut world = EngineWorld::load_scene(&scene_path)?;
    let mut physics = PhysicsWorld::from_engine_world(&mut world);
    let mut headless: Option<HeadlessContext> = None;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                writeln!(out, "{resp}")?;
                out.flush()?;
                continue;
            }
        };

        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let result = dispatch(
            method,
            &params,
            &scene_path,
            &mut world,
            &mut physics,
            &mut headless,
        );

        let resp = match result {
            Ok(val) => json!({ "jsonrpc": "2.0", "id": id, "result": val }),
            Err(e) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32000, "message": e.to_string() }
            }),
        };
        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}

fn dispatch(
    method: &str,
    params: &Value,
    scene_path: &PathBuf,
    world: &mut EngineWorld,
    physics: &mut PhysicsWorld,
    headless: &mut Option<HeadlessContext>,
) -> Result<Value> {
    match method {
        "engine.info" => Ok(json!({
            "name": "EngineSpeedR",
            "version": env!("CARGO_PKG_VERSION"),
            "scene_path": scene_path.display().to_string(),
            "methods": [
                "engine.info",
                "world.inspect",
                "world.validate",
                "world.step",
                "world.spawn",
                "world.set_transform",
                "world.delete",
                "world.apply_impulse",
                "world.raycast",
                "world.set_camera",
                "world.screenshot",
                "world.save",
                "world.reset"
            ]
        })),
        "world.inspect" => Ok(serde_json::to_value(world.snapshot())?),
        "world.validate" => {
            let scene = world.to_scene_file();
            Ok(serde_json::to_value(scene.validate())?)
        }
        "world.step" => {
            let ticks = params.get("ticks").and_then(|v| v.as_u64()).unwrap_or(1);
            let before = world.state_hash();
            physics.step_n(world, ticks);
            let after = world.state_hash();
            Ok(json!({
                "ticks_stepped": ticks,
                "tick": world.tick,
                "state_hash_before": before,
                "state_hash_after": after,
                "changed": before != after
            }))
        }
        "world.spawn" => {
            let def: EntityDef = serde_json::from_value(params.clone())?;
            if world.find_entity(&def.name).is_some() {
                return Err(anyhow!("Entity '{}' already exists", def.name));
            }
            let name = def.name.clone();
            world.spawn_def(def);
            physics.sync_from_ecs(world);
            Ok(json!({ "spawned": name, "state_hash": world.state_hash() }))
        }
        "world.set_transform" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing 'name'"))?;
            let entity = world
                .find_entity(name)
                .ok_or_else(|| anyhow!("Entity '{name}' not found"))?;
            if let Some(mut tf) = world.ecs.get_mut::<Transform>(entity) {
                if let Some(pos) = params.get("position") {
                    let p: [f32; 3] = serde_json::from_value(pos.clone())?;
                    tf.position = Vec3::from_array(p);
                }
                if let Some(rot) = params.get("rotation_deg") {
                    let r: [f32; 3] = serde_json::from_value(rot.clone())?;
                    tf.rotation = Quat::from_euler(
                        glam::EulerRot::YXZ,
                        r[1].to_radians(),
                        r[0].to_radians(),
                        r[2].to_radians(),
                    );
                }
                if let Some(sc) = params.get("scale") {
                    let s: [f32; 3] = serde_json::from_value(sc.clone())?;
                    tf.scale = Vec3::from_array(s);
                }
            }
            physics.sync_from_ecs(world);
            Ok(json!({ "updated": name, "state_hash": world.state_hash() }))
        }
        "world.delete" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing 'name'"))?;
            let removed = world.delete_entity_by_name(name);
            if removed {
                physics.sync_from_ecs(world);
            }
            Ok(json!({ "deleted": removed, "name": name }))
        }
        "world.apply_impulse" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing 'name'"))?;
            let impulse: [f32; 3] = serde_json::from_value(
                params
                    .get("impulse")
                    .cloned()
                    .ok_or_else(|| anyhow!("Missing 'impulse'"))?,
            )?;
            let entity = world
                .find_entity(name)
                .ok_or_else(|| anyhow!("Entity '{name}' not found"))?;
            let ok = physics.apply_impulse(entity, impulse);
            Ok(json!({ "applied": ok, "entity": name }))
        }
        "world.raycast" => {
            let origin: [f32; 3] = serde_json::from_value(
                params
                    .get("origin")
                    .cloned()
                    .ok_or_else(|| anyhow!("Missing 'origin'"))?,
            )?;
            let direction: [f32; 3] = serde_json::from_value(
                params
                    .get("direction")
                    .cloned()
                    .ok_or_else(|| anyhow!("Missing 'direction'"))?,
            )?;
            let max_dist = params
                .get("max_distance")
                .and_then(|v| v.as_f64())
                .unwrap_or(100.0) as f32;
            let hit = physics.raycast(world, origin, direction, max_dist);
            Ok(json!({ "hit": hit }))
        }
        "world.set_camera" => {
            if let Some(p) = params.get("position") {
                world.camera.position = serde_json::from_value(p.clone())?;
            }
            if let Some(t) = params.get("target") {
                world.camera.target = serde_json::from_value(t.clone())?;
            }
            if let Some(f) = params.get("fov_deg").and_then(|v| v.as_f64()) {
                world.camera.fov_deg = f as f32;
            }
            Ok(serde_json::to_value(&world.camera)?)
        }
        "world.screenshot" => {
            let output = params
                .get("output")
                .and_then(|v| v.as_str())
                .unwrap_or("screenshot.png");
            let width = params.get("width").and_then(|v| v.as_u64()).unwrap_or(1280) as u32;
            let height = params.get("height").and_then(|v| v.as_u64()).unwrap_or(720) as u32;
            let quality = match params.get("quality").and_then(|v| v.as_str()) {
                Some(q) => QualityPreset::parse(q)?,
                None => world.environment.quality,
            };
            let need_new = match headless {
                Some(h) => h.renderer.width != width || h.renderer.height != height,
                None => true,
            };
            if need_new {
                *headless = Some(HeadlessContext::new(width, height, quality)?);
            }
            let ctx = headless.as_mut().unwrap();
            ctx.renderer.set_quality(&ctx.device, quality);
            let draws = ctx.render_to_png(world, output)?;
            Ok(json!({
                "output": output,
                "width": width,
                "height": height,
                "draws": draws,
                "gpu": ctx.renderer.adapter_name,
                "backend": ctx.renderer.backend_name,
                "quality": quality.label(),
                "tick": world.tick
            }))
        }
        "world.save" => {
            let target = params
                .get("path")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .unwrap_or_else(|| scene_path.clone());
            let scene = world.to_scene_file();
            scene.save(&target)?;
            Ok(json!({ "saved": target.display().to_string() }))
        }
        "world.reset" => {
            let scene = SceneFile::load(scene_path)?;
            *world = EngineWorld::from_scene(&scene)?;
            *physics = PhysicsWorld::from_engine_world(world);
            Ok(json!({ "reset": true, "state_hash": world.state_hash() }))
        }
        other => Err(anyhow!("Unknown method '{other}'")),
    }
}
