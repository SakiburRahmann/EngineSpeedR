use anyhow::{anyhow, Result};
use esr_core::{
    EngineWorld, EntityDef, Material, PointLight, QualityPreset, SceneFile, Transform,
};
use esr_physics::PhysicsWorld;
use esr_render::HeadlessContext;
use esr_script::ScriptRuntime;
use glam::{Quat, Vec3};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

/// Built-in native JSON-RPC 2.0 server over stdio.
/// Zero external middleware — every engine capability lives right inside `speedr.exe`.
pub fn serve_stdio(scene_path: PathBuf) -> Result<()> {
    let mut world = EngineWorld::load_scene(&scene_path)?;
    let mut physics = PhysicsWorld::from_engine_world(&mut world);
    let script_path = world
        .metadata
        .script
        .as_deref()
        .map(|s| ScriptRuntime::resolve_script_path(&scene_path, s));
    let mut scripts = ScriptRuntime::new(script_path)?;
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
                writeln!(
                    out,
                    "{}",
                    json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32700, "message": format!("Parse error: {e}") } })
                )?;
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
            &mut scripts,
            &mut headless,
        );
        let resp = match result {
            Ok(val) => json!({ "jsonrpc": "2.0", "id": id, "result": val }),
            Err(e) => {
                json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32000, "message": e.to_string() } })
            }
        };
        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}

/// Shared JSON-RPC command dispatcher used by both `speedr serve` (stdio)
/// and the live desktop editor (`speedr editor` HTTP bridge).
#[allow(clippy::too_many_arguments)]
pub fn dispatch(
    method: &str,
    params: &Value,
    scene_path: &PathBuf,
    world: &mut EngineWorld,
    physics: &mut PhysicsWorld,
    scripts: &mut ScriptRuntime,
    headless: &mut Option<HeadlessContext>,
) -> Result<Value> {
    match method {
        "engine.info" => Ok(json!({
            "name": "EngineSpeedR",
            "version": env!("CARGO_PKG_VERSION"),
            "scene_path": scene_path.display().to_string(),
            "features": [
                "bevy_ecs", "rapier3d_deterministic", "wgpu_pbr", "pcf_shadows",
                "dynamic_point_lights_16", "hdr_bloom", "fxaa_lite_aa", "particles",
                "gltf_mesh_loader", "hud_overlay", "rhai_hot_reload_scripting",
                "procedural_audio", "frustum_culling", "live_desktop_editor",
                "headless_playtest", "headless_screenshot"
            ],
            "methods": [
                "engine.info", "world.inspect", "world.validate", "world.get_entity",
                "world.step", "world.input", "world.spawn", "world.duplicate",
                "world.set_transform", "world.set_material", "world.set_light",
                "world.set_environment", "world.delete", "world.apply_impulse",
                "world.raycast", "world.spawn_particles", "world.set_hud",
                "world.set_camera", "world.screenshot", "script.reload",
                "world.save", "world.reset"
            ]
        })),
        "world.inspect" => Ok(serde_json::to_value(world.snapshot())?),
        "world.validate" => Ok(serde_json::to_value(world.to_scene_file().validate())?),
        "world.get_entity" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing 'name'"))?;
            let sf = world.to_scene_file();
            let def = sf
                .entities
                .into_iter()
                .find(|e| e.name == name)
                .ok_or_else(|| anyhow!("Entity '{name}' not found"))?;
            Ok(serde_json::to_value(def)?)
        }
        "world.input" => {
            if let Some(down) = params.get("keys_down").and_then(|v| v.as_array()) {
                for k in down {
                    if let Some(ks) = k.as_str() {
                        world.input.set_key(ks, true);
                    }
                }
            }
            if let Some(up) = params.get("keys_up").and_then(|v| v.as_array()) {
                for k in up {
                    if let Some(ks) = k.as_str() {
                        world.input.set_key(ks, false);
                    }
                }
            }
            Ok(json!({ "keys_down": world.input.keys_down.iter().collect::<Vec<_>>() }))
        }
        "world.step" => {
            let ticks = params.get("ticks").and_then(|v| v.as_u64()).unwrap_or(1);
            let before = world.state_hash();
            for _ in 0..ticks {
                scripts.run_tick(world, physics);
                physics.step(world);
                world.audio_queue.clear();
                world.input.end_frame();
            }
            let after = world.state_hash();
            Ok(json!({
                "ticks_stepped": ticks,
                "tick": world.tick,
                "state_hash_before": before,
                "state_hash_after": after,
                "changed": before != after,
                "script_error": scripts.last_error,
                "vars": world.vars,
                "collisions": world.collision_events.len(),
                "particles": world.particles.particles.len()
            }))
        }
        "world.spawn" => {
            let def: EntityDef = serde_json::from_value(params.clone())?;
            if world.find_entity(&def.name).is_some() {
                return Err(anyhow!("Entity '{}' already exists", def.name));
            }
            let name = def.name.clone();
            world.spawn_def(def);
            physics.sync_incremental(world);
            Ok(json!({ "spawned": name, "state_hash": world.state_hash() }))
        }
        "world.duplicate" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing 'name'"))?;
            let sf = world.to_scene_file();
            let mut def = sf
                .entities
                .into_iter()
                .find(|e| e.name == name)
                .ok_or_else(|| anyhow!("Entity '{name}' not found"))?;
            let new_name = if let Some(n) = params.get("new_name").and_then(|v| v.as_str()) {
                n.to_string()
            } else {
                let mut i = 1u32;
                loop {
                    let cand = format!("{name}_copy{i}");
                    if world.find_entity(&cand).is_none() {
                        break cand;
                    }
                    i += 1;
                }
            };
            if world.find_entity(&new_name).is_some() {
                return Err(anyhow!("Entity '{}' already exists", new_name));
            }
            let offset: [f32; 3] = if let Some(o) = params.get("offset") {
                serde_json::from_value(o.clone())?
            } else {
                [1.0, 0.0, 0.0]
            };
            def.name = new_name.clone();
            def.position[0] += offset[0];
            def.position[1] += offset[1];
            def.position[2] += offset[2];
            world.spawn_def(def);
            physics.sync_incremental(world);
            Ok(json!({ "duplicated": new_name, "source": name, "state_hash": world.state_hash() }))
        }
        "world.spawn_particles" => {
            let origin: [f32; 3] = serde_json::from_value(
                params.get("origin").cloned().unwrap_or(json!([0, 2, 0])),
            )?;
            let count = params.get("count").and_then(|v| v.as_u64()).unwrap_or(48) as usize;
            let color: [f32; 3] = serde_json::from_value(
                params.get("color").cloned().unwrap_or(json!([0.2, 0.9, 1.0])),
            )?;
            let speed = params.get("speed").and_then(|v| v.as_f64()).unwrap_or(6.0) as f32;
            let size = params.get("size").and_then(|v| v.as_f64()).unwrap_or(0.22) as f32;
            let lifetime = params.get("lifetime").and_then(|v| v.as_f64()).unwrap_or(0.9) as f32;
            world
                .particles
                .burst(origin, count, color, speed, size, lifetime, 0.6);
            Ok(json!({ "particle_count": world.particles.particles.len() }))
        }
        "world.set_hud" => {
            if let Some(id) = params.get("id").and_then(|v| v.as_str()) {
                let text = params.get("text").and_then(|v| v.as_str()).unwrap_or("");
                let x = params.get("x").and_then(|v| v.as_f64()).unwrap_or(0.03) as f32;
                let y = params.get("y").and_then(|v| v.as_f64()).unwrap_or(0.04) as f32;
                let scale = params.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let color: [f32; 4] = serde_json::from_value(
                    params.get("color").cloned().unwrap_or(json!([1, 1, 1, 1])),
                )?;
                world.hud.set_text(id, text.to_string(), x, y, scale, color);
            }
            if let Some(ch) = params.get("crosshair").and_then(|v| v.as_bool()) {
                world.hud.crosshair = ch;
            }
            Ok(serde_json::to_value(&world.hud)?)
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
                    tf.position = Vec3::from_array(serde_json::from_value(pos.clone())?);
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
                    tf.scale = Vec3::new(s[0].max(0.01), s[1].max(0.01), s[2].max(0.01));
                }
            }
            physics.sync_from_ecs(world);
            Ok(json!({ "updated": name, "state_hash": world.state_hash() }))
        }
        "world.set_material" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing 'name'"))?;
            let entity = world
                .find_entity(name)
                .ok_or_else(|| anyhow!("Entity '{name}' not found"))?;
            if world.ecs.get::<Material>(entity).is_none() {
                world.ecs.entity_mut(entity).insert(Material::default());
            }
            let mut mat = world
                .ecs
                .get_mut::<Material>(entity)
                .ok_or_else(|| anyhow!("Failed to access Material on '{name}'"))?;
            if let Some(c) = params.get("color") {
                mat.color = serde_json::from_value(c.clone())?;
            }
            if let Some(m) = params.get("metallic").and_then(|v| v.as_f64()) {
                mat.metallic = (m as f32).clamp(0.0, 1.0);
            }
            if let Some(r) = params.get("roughness").and_then(|v| v.as_f64()) {
                mat.roughness = (r as f32).clamp(0.04, 1.0);
            }
            if let Some(e) = params.get("emissive") {
                mat.emissive = serde_json::from_value(e.clone())?;
            }
            if let Some(es) = params.get("emissive_strength").and_then(|v| v.as_f64()) {
                mat.emissive_strength = (es as f32).max(0.0);
            }
            if let Some(ch) = params.get("checker").and_then(|v| v.as_bool()) {
                mat.checker = ch;
            }
            if let Some(cs) = params.get("checker_scale").and_then(|v| v.as_f64()) {
                mat.checker_scale = (cs as f32).max(0.05);
            }
            if let Some(cc) = params.get("checker_color") {
                mat.checker_color = serde_json::from_value(cc.clone())?;
            }
            Ok(serde_json::to_value(mat.clone())?)
        }
        "world.set_light" => {
            if let Some(name) = params.get("name").and_then(|v| v.as_str()) {
                let entity = world
                    .find_entity(name)
                    .ok_or_else(|| anyhow!("Entity '{name}' not found"))?;
                if world.ecs.get::<PointLight>(entity).is_none() {
                    world.ecs.entity_mut(entity).insert(PointLight::default());
                }
                let mut pl = world
                    .ecs
                    .get_mut::<PointLight>(entity)
                    .ok_or_else(|| anyhow!("Failed to access PointLight on '{name}'"))?;
                if let Some(c) = params.get("color") {
                    pl.color = serde_json::from_value(c.clone())?;
                }
                if let Some(i) = params.get("intensity").and_then(|v| v.as_f64()) {
                    pl.intensity = (i as f32).max(0.0);
                }
                if let Some(r) = params.get("range").and_then(|v| v.as_f64()) {
                    pl.range = (r as f32).max(0.1);
                }
                if let Some(sd) = params.get("spot_dir") {
                    pl.spot_dir = if sd.is_null() {
                        None
                    } else {
                        Some(serde_json::from_value(sd.clone())?)
                    };
                }
                if let Some(ic) = params.get("inner_cone_deg").and_then(|v| v.as_f64()) {
                    pl.inner_cone_deg = Some(ic as f32);
                }
                if let Some(oc) = params.get("outer_cone_deg").and_then(|v| v.as_f64()) {
                    pl.outer_cone_deg = Some(oc as f32);
                }
                return Ok(serde_json::to_value(*pl)?);
            }
            // No entity name -> directional sun light
            if let Some(d) = params.get("direction") {
                world.light.direction = serde_json::from_value(d.clone())?;
            }
            if let Some(c) = params.get("color") {
                world.light.color = serde_json::from_value(c.clone())?;
            }
            if let Some(i) = params.get("intensity").and_then(|v| v.as_f64()) {
                world.light.intensity = (i as f32).max(0.0);
            }
            if let Some(a) = params.get("ambient_sky") {
                world.light.ambient_sky = serde_json::from_value(a.clone())?;
            }
            if let Some(g) = params.get("ambient_ground") {
                world.light.ambient_ground = serde_json::from_value(g.clone())?;
            }
            if let Some(ai) = params.get("ambient_intensity").and_then(|v| v.as_f64()) {
                world.light.ambient_intensity = (ai as f32).max(0.0);
            }
            Ok(serde_json::to_value(&world.light)?)
        }
        "world.set_environment" => {
            if let Some(v) = params.get("sky_zenith") {
                world.environment.sky_zenith = serde_json::from_value(v.clone())?;
            }
            if let Some(v) = params.get("sky_horizon") {
                world.environment.sky_horizon = serde_json::from_value(v.clone())?;
            }
            if let Some(v) = params.get("fog_color") {
                world.environment.fog_color = serde_json::from_value(v.clone())?;
            }
            if let Some(v) = params.get("fog_density").and_then(|v| v.as_f64()) {
                world.environment.fog_density = (v as f32).max(0.0);
            }
            if let Some(v) = params.get("exposure").and_then(|v| v.as_f64()) {
                world.environment.exposure = (v as f32).clamp(0.1, 8.0);
            }
            if let Some(v) = params.get("bloom_strength").and_then(|v| v.as_f64()) {
                world.environment.bloom_strength = (v as f32).clamp(0.0, 2.0);
            }
            if let Some(v) = params.get("bloom_threshold").and_then(|v| v.as_f64()) {
                world.environment.bloom_threshold = (v as f32).max(0.0);
            }
            if let Some(q) = params.get("quality").and_then(|v| v.as_str()) {
                world.environment.quality = QualityPreset::parse(q)?;
            }
            Ok(serde_json::to_value(&world.environment)?)
        }
        "world.delete" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing 'name'"))?;
            let removed = world.delete_entity_by_name(name);
            if removed {
                physics.sync_incremental(world);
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
            Ok(json!({ "applied": physics.apply_impulse(entity, impulse), "entity": name }))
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
            Ok(json!({ "hit": physics.raycast(world, origin, direction, max_dist) }))
        }
        "world.set_camera" => {
            if let Some(p) = params.get("position") {
                world.camera.position = serde_json::from_value(p.clone())?;
            }
            if let Some(t) = params.get("target") {
                world.camera.target = serde_json::from_value(t.clone())?;
            }
            if let Some(f) = params.get("fov_deg").and_then(|v| v.as_f64()) {
                world.camera.fov_deg = (f as f32).clamp(10.0, 125.0);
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
            let stats = ctx.render_to_png(world, output)?;
            Ok(json!({
                "output": output,
                "width": width,
                "height": height,
                "gpu": ctx.renderer.adapter_name,
                "backend": ctx.renderer.backend_name,
                "quality": quality.label(),
                "stats": stats,
                "tick": world.tick
            }))
        }
        "script.reload" => {
            let ok = scripts.reload()?;
            Ok(json!({ "reloaded": ok, "error": scripts.last_error }))
        }
        "world.save" => {
            let target = params
                .get("path")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .unwrap_or_else(|| scene_path.clone());
            world.to_scene_file().save(&target)?;
            Ok(json!({ "saved": target.display().to_string() }))
        }
        "world.reset" => {
            let scene = SceneFile::load(scene_path)?;
            *world = EngineWorld::from_scene(&scene)?;
            *physics = PhysicsWorld::from_engine_world(world);
            let sp = world
                .metadata
                .script
                .as_deref()
                .map(|s| ScriptRuntime::resolve_script_path(scene_path, s));
            *scripts = ScriptRuntime::new(sp)?;
            if let Some(h) = headless.as_mut() {
                h.renderer.reset_scene_caches();
            }
            Ok(json!({ "reset": true, "state_hash": world.state_hash() }))
        }
        other => Err(anyhow!("Unknown method '{other}'")),
    }
}
