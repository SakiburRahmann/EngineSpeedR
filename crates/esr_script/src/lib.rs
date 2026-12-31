use anyhow::{Context, Result};
use esr_core::{AudioEvent, EngineWorld, EntityDef, MaterialDef, MeshShape, PhysicsDef, PointLight, Transform};
use esr_physics::PhysicsWorld;
use glam::Vec3;
use rhai::{Dynamic, Engine, Scope, AST};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::SystemTime;

/// Command queue drained from Rhai scripts into EngineWorld + PhysicsWorld each fixed tick.
/// Keeps scripts deterministic, safe, and borrow-checker free!
type ParticleCmd = ([f32; 3], usize, [f32; 3], f32, f32, f32, f32);
type HudTextCmd = (String, String, f32, f32, f32, [f32; 4]);
type HudBarCmd = (String, f32, f32, f32, f32, f32, [f32; 4], [f32; 4]);

#[derive(Default)]
struct ScriptCmds {
    impulses: Vec<(String, [f32; 3])>,
    set_vels: Vec<(String, [f32; 3])>,
    set_pos: Vec<(String, [f32; 3])>,
    spawns: Vec<EntityDef>,
    deletes: Vec<String>,
    particles: Vec<ParticleCmd>,
    hud_texts: Vec<HudTextCmd>,
    hud_bars: Vec<HudBarCmd>,
    crosshair: Option<bool>,
    sfx: Vec<AudioEvent>,
    vars_num: Vec<(String, f64)>,
    vars_str: Vec<(String, String)>,
    cam_pos: Option<[f32; 3]>,
    cam_target: Option<[f32; 3]>,
}

struct ReadSnapshot {
    positions: std::collections::HashMap<String, [f32; 3]>,
    velocities: std::collections::HashMap<String, [f32; 3]>,
    tags: std::collections::HashMap<String, Vec<String>>,
    grounded: std::collections::HashMap<String, bool>,
    keys_down: std::collections::HashSet<String>,
    keys_pressed: std::collections::HashSet<String>,
    collisions: Vec<(String, String, bool)>,
    vars_num: std::collections::HashMap<String, f64>,
    vars_str: std::collections::HashMap<String, String>,
    tick: u64,
    time_sec: f64,
    dt: f64,
    cam_fwd: [f32; 2],
    cam_right: [f32; 2],
}

/// Hot-reloadable Rhai gameplay scripting runtime.
pub struct ScriptRuntime {
    engine: Engine,
    script_path: Option<PathBuf>,
    ast: Option<AST>,
    last_mtime: Option<SystemTime>,
    cmds: Rc<RefCell<ScriptCmds>>,
    snap: Rc<RefCell<ReadSnapshot>>,
    init_called: bool,
    pub last_error: Option<String>,
}

impl ScriptRuntime {
    pub fn new(script_path: Option<PathBuf>) -> Result<Self> {
        let cmds = Rc::new(RefCell::new(ScriptCmds::default()));
        let snap = Rc::new(RefCell::new(ReadSnapshot {
            positions: Default::default(),
            velocities: Default::default(),
            tags: Default::default(),
            grounded: Default::default(),
            keys_down: Default::default(),
            keys_pressed: Default::default(),
            collisions: Default::default(),
            vars_num: Default::default(),
            vars_str: Default::default(),
            tick: 0,
            time_sec: 0.0,
            dt: 1.0 / 60.0,
            cam_fwd: [0.0, -1.0],
            cam_right: [1.0, 0.0],
        }));

        let mut engine = Engine::new();
        engine.set_max_operations(250_000);
        engine.set_max_expr_depths(64, 32);
        engine.set_max_call_levels(32);
        engine.set_max_string_size(65_536);
        engine.set_max_array_size(4_096);

        // --- Time & Input ---
        {
            let s = snap.clone();
            engine.register_fn("time_sec", move || s.borrow().time_sec);
        }
        {
            let s = snap.clone();
            engine.register_fn("dt", move || s.borrow().dt);
        }
        {
            let s = snap.clone();
            engine.register_fn("cam_fwd_x", move || s.borrow().cam_fwd[0] as f64);
        }
        {
            let s = snap.clone();
            engine.register_fn("cam_fwd_z", move || s.borrow().cam_fwd[1] as f64);
        }
        {
            let s = snap.clone();
            engine.register_fn("cam_right_x", move || s.borrow().cam_right[0] as f64);
        }
        {
            let s = snap.clone();
            engine.register_fn("cam_right_z", move || s.borrow().cam_right[1] as f64);
        }
        {
            let s = snap.clone();
            engine.register_fn("tick", move || s.borrow().tick as i64);
        }
        {
            let s = snap.clone();
            engine.register_fn("input_down", move |key: &str| {
                s.borrow().keys_down.contains(&key.to_ascii_lowercase())
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("input_pressed", move |key: &str| {
                s.borrow().keys_pressed.contains(&key.to_ascii_lowercase())
            });
        }

        // --- Entity Queries ---
        {
            let s = snap.clone();
            engine.register_fn("exists", move |name: &str| {
                s.borrow().positions.contains_key(name)
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("pos_x", move |name: &str| {
                s.borrow().positions.get(name).map(|p| p[0] as f64).unwrap_or(0.0)
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("pos_y", move |name: &str| {
                s.borrow().positions.get(name).map(|p| p[1] as f64).unwrap_or(0.0)
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("pos_z", move |name: &str| {
                s.borrow().positions.get(name).map(|p| p[2] as f64).unwrap_or(0.0)
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("vel_x", move |name: &str| {
                s.borrow().velocities.get(name).map(|v| v[0] as f64).unwrap_or(0.0)
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("vel_y", move |name: &str| {
                s.borrow().velocities.get(name).map(|v| v[1] as f64).unwrap_or(0.0)
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("vel_z", move |name: &str| {
                s.borrow().velocities.get(name).map(|v| v[2] as f64).unwrap_or(0.0)
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("is_grounded", move |name: &str| {
                s.borrow().grounded.get(name).copied().unwrap_or(false)
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("distance", move |a: &str, b: &str| {
                let b_ref = s.borrow();
                let (Some(pa), Some(pb)) = (b_ref.positions.get(a), b_ref.positions.get(b)) else {
                    return 9999.0;
                };
                let dx = pa[0] - pb[0];
                let dy = pa[1] - pb[1];
                let dz = pa[2] - pb[2];
                ((dx * dx + dy * dy + dz * dz).sqrt()) as f64
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("entities_with_tag", move |tag: &str| {
                let mut out: rhai::Array = s
                    .borrow()
                    .tags
                    .iter()
                    .filter(|(_, ts)| ts.iter().any(|t| t == tag))
                    .map(|(n, _)| Dynamic::from(n.clone()))
                    .collect();
                out.sort_by_key(|a| a.to_string());
                out
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("collided", move |a: &str, b: &str| {
                s.borrow()
                    .collisions
                    .iter()
                    .any(|(x, y, _)| (x == a && y == b) || (x == b && y == a))
            });
        }

        // --- Physics Commands ---
        {
            let c = cmds.clone();
            engine.register_fn("apply_impulse", move |name: &str, x: f64, y: f64, z: f64| {
                c.borrow_mut().impulses.push((name.to_string(), [x as f32, y as f32, z as f32]));
            });
        }
        {
            let c = cmds.clone();
            engine.register_fn("set_vel", move |name: &str, x: f64, y: f64, z: f64| {
                c.borrow_mut().set_vels.push((name.to_string(), [x as f32, y as f32, z as f32]));
            });
        }
        {
            let c = cmds.clone();
            engine.register_fn("set_pos", move |name: &str, x: f64, y: f64, z: f64| {
                c.borrow_mut().set_pos.push((name.to_string(), [x as f32, y as f32, z as f32]));
            });
        }
        {
            let c = cmds.clone();
            engine.register_fn("destroy", move |name: &str| {
                c.borrow_mut().deletes.push(name.to_string());
            });
        }
        {
            let c = cmds.clone();
            engine.register_fn(
                "spawn_glow_orb",
                move |name: &str, x: f64, y: f64, z: f64, r: f64, g: f64, b: f64| {
                    c.borrow_mut().spawns.push(EntityDef {
                        name: name.to_string(),
                        tags: vec!["orb".into(), "pickup".into()],
                        position: [x as f32, y as f32, z as f32],
                        rotation_deg: [0.0; 3],
                        scale: [1.0; 3],
                        mesh: Some(MeshShape::Sphere { radius: 0.42 }),
                        material: Some(MaterialDef {
                            color: [r as f32, g as f32, b as f32],
                            emissive: [r as f32, g as f32, b as f32],
                            emissive_strength: 3.0,
                            metallic: 0.4,
                            roughness: 0.15,
                            ..Default::default()
                        }),
                        physics: None,
                        point_light: Some(PointLight {
                            color: [r as f32, g as f32, b as f32],
                            intensity: 9.0,
                            range: 9.0,
                            spot_dir: None,
                            inner_cone_deg: None,
                            outer_cone_deg: None,
                        }),
                        spin: None,
                        bob: Some(esr_core::Bob {
                            amplitude: 0.22,
                            frequency: 0.8,
                            base_y: y as f32,
                        }),
                        patrol: None,
                    });
                },
            );
        }
        {
            let c = cmds.clone();
            engine.register_fn(
                "spawn_crate",
                move |name: &str, x: f64, y: f64, z: f64, size: f64, r: f64, g: f64, b: f64| {
                    let s = size as f32;
                    c.borrow_mut().spawns.push(EntityDef {
                        name: name.to_string(),
                        tags: vec!["dynamic".into(), "crate".into()],
                        position: [x as f32, y as f32, z as f32],
                        rotation_deg: [0.0; 3],
                        scale: [1.0; 3],
                        mesh: Some(MeshShape::Box { size: [s, s, s] }),
                        material: Some(MaterialDef {
                            color: [r as f32, g as f32, b as f32],
                            roughness: 0.4,
                            metallic: 0.1,
                            ..Default::default()
                        }),
                        physics: Some(PhysicsDef {
                            mass: 1.5,
                            restitution: 0.3,
                            friction: 0.6,
                            ..Default::default()
                        }),
                        point_light: None,
                        spin: None,
                        bob: None,
                        patrol: None,
                    });
                },
            );
        }

        // --- VFX, Audio, Camera, HUD ---
        {
            let c = cmds.clone();
            engine.register_fn(
                "spawn_burst",
                move |x: f64, y: f64, z: f64, count: i64, r: f64, g: f64, b: f64, speed: f64| {
                    c.borrow_mut().particles.push((
                        [x as f32, y as f32, z as f32],
                        count.clamp(1, 200) as usize,
                        [r as f32, g as f32, b as f32],
                        speed as f32,
                        0.20,
                        0.75,
                        0.65,
                    ));
                },
            );
        }
        {
            let c = cmds.clone();
            engine.register_fn("play_sfx", move |name: &str| {
                c.borrow_mut().sfx.push(AudioEvent::Sfx {
                    name: name.to_string(),
                    volume: 0.85,
                });
            });
        }
        {
            let c = cmds.clone();
            engine.register_fn("hud_text", move |id: &str, text: &str, x: f64, y: f64, scale: f64| {
                c.borrow_mut().hud_texts.push((
                    id.to_string(),
                    text.to_string(),
                    x as f32,
                    y as f32,
                    scale as f32,
                    [1.0, 1.0, 1.0, 1.0],
                ));
            });
        }
        {
            let c = cmds.clone();
            engine.register_fn(
                "hud_text_color",
                move |id: &str, text: &str, x: f64, y: f64, scale: f64, r: f64, g: f64, b: f64| {
                    c.borrow_mut().hud_texts.push((
                        id.to_string(),
                        text.to_string(),
                        x as f32,
                        y as f32,
                        scale as f32,
                        [r as f32, g as f32, b as f32, 1.0],
                    ));
                },
            );
        }
        {
            let c = cmds.clone();
            engine.register_fn(
                "hud_bar",
                move |id: &str, x: f64, y: f64, w: f64, h: f64, val: f64, r: f64, g: f64, b: f64| {
                    c.borrow_mut().hud_bars.push((
                        id.to_string(),
                        x as f32,
                        y as f32,
                        w as f32,
                        h as f32,
                        val as f32,
                        [r as f32, g as f32, b as f32, 0.95],
                        [0.05, 0.08, 0.14, 0.72],
                    ));
                },
            );
        }
        {
            let c = cmds.clone();
            engine.register_fn("hud_crosshair", move |enabled: bool| {
                c.borrow_mut().crosshair = Some(enabled);
            });
        }
        {
            let c = cmds.clone();
            engine.register_fn("set_camera", move |px: f64, py: f64, pz: f64, tx: f64, ty: f64, tz: f64| {
                let mut m = c.borrow_mut();
                m.cam_pos = Some([px as f32, py as f32, pz as f32]);
                m.cam_target = Some([tx as f32, ty as f32, tz as f32]);
            });
        }

        // --- Persistent Shared Game Variables ---
        {
            let s = snap.clone();
            engine.register_fn("get_num", move |key: &str| {
                s.borrow().vars_num.get(key).copied().unwrap_or(0.0)
            });
        }
        {
            let c = cmds.clone();
            let s = snap.clone();
            engine.register_fn("set_num", move |key: &str, val: f64| {
                s.borrow_mut().vars_num.insert(key.to_string(), val);
                c.borrow_mut().vars_num.push((key.to_string(), val));
            });
        }
        {
            let s = snap.clone();
            engine.register_fn("get_str", move |key: &str| {
                s.borrow().vars_str.get(key).cloned().unwrap_or_default()
            });
        }
        {
            let c = cmds.clone();
            let s = snap.clone();
            engine.register_fn("set_str", move |key: &str, val: &str| {
                s.borrow_mut().vars_str.insert(key.to_string(), val.to_string());
                c.borrow_mut().vars_str.push((key.to_string(), val.to_string()));
            });
        }

        let mut rt = Self {
            engine,
            script_path,
            ast: None,
            last_mtime: None,
            cmds,
            snap,
            init_called: false,
            last_error: None,
        };
        rt.reload()?;
        Ok(rt)
    }

    pub fn reload(&mut self) -> Result<bool> {
        self.reload_inner(true)
    }

    /// Hot-reload AST while preserving live gameplay vars/score (does not re-run on_init).
    pub fn reload_preserve_state(&mut self) -> Result<bool> {
        self.reload_inner(false)
    }

    fn reload_inner(&mut self, reset_init: bool) -> Result<bool> {
        let Some(path) = &self.script_path else {
            return Ok(false);
        };
        if !path.exists() {
            return Ok(false);
        }
        let code = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read script '{}'", path.display()))?;
        let ast = self
            .engine
            .compile(&code)
            .map_err(|e| anyhow::anyhow!("Script compile error in '{}': {e}", path.display()))?;
        self.last_mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        self.ast = Some(ast);
        if reset_init {
            self.init_called = false;
        }
        self.last_error = None;
        Ok(true)
    }

    pub fn check_hot_reload(&mut self) -> bool {
        let Some(path) = &self.script_path else {
            return false;
        };
        let Ok(mtime) = std::fs::metadata(path).and_then(|m| m.modified()) else {
            return false;
        };
        if self.last_mtime == Some(mtime) {
            return false;
        }
        match self.reload_preserve_state() {
            Ok(changed) => changed,
            Err(e) => {
                self.last_error = Some(e.to_string());
                eprintln!("[speedr/script] {e}");
                false
            }
        }
    }

    pub fn run_tick(&mut self, world: &mut EngineWorld, physics: &mut PhysicsWorld) {
        let Some(ast) = &self.ast else {
            return;
        };
        // Populate read snapshot
        {
            let mut s = self.snap.borrow_mut();
            s.positions.clear();
            s.velocities.clear();
            s.tags.clear();
            s.grounded.clear();
            s.keys_down = world.input.keys_down.clone();
            s.keys_pressed = world.input.keys_pressed.clone();
            s.collisions = world
                .collision_events
                .iter()
                .map(|c| (c.a.clone(), c.b.clone(), c.sensor))
                .collect();
            s.vars_num = world.vars.numbers.clone();
            s.vars_str = world.vars.strings.clone();
            s.tick = world.tick;
            s.time_sec = (world.tick as f64) / (world.metadata.tick_hz.max(1) as f64);
            s.dt = world.fixed_dt() as f64;
            let fx = world.camera.target[0] - world.camera.position[0];
            let fz = world.camera.target[2] - world.camera.position[2];
            let flen = (fx * fx + fz * fz).sqrt();
            let (fwd_x, fwd_z) = if flen > 0.001 { (fx / flen, fz / flen) } else { (0.0, -1.0) };
            s.cam_fwd = [fwd_x, fwd_z];
            // Right = forward x up (+Y) = (-fwd_z, fwd_x)
            s.cam_right = [-fwd_z, fwd_x];

            let mut entities_for_ground = Vec::new();
            let mut q = world.ecs.query::<(
                bevy_ecs::prelude::Entity,
                &esr_core::Name,
                &Transform,
                Option<&esr_core::RigidBody>,
                Option<&esr_core::Tags>,
            )>();
            for (ent, name, tf, rb, tags) in q.iter(&world.ecs) {
                s.positions
                    .insert(name.0.clone(), [tf.position.x, tf.position.y, tf.position.z]);
                if let Some(b) = rb {
                    s.velocities.insert(name.0.clone(), b.linear_velocity);
                    if b.body_type == esr_core::BodyType::Dynamic {
                        entities_for_ground.push((name.0.clone(), ent));
                    }
                }
                if let Some(ts) = tags {
                    s.tags.insert(name.0.clone(), ts.0.clone());
                }
            }
            for (name, ent) in entities_for_ground {
                let g = physics.is_grounded_auto(world, ent);
                s.grounded.insert(name, g);
            }
        }

        let mut scope = Scope::new();
        let mut init_err: Option<String> = None;
        if !self.init_called {
            if let Err(e) = self.engine.call_fn::<()>(&mut scope, ast, "on_init", ()) {
                let msg = e.to_string();
                // Ignore missing on_init(); report all real runtime errors.
                if !msg.contains("Function not found: on_init") {
                    eprintln!("[speedr/script] on_init error: {msg}");
                    init_err = Some(format!("on_init: {msg}"));
                }
            }
            self.init_called = true;
        }
        if let Err(e) = self.engine.call_fn::<()>(&mut scope, ast, "on_tick", ()) {
            self.last_error = Some(e.to_string());
        } else {
            self.last_error = init_err;
        }

        // Drain queued commands back into EngineWorld & PhysicsWorld
        let mut c = self.cmds.borrow_mut();
        for (k, v) in c.vars_num.drain(..) {
            world.vars.numbers.insert(k, v);
        }
        for (k, v) in c.vars_str.drain(..) {
            world.vars.strings.insert(k, v);
        }
        for name in c.deletes.drain(..) {
            world.delete_entity_by_name(&name);
        }
        for def in c.spawns.drain(..) {
            if world.find_entity(&def.name).is_none() {
                world.spawn_def(def);
            }
        }
        physics.sync_incremental(world);
        for (name, imp) in c.impulses.drain(..) {
            if let Some(e) = world.find_entity(&name) {
                physics.apply_impulse(e, imp);
            }
        }
        for (name, vel) in c.set_vels.drain(..) {
            if let Some(e) = world.find_entity(&name) {
                physics.set_linear_velocity(e, vel);
            }
        }
        for (name, pos) in c.set_pos.drain(..) {
            if let Some(e) = world.find_entity(&name) {
                physics.set_position(e, pos);
                if let Some(mut tf) = world.ecs.get_mut::<Transform>(e) {
                    tf.position = Vec3::from_array(pos);
                }
            }
        }
        for (origin, count, color, speed, size, life, grav) in c.particles.drain(..) {
            world.particles.burst(origin, count, color, speed, size, life, grav);
        }
        for ev in c.sfx.drain(..) {
            if world.audio_queue.len() < 256 {
                world.audio_queue.push(ev);
            }
        }
        for (id, text, x, y, scale, color) in c.hud_texts.drain(..) {
            world.hud.set_text(&id, text, x, y, scale, color);
        }
        for (id, x, y, w, h, val, fill, bg) in c.hud_bars.drain(..) {
            world.hud.set_bar(&id, x, y, w, h, val, fill, bg);
        }
        if let Some(ch) = c.crosshair.take() {
            world.hud.crosshair = ch;
        }
        if let Some(cp) = c.cam_pos.take() {
            world.camera.position = cp;
        }
        if let Some(ct) = c.cam_target.take() {
            world.camera.target = ct;
        }
    }

    pub fn resolve_script_path(scene_path: &Path, script_rel: &str) -> PathBuf {
        let p = Path::new(script_rel);
        if p.is_absolute() || p.exists() {
            return p.to_path_buf();
        }
        if let Some(parent) = scene_path.parent() {
            let candidate = parent.join(p);
            if candidate.exists() {
                return candidate;
            }
        }
        p.to_path_buf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use esr_core::SceneFile;

    fn temp_script(name: &str, code: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("esr_test_{name}_{}.rhai", std::process::id()));
        std::fs::write(&p, code).unwrap();
        p
    }

    #[test]
    fn on_init_runtime_error_is_reported() {
        let p = temp_script("init_err", "fn on_init() { let x = 1 / 0; }\nfn on_tick() {}");
        let mut w = EngineWorld::from_scene(&SceneFile::default()).unwrap();
        let mut phys = PhysicsWorld::from_engine_world(&mut w);
        let mut rt = ScriptRuntime::new(Some(p.clone())).unwrap();
        rt.run_tick(&mut w, &mut phys);
        let _ = std::fs::remove_file(&p);
        assert!(rt.last_error.as_deref().unwrap_or("").contains("on_init"));
    }

    #[test]
    fn hot_reload_preserves_game_vars() {
        let p = temp_script("preserve", "fn on_init() { set_num(\"score\", 0.0); }\nfn on_tick() {}");
        let mut w = EngineWorld::from_scene(&SceneFile::default()).unwrap();
        let mut phys = PhysicsWorld::from_engine_world(&mut w);
        let mut rt = ScriptRuntime::new(Some(p.clone())).unwrap();
        rt.run_tick(&mut w, &mut phys);
        w.vars.numbers.insert("score".into(), 42.0);
        std::fs::write(&p, "fn on_init() { set_num(\"score\", 0.0); }\nfn on_tick() { set_num(\"ticked\", 1.0); }").unwrap();
        rt.reload_preserve_state().unwrap();
        rt.run_tick(&mut w, &mut phys);
        let _ = std::fs::remove_file(&p);
        assert_eq!(w.vars.numbers.get("score").copied(), Some(42.0));
        assert_eq!(w.vars.numbers.get("ticked").copied(), Some(1.0));
    }

    #[test]
    fn audio_queue_is_capped_and_rhai_blocks_runaway_arrays() {
        let p = temp_script(
            "caps",
            "fn on_init() {}
fn on_tick() { for i in 0..400 { play_sfx(\"jump\"); } }",
        );
        let mut w = EngineWorld::from_scene(&SceneFile::default()).unwrap();
        let mut phys = PhysicsWorld::from_engine_world(&mut w);
        let mut rt = ScriptRuntime::new(Some(p.clone())).unwrap();
        rt.run_tick(&mut w, &mut phys);
        let _ = std::fs::remove_file(&p);
        assert_eq!(w.audio_queue.len(), 256);

        let p2 = temp_script(
            "oom",
            "fn on_init() {}
fn on_tick() { let a = []; for i in 0..5000 { a += i; } }",
        );
        let mut w2 = EngineWorld::from_scene(&SceneFile::default()).unwrap();
        let mut phys2 = PhysicsWorld::from_engine_world(&mut w2);
        let mut rt2 = ScriptRuntime::new(Some(p2.clone())).unwrap();
        rt2.run_tick(&mut w2, &mut phys2);
        let _ = std::fs::remove_file(&p2);
        assert!(rt2.last_error.is_some());
    }
}
