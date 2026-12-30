use anyhow::{anyhow, Result};
use bevy_ecs::prelude::*;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

use crate::components::{
    Bob, Collider, Material, MeshShape, Name, Patrol, PointLight, RigidBody, Spin, Tags, Transform,
};
use crate::runtime::{AudioEvent, CollisionEvent, GameVars, HudState, InputState, ParticleSystem};
use crate::scene::{
    CameraDef, EntityDef, EnvironmentDef, LightDef, MaterialDef, PhysicsDef, SceneFile,
    SceneMetadata,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntitySnapshot {
    pub name: String,
    pub tags: Vec<String>,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    pub mesh: Option<MeshShape>,
    pub has_physics: bool,
    pub has_point_light: bool,
    pub body_type: Option<String>,
    pub velocity: Option<[f32; 3]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldSnapshot {
    pub scene_name: String,
    pub tick: u64,
    pub sim_time_sec: f64,
    pub state_hash: String,
    pub entity_count: usize,
    pub dynamic_count: usize,
    pub point_light_count: usize,
    pub particle_count: usize,
    pub camera: CameraDef,
    pub vars: GameVars,
    pub hud: HudState,
    pub entities: Vec<EntitySnapshot>,
}

pub struct EngineWorld {
    pub ecs: World,
    pub name_index: HashMap<String, Entity>,
    pub metadata: SceneMetadata,
    pub camera: CameraDef,
    pub light: LightDef,
    pub environment: EnvironmentDef,
    pub tick: u64,
    pub input: InputState,
    pub particles: ParticleSystem,
    pub hud: HudState,
    pub vars: GameVars,
    pub collision_events: Vec<CollisionEvent>,
    pub audio_queue: Vec<AudioEvent>,
    /// Full physics rebuild flag (used only on scene reset or explicit transform overrides).
    pub physics_dirty: bool,
    /// Incremental queues so spawning/deleting entities never nukes Rapier's solver cache.
    pub physics_added: Vec<Entity>,
    pub physics_removed: Vec<Entity>,
}

impl EngineWorld {
    pub fn from_scene(scene: &SceneFile) -> Result<Self> {
        let report = scene.validate();
        if !report.valid {
            let msgs: Vec<String> = report
                .issues
                .iter()
                .filter(|i| i.severity == "error")
                .map(|i| format!("{}: {}", i.path, i.message))
                .collect();
            return Err(anyhow!("Scene validation failed: {}", msgs.join("; ")));
        }

        let mut world = Self {
            ecs: World::new(),
            name_index: HashMap::with_capacity(scene.entities.len()),
            metadata: scene.scene.clone(),
            camera: scene.camera.clone(),
            light: scene.light.clone(),
            environment: scene.environment.clone(),
            tick: 0,
            input: InputState::default(),
            particles: ParticleSystem::new(),
            hud: HudState::default(),
            vars: GameVars::default(),
            collision_events: Vec::new(),
            audio_queue: Vec::new(),
            physics_dirty: false,
            physics_added: Vec::new(),
            physics_removed: Vec::new(),
        };

        for def in &scene.entities {
            world.spawn_def(def.clone());
        }
        // Initial physics world is built via PhysicsWorld::from_engine_world
        world.physics_added.clear();
        world.physics_dirty = false;

        Ok(world)
    }

    pub fn load_scene(path: impl AsRef<Path>) -> Result<Self> {
        let scene = SceneFile::load(path)?;
        Self::from_scene(&scene)
    }

    pub fn fixed_dt(&self) -> f32 {
        1.0 / (self.metadata.tick_hz.max(1) as f32)
    }

    pub fn spawn_def(&mut self, def: EntityDef) -> Entity {
        let entity_name = def.name.clone();
        let transform =
            Transform::from_pos_rot_scale(Vec3::from_array(def.position), def.rotation_deg, def.scale);
        let mut e = self.ecs.spawn((Name(def.name), Tags(def.tags), transform));
        let mut has_physics = false;
        if let Some(mesh) = def.mesh {
            let mat = def.material.unwrap_or_default();
            if let Some(ph) = def.physics {
                let (rb, col) = ph.into_body_and_collider(Some(&mesh));
                e.insert(rb);
                if let Some(c) = col {
                    e.insert(c);
                }
                has_physics = true;
            }
            e.insert(mesh);
            e.insert(Material::from(mat));
        } else {
            if let Some(mat) = def.material {
                e.insert(Material::from(mat));
            }
            if let Some(ph) = def.physics {
                let (rb, col) = ph.into_body_and_collider(None);
                e.insert(rb);
                if let Some(c) = col {
                    e.insert(c);
                }
                has_physics = true;
            }
        }
        if let Some(pl) = def.point_light {
            e.insert(pl);
        }
        if let Some(spin) = def.spin {
            e.insert(spin);
        }
        if let Some(bob) = def.bob {
            e.insert(bob);
        }
        if let Some(patrol) = def.patrol {
            e.insert(patrol);
        }
        let id = e.id();
        self.name_index.insert(entity_name, id);
        if has_physics {
            self.physics_added.push(id);
        }
        id
    }

    /// O(1) lookup via maintained name index.
    pub fn find_entity(&mut self, name: &str) -> Option<Entity> {
        if let Some(&e) = self.name_index.get(name) {
            if self.ecs.entities().contains(e) {
                return Some(e);
            }
            self.name_index.remove(name);
        }
        None
    }

    pub fn entities_with_tag(&mut self, tag: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut q = self.ecs.query::<(&Name, &Tags)>();
        for (name, tags) in q.iter(&self.ecs) {
            if tags.0.iter().any(|t| t == tag) {
                out.push(name.0.clone());
            }
        }
        out.sort();
        out
    }

    pub fn delete_entity_by_name(&mut self, name: &str) -> bool {
        if let Some(e) = self.find_entity(name) {
            let had_physics = self.ecs.get::<RigidBody>(e).is_some();
            self.name_index.remove(name);
            self.ecs.despawn(e);
            if had_physics {
                self.physics_removed.push(e);
            }
            // Cancel any pending add for an entity deleted in the same tick
            self.physics_added.retain(|&id| id != e);
            true
        } else {
            false
        }
    }

    pub fn step_procedural_components(&mut self, dt: f32) {
        let time = (self.tick as f32) * dt;
        let mut q = self
            .ecs
            .query::<(&mut Transform, Option<&Spin>, Option<&Bob>, Option<&Patrol>)>();
        for (mut tf, spin, bob, patrol) in q.iter_mut(&mut self.ecs) {
            if let Some(s) = spin {
                let axis = Vec3::from_array(s.axis).normalize_or_zero();
                if axis.length_squared() > 0.0 {
                    let angle = s.speed_deg.to_radians() * dt;
                    tf.rotation = (Quat::from_axis_angle(axis, angle) * tf.rotation).normalize();
                }
            }
            if let Some(b) = bob {
                tf.position.y =
                    b.base_y + (time * b.frequency * std::f32::consts::TAU).sin() * b.amplitude;
            }
            if let Some(p) = patrol {
                let a = Vec3::from_array(p.point_a);
                let b = Vec3::from_array(p.point_b);
                let t = ((time * p.speed).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                tf.position = a.lerp(b, t);
            }
        }
        self.particles.step(dt);

        // Update follow camera smoothly if configured
        if let Some(follow_name) = self.camera.follow_entity.clone() {
            if let Some(e) = self.find_entity(&follow_name) {
                if let Some(tf) = self.ecs.get::<Transform>(e) {
                    let offset = Vec3::from_array(self.camera.follow_offset);
                    let desired_pos = tf.position + offset;
                    let cur = Vec3::from_array(self.camera.position);
                    let blended = cur.lerp(desired_pos, (dt * 7.0).clamp(0.0, 1.0));
                    self.camera.position = [blended.x, blended.y, blended.z];
                    self.camera.target = [tf.position.x, tf.position.y + 0.6, tf.position.z];
                }
            }
        }
    }

    /// Deterministic FNV-1a hash of tick, entity names, quantized transforms/scales/velocities.
    /// Explicitly tags non-finite values so NaN/Inf can never collide with zero!
    pub fn state_hash(&mut self) -> String {
        type HashRow = (String, [i64; 3], [i64; 4], [i64; 3], [i64; 3]);
        let mut rows: Vec<HashRow> = Vec::new();
        let mut q = self.ecs.query::<(&Name, &Transform, Option<&RigidBody>)>();
        for (name, tf, rb) in q.iter(&self.ecs) {
            let p = [q_f32(tf.position.x), q_f32(tf.position.y), q_f32(tf.position.z)];
            let r = [
                q_f32(tf.rotation.x),
                q_f32(tf.rotation.y),
                q_f32(tf.rotation.z),
                q_f32(tf.rotation.w),
            ];
            let s = [q_f32(tf.scale.x), q_f32(tf.scale.y), q_f32(tf.scale.z)];
            let v = if let Some(b) = rb {
                [
                    q_f32(b.linear_velocity[0]),
                    q_f32(b.linear_velocity[1]),
                    q_f32(b.linear_velocity[2]),
                ]
            } else {
                [0; 3]
            };
            rows.push((name.0.clone(), p, r, s, v));
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));

        let mut h: u64 = 0xcbf29ce484222325;
        let prime: u64 = 0x100000001b3;
        for b in self.tick.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(prime);
        }
        for (name, p, r, s, v) in rows {
            for b in name.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(prime);
            }
            for x in p.into_iter().chain(r).chain(s).chain(v) {
                for b in x.to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(prime);
                }
            }
        }
        format!("{h:016x}")
    }

    pub fn snapshot(&mut self) -> WorldSnapshot {
        let mut entities = Vec::new();
        let mut dynamic_count = 0;
        let mut point_light_count = 0;
        let mut q = self.ecs.query::<(
            &Name,
            Option<&Tags>,
            &Transform,
            Option<&MeshShape>,
            Option<&RigidBody>,
            Option<&PointLight>,
        )>();
        for (name, tags, tf, mesh, rb, pl) in q.iter(&self.ecs) {
            if let Some(b) = rb {
                if b.body_type == crate::components::BodyType::Dynamic {
                    dynamic_count += 1;
                }
            }
            if pl.is_some() {
                point_light_count += 1;
            }
            entities.push(EntitySnapshot {
                name: name.0.clone(),
                tags: tags.map(|t| t.0.clone()).unwrap_or_default(),
                position: [round3(tf.position.x), round3(tf.position.y), round3(tf.position.z)],
                rotation_deg: {
                    let e = tf.to_euler_deg();
                    [round3(e[0]), round3(e[1]), round3(e[2])]
                },
                scale: [round3(tf.scale.x), round3(tf.scale.y), round3(tf.scale.z)],
                mesh: mesh.cloned(),
                has_physics: rb.is_some(),
                has_point_light: pl.is_some(),
                body_type: rb.map(|b| format!("{:?}", b.body_type).to_ascii_lowercase()),
                velocity: rb.map(|b| {
                    [
                        round3(b.linear_velocity[0]),
                        round3(b.linear_velocity[1]),
                        round3(b.linear_velocity[2]),
                    ]
                }),
            });
        }
        entities.sort_by(|a, b| a.name.cmp(&b.name));
        let state_hash = self.state_hash();
        WorldSnapshot {
            scene_name: self.metadata.name.clone(),
            tick: self.tick,
            sim_time_sec: (self.tick as f64) / (self.metadata.tick_hz.max(1) as f64),
            state_hash,
            entity_count: entities.len(),
            dynamic_count,
            point_light_count,
            particle_count: self.particles.particles.len(),
            camera: self.camera.clone(),
            vars: self.vars.clone(),
            hud: self.hud.clone(),
            entities,
        }
    }

    pub fn to_scene_file(&mut self) -> SceneFile {
        let mut defs = Vec::new();
        let mut q = self.ecs.query::<(
            &Name,
            Option<&Tags>,
            &Transform,
            Option<&MeshShape>,
            Option<&Material>,
            Option<&RigidBody>,
            Option<&Collider>,
            Option<&PointLight>,
            Option<&Spin>,
            Option<&Bob>,
            Option<&Patrol>,
        )>();
        for (name, tags, tf, mesh, mat, rb, col, pl, spin, bob, patrol) in q.iter(&self.ecs) {
            defs.push(EntityDef {
                name: name.0.clone(),
                tags: tags.map(|t| t.0.clone()).unwrap_or_default(),
                position: [round3(tf.position.x), round3(tf.position.y), round3(tf.position.z)],
                rotation_deg: {
                    let e = tf.to_euler_deg();
                    [round3(e[0]), round3(e[1]), round3(e[2])]
                },
                scale: [round3(tf.scale.x), round3(tf.scale.y), round3(tf.scale.z)],
                mesh: mesh.cloned(),
                material: mat.map(MaterialDef::from),
                physics: rb.map(|b| PhysicsDef {
                    body: b.body_type,
                    mass: b.mass,
                    restitution: b.restitution,
                    friction: b.friction,
                    linear_velocity: b.linear_velocity,
                    angular_velocity: b.angular_velocity,
                    linear_damping: b.linear_damping,
                    angular_damping: b.angular_damping,
                    gravity_scale: b.gravity_scale,
                    sensor: b.sensor,
                    lock_rotation: b.lock_rotation,
                    collider: col.copied(),
                }),
                point_light: pl.copied(),
                spin: spin.copied(),
                bob: bob.copied(),
                patrol: patrol.cloned(),
            });
        }
        defs.sort_by(|a, b| a.name.cmp(&b.name));
        SceneFile {
            scene: self.metadata.clone(),
            camera: self.camera.clone(),
            light: self.light.clone(),
            environment: self.environment.clone(),
            entities: defs,
        }
    }
}

/// Quantize f32 to fixed-point i64, using distinct sentinels for NaN/±Inf.
fn q_f32(v: f32) -> i64 {
    if v.is_nan() {
        i64::MIN + 1
    } else if v.is_infinite() {
        if v.is_sign_positive() { i64::MAX - 1 } else { i64::MIN + 2 }
    } else {
        (v * 1000.0).round() as i64
    }
}

fn round3(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn basic_entity(name: &str, pos: [f32; 3]) -> EntityDef {
        EntityDef {
            name: name.into(),
            tags: vec!["prop".into()],
            position: pos,
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
            mesh: Some(MeshShape::Box { size: [1.0; 3] }),
            material: None,
            physics: None,
            point_light: None,
            spin: None,
            bob: None,
            patrol: None,
        }
    }

    #[test]
    fn scene_validation_catches_duplicate_names() {
        let mut s = SceneFile::default();
        s.entities.push(basic_entity("dup", [0.0; 3]));
        s.entities.push(basic_entity("dup", [1.0; 3]));
        let report = s.validate();
        assert!(!report.valid);
    }

    #[test]
    fn state_hash_is_deterministic() {
        let mut s = SceneFile::default();
        s.entities.push(basic_entity("cube", [1.0, 2.0, 3.0]));
        let mut w1 = EngineWorld::from_scene(&s).unwrap();
        let mut w2 = EngineWorld::from_scene(&s).unwrap();
        assert_eq!(w1.state_hash(), w2.state_hash());
    }

    #[test]
    fn name_index_tracks_spawn_and_delete() {
        let mut w = EngineWorld::from_scene(&SceneFile::default()).unwrap();
        let e = w.spawn_def(basic_entity("hero", [0.0, 1.0, 0.0]));
        assert_eq!(w.find_entity("hero"), Some(e));
        assert!(w.delete_entity_by_name("hero"));
        assert_eq!(w.find_entity("hero"), None);
        assert!(!w.delete_entity_by_name("hero"));
    }

    #[test]
    fn state_hash_distinguishes_nan_scale_and_tick() {
        let mut s = SceneFile::default();
        s.entities.push(basic_entity("cube", [0.0; 3]));
        let mut w1 = EngineWorld::from_scene(&s).unwrap();
        let h_zero = w1.state_hash();

        w1.tick = 1;
        assert_ne!(w1.state_hash(), h_zero);

        w1.tick = 0;
        let e = w1.find_entity("cube").unwrap();
        w1.ecs.get_mut::<Transform>(e).unwrap().scale = Vec3::new(2.0, 1.0, 1.0);
        assert_ne!(w1.state_hash(), h_zero);

        w1.ecs.get_mut::<Transform>(e).unwrap().scale = Vec3::ONE;
        w1.ecs.get_mut::<Transform>(e).unwrap().position.x = f32::NAN;
        assert_ne!(w1.state_hash(), h_zero);
    }
}
