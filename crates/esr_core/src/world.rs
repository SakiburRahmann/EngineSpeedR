use anyhow::{anyhow, Result};
use bevy_ecs::prelude::*;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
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
    pub physics_dirty: bool,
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
        };

        for def in &scene.entities {
            world.spawn_def(def.clone());
        }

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
        let transform =
            Transform::from_pos_rot_scale(Vec3::from_array(def.position), def.rotation_deg, def.scale);
        let mut e = self.ecs.spawn((Name(def.name), Tags(def.tags), transform));
        if let Some(mesh) = def.mesh {
            let mat = def.material.unwrap_or_default();
            if let Some(ph) = def.physics {
                let (rb, col) = ph.into_body_and_collider(Some(&mesh));
                e.insert(rb);
                if let Some(c) = col {
                    e.insert(c);
                }
                self.physics_dirty = true;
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
                self.physics_dirty = true;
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
        e.id()
    }

    pub fn find_entity(&mut self, name: &str) -> Option<Entity> {
        let mut q = self.ecs.query::<(Entity, &Name)>();
        q.iter(&self.ecs)
            .find(|(_, n)| n.0 == name)
            .map(|(e, _)| e)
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
            self.ecs.despawn(e);
            self.physics_dirty = true;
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

    /// Deterministic FNV-1a hash of all entity names and quantized transforms/velocities.
    pub fn state_hash(&mut self) -> String {
        let mut rows: Vec<(String, [i64; 3], [i64; 4], [i64; 3])> = Vec::new();
        let mut q = self.ecs.query::<(&Name, &Transform, Option<&RigidBody>)>();
        for (name, tf, rb) in q.iter(&self.ecs) {
            let p = [
                (tf.position.x * 1000.0).round() as i64,
                (tf.position.y * 1000.0).round() as i64,
                (tf.position.z * 1000.0).round() as i64,
            ];
            let r = [
                (tf.rotation.x * 1000.0).round() as i64,
                (tf.rotation.y * 1000.0).round() as i64,
                (tf.rotation.z * 1000.0).round() as i64,
                (tf.rotation.w * 1000.0).round() as i64,
            ];
            let v = if let Some(b) = rb {
                [
                    (b.linear_velocity[0] * 1000.0).round() as i64,
                    (b.linear_velocity[1] * 1000.0).round() as i64,
                    (b.linear_velocity[2] * 1000.0).round() as i64,
                ]
            } else {
                [0; 3]
            };
            rows.push((name.0.clone(), p, r, v));
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));

        let mut h: u64 = 0xcbf29ce484222325;
        let prime: u64 = 0x100000001b3;
        for (name, p, r, v) in rows {
            for b in name.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(prime);
            }
            for x in p.into_iter().chain(r).chain(v) {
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

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_validation_catches_duplicate_names() {
        let mut s = SceneFile::default();
        s.entities.push(EntityDef {
            name: "dup".into(),
            tags: vec![],
            position: [0.0; 3],
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
            mesh: Some(MeshShape::Box { size: [1.0; 3] }),
            material: None,
            physics: None,
            point_light: None,
            spin: None,
            bob: None,
            patrol: None,
        });
        s.entities.push(s.entities[0].clone());
        let report = s.validate();
        assert!(!report.valid);
    }

    #[test]
    fn state_hash_is_deterministic() {
        let mut s = SceneFile::default();
        s.entities.push(EntityDef {
            name: "cube".into(),
            tags: vec!["prop".into()],
            position: [1.0, 2.0, 3.0],
            rotation_deg: [0.0, 45.0, 0.0],
            scale: [1.0; 3],
            mesh: Some(MeshShape::Box { size: [1.0; 3] }),
            material: None,
            physics: None,
            point_light: None,
            spin: None,
            bob: None,
            patrol: None,
        });
        let mut w1 = EngineWorld::from_scene(&s).unwrap();
        let mut w2 = EngineWorld::from_scene(&s).unwrap();
        assert_eq!(w1.state_hash(), w2.state_hash());
    }
}
