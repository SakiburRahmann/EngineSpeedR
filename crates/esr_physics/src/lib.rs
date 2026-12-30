use bevy_ecs::prelude::Entity;
use esr_core::{
    BodyType, Collider, CollisionEvent, EngineWorld, MeshShape, Name, RigidBody, Transform,
};
use glam::{Quat, Vec3};
use rapier3d::crossbeam::channel;
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RaycastHit {
    pub entity: String,
    pub distance: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
}

pub struct PhysicsWorld {
    gravity: Vector<Real>,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    island_manager: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    rigid_body_set: RigidBodySet,
    collider_set: ColliderSet,
    impulse_joint_set: ImpulseJointSet,
    multibody_joint_set: MultibodyJointSet,
    ccd_solver: CCDSolver,
    query_pipeline: QueryPipeline,
    col_tx: channel::Sender<rapier3d::prelude::CollisionEvent>,
    col_rx: channel::Receiver<rapier3d::prelude::CollisionEvent>,
    frc_tx: channel::Sender<ContactForceEvent>,
    frc_rx: channel::Receiver<ContactForceEvent>,
    entity_to_body: HashMap<Entity, RigidBodyHandle>,
    body_to_entity: HashMap<RigidBodyHandle, Entity>,
    collider_to_entity: HashMap<ColliderHandle, Entity>,
    entity_to_collider: HashMap<Entity, ColliderHandle>,
}

impl PhysicsWorld {
    pub fn from_engine_world(world: &mut EngineWorld) -> Self {
        let g = world.metadata.gravity;
        let (col_tx, col_rx) = channel::unbounded();
        let (frc_tx, frc_rx) = channel::unbounded();
        let mut pw = Self {
            gravity: vector![g[0], g[1], g[2]],
            integration_parameters: IntegrationParameters {
                dt: world.fixed_dt(),
                ..Default::default()
            },
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set: RigidBodySet::new(),
            collider_set: ColliderSet::new(),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            query_pipeline: QueryPipeline::new(),
            col_tx,
            col_rx,
            frc_tx,
            frc_rx,
            entity_to_body: HashMap::new(),
            body_to_entity: HashMap::new(),
            collider_to_entity: HashMap::new(),
            entity_to_collider: HashMap::new(),
        };
        pw.sync_from_ecs(world);
        pw.query_pipeline.update(&pw.collider_set);
        pw
    }

    fn insert_entity_body(
        &mut self,
        entity: Entity,
        tf: &Transform,
        rb: &RigidBody,
        col: Option<&Collider>,
        mesh: Option<&MeshShape>,
    ) {
        if self.entity_to_body.contains_key(&entity) {
            return;
        }
        let rot = nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
            tf.rotation.w,
            tf.rotation.x,
            tf.rotation.y,
            tf.rotation.z,
        ));
        let iso = Isometry::from_parts(
            Translation::new(tf.position.x, tf.position.y, tf.position.z),
            rot,
        );
        let target_mass = rb.mass.max(0.001);
        let mut builder = match rb.body_type {
            BodyType::Static => RigidBodyBuilder::fixed(),
            BodyType::Dynamic => RigidBodyBuilder::dynamic()
                .linvel(vector![
                    rb.linear_velocity[0],
                    rb.linear_velocity[1],
                    rb.linear_velocity[2]
                ])
                .angvel(vector![
                    rb.angular_velocity[0],
                    rb.angular_velocity[1],
                    rb.angular_velocity[2]
                ])
                .linear_damping(rb.linear_damping)
                .angular_damping(rb.angular_damping)
                .gravity_scale(rb.gravity_scale)
                .additional_mass(if col.is_none() && mesh.is_none() { target_mass } else { 0.0 }),
            BodyType::Kinematic => RigidBodyBuilder::kinematic_position_based(),
        };
        if rb.lock_rotation {
            builder = builder.lock_rotations();
        }
        let handle = self.rigid_body_set.insert(builder.position(iso).build());
        self.entity_to_body.insert(entity, handle);
        self.body_to_entity.insert(handle, entity);

        let effective_col = col.copied().or_else(|| mesh.map(Collider::from_mesh));
        if let Some(c) = effective_col {
            let sx = tf.scale.x.abs().max(0.01);
            let sy = tf.scale.y.abs().max(0.01);
            let sz = tf.scale.z.abs().max(0.01);
            let cb = match c {
                Collider::Box { half_extents } => ColliderBuilder::cuboid(
                    (half_extents[0].abs() * sx).max(0.01),
                    (half_extents[1].abs() * sy).max(0.01),
                    (half_extents[2].abs() * sz).max(0.01),
                ),
                Collider::Sphere { radius } => {
                    ColliderBuilder::ball((radius.abs() * sx.max(sy).max(sz)).max(0.01))
                }
                Collider::Cylinder {
                    half_height,
                    radius,
                } => ColliderBuilder::cylinder(
                    (half_height.abs() * sy).max(0.01),
                    (radius.abs() * sx.max(sz)).max(0.01),
                ),
            };
            let cb = if rb.body_type == BodyType::Dynamic {
                // Exact requested mass + shape-accurate rotational inertia (never volume*density inflation).
                cb.mass(target_mass)
            } else {
                cb.density(1.0)
            };
            let c_handle = self.collider_set.insert_with_parent(
                cb.restitution(rb.restitution)
                    .friction(rb.friction)
                    .sensor(rb.sensor)
                    .active_events(ActiveEvents::COLLISION_EVENTS)
                    .build(),
                handle,
                &mut self.rigid_body_set,
            );
            self.collider_to_entity.insert(c_handle, entity);
            self.entity_to_collider.insert(entity, c_handle);
            if rb.body_type == BodyType::Dynamic {
                if let Some(body) = self.rigid_body_set.get_mut(handle) {
                    body.recompute_mass_properties_from_colliders(&self.collider_set);
                }
            }
        }
    }

    pub fn remove_entity_body(&mut self, entity: Entity) {
        if let Some(col_h) = self.entity_to_collider.remove(&entity) {
            self.collider_to_entity.remove(&col_h);
        }
        if let Some(body_h) = self.entity_to_body.remove(&entity) {
            self.body_to_entity.remove(&body_h);
            self.rigid_body_set.remove(
                body_h,
                &mut self.island_manager,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                true,
            );
        }
    }

    /// Apply only spawned/despawned physics entities without rebuilding the whole Rapier world.
    pub fn sync_incremental(&mut self, world: &mut EngineWorld) {
        if world.physics_dirty {
            self.sync_from_ecs(world);
            return;
        }
        let mut changed = false;
        let removed: Vec<Entity> = std::mem::take(&mut world.physics_removed);
        for e in removed {
            self.remove_entity_body(e);
            changed = true;
        }
        let added: Vec<Entity> = std::mem::take(&mut world.physics_added);
        for e in added {
            if !world.ecs.entities().contains(e) {
                continue;
            }
            let data = (
                world.ecs.get::<Transform>(e).copied(),
                world.ecs.get::<RigidBody>(e).cloned(),
                world.ecs.get::<Collider>(e).copied(),
                world.ecs.get::<MeshShape>(e).cloned(),
            );
            if let (Some(tf), Some(rb), col, mesh) = data {
                self.insert_entity_body(e, &tf, &rb, col.as_ref(), mesh.as_ref());
                changed = true;
            }
        }
        if changed {
            self.query_pipeline.update(&self.collider_set);
        }
    }

    pub fn sync_from_ecs(&mut self, world: &mut EngineWorld) {
        self.rigid_body_set = RigidBodySet::new();
        self.collider_set = ColliderSet::new();
        self.island_manager = IslandManager::new();
        self.broad_phase = DefaultBroadPhase::new();
        self.narrow_phase = NarrowPhase::new();
        self.impulse_joint_set = ImpulseJointSet::new();
        self.multibody_joint_set = MultibodyJointSet::new();
        self.entity_to_body.clear();
        self.body_to_entity.clear();
        self.collider_to_entity.clear();
        self.entity_to_collider.clear();

        let g = world.metadata.gravity;
        self.gravity = vector![g[0], g[1], g[2]];
        self.integration_parameters.dt = world.fixed_dt();

        let mut to_insert = Vec::new();
        let mut q = world
            .ecs
            .query::<(Entity, &Transform, &RigidBody, Option<&Collider>, Option<&MeshShape>)>();
        for (entity, tf, rb, col, mesh) in q.iter(&world.ecs) {
            to_insert.push((entity, *tf, rb.clone(), col.copied(), mesh.cloned()));
        }
        for (entity, tf, rb, col, mesh) in to_insert {
            self.insert_entity_body(entity, &tf, &rb, col.as_ref(), mesh.as_ref());
        }
        self.query_pipeline.update(&self.collider_set);
        world.physics_dirty = false;
        world.physics_added.clear();
        world.physics_removed.clear();
    }

    pub fn body_mass(&self, entity: Entity) -> Option<f32> {
        let &handle = self.entity_to_body.get(&entity)?;
        Some(self.rigid_body_set.get(handle)?.mass())
    }

    pub fn body_handle(&self, entity: Entity) -> Option<RigidBodyHandle> {
        self.entity_to_body.get(&entity).copied()
    }

    pub fn step(&mut self, world: &mut EngineWorld) {
        self.sync_incremental(world);
        let dt = world.fixed_dt();
        self.integration_parameters.dt = dt;
        world.step_procedural_components(dt);
        world.collision_events.clear();

        // Drain any stale events left over from earlier ticks
        while self.col_rx.try_recv().is_ok() {}
        while self.frc_rx.try_recv().is_ok() {}

        // Push kinematic transforms into Rapier
        {
            let mut q = world.ecs.query::<(Entity, &Transform, &RigidBody)>();
            for (entity, tf, rb) in q.iter(&world.ecs) {
                if rb.body_type != BodyType::Kinematic {
                    continue;
                }
                if let Some(&handle) = self.entity_to_body.get(&entity) {
                    if let Some(body) = self.rigid_body_set.get_mut(handle) {
                        let rot = nalgebra::UnitQuaternion::from_quaternion(
                            nalgebra::Quaternion::new(
                                tf.rotation.w,
                                tf.rotation.x,
                                tf.rotation.y,
                                tf.rotation.z,
                            ),
                        );
                        body.set_next_kinematic_position(Isometry::from_parts(
                            Translation::new(tf.position.x, tf.position.y, tf.position.z),
                            rot,
                        ));
                    }
                }
            }
        }

        // Reuse persistent crossbeam channels (Arc refcount clone, zero heap channel alloc per tick)
        let event_handler = ChannelEventCollector::new(self.col_tx.clone(), self.frc_tx.clone());
        let physics_hooks = ();

        self.physics_pipeline.step(
            &self.gravity,
            &self.integration_parameters,
            &mut self.island_manager,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.rigid_body_set,
            &mut self.collider_set,
            &mut self.impulse_joint_set,
            &mut self.multibody_joint_set,
            &mut self.ccd_solver,
            Some(&mut self.query_pipeline),
            &physics_hooks,
            &event_handler,
        );

        // Collect started collision/sensor events
        while let Ok(ev) = self.col_rx.try_recv() {
            if let rapier3d::prelude::CollisionEvent::Started(c1, c2, flags) = ev {
                if let (Some(&e1), Some(&e2)) = (
                    self.collider_to_entity.get(&c1),
                    self.collider_to_entity.get(&c2),
                ) {
                    if world.collision_events.len() < 1024 {
                        let n1 = world
                            .ecs
                            .get::<Name>(e1)
                            .map(|n| n.0.clone())
                            .unwrap_or_default();
                        let n2 = world
                            .ecs
                            .get::<Name>(e2)
                            .map(|n| n.0.clone())
                            .unwrap_or_default();
                        world.collision_events.push(CollisionEvent {
                            a: n1,
                            b: n2,
                            sensor: flags.contains(CollisionEventFlags::SENSOR),
                        });
                    }
                }
            }
        }

        // Pull dynamic transforms and velocities back into ECS
        let mut q = world.ecs.query::<(Entity, &mut Transform, &mut RigidBody)>();
        for (entity, mut tf, mut rb) in q.iter_mut(&mut world.ecs) {
            if rb.body_type != BodyType::Dynamic {
                continue;
            }
            if let Some(&handle) = self.entity_to_body.get(&entity) {
                if let Some(body) = self.rigid_body_set.get(handle) {
                    if body.is_sleeping() {
                        continue;
                    }
                    let pos = body.translation();
                    let rot = body.rotation();
                    let lv = body.linvel();
                    let av = body.angvel();
                    tf.position = Vec3::new(pos.x, pos.y, pos.z);
                    tf.rotation = Quat::from_xyzw(rot.i, rot.j, rot.k, rot.w).normalize();
                    rb.linear_velocity = [lv.x, lv.y, lv.z];
                    rb.angular_velocity = [av.x, av.y, av.z];
                }
            }
        }

        world.tick += 1;
    }

    pub fn step_n(&mut self, world: &mut EngineWorld, ticks: u64) {
        for _ in 0..ticks {
            self.step(world);
        }
    }

    pub fn apply_impulse(&mut self, entity: Entity, impulse: [f32; 3]) -> bool {
        if let Some(&handle) = self.entity_to_body.get(&entity) {
            if let Some(body) = self.rigid_body_set.get_mut(handle) {
                body.apply_impulse(vector![impulse[0], impulse[1], impulse[2]], true);
                return true;
            }
        }
        false
    }

    pub fn set_linear_velocity(&mut self, entity: Entity, vel: [f32; 3]) -> bool {
        if let Some(&handle) = self.entity_to_body.get(&entity) {
            if let Some(body) = self.rigid_body_set.get_mut(handle) {
                body.set_linvel(vector![vel[0], vel[1], vel[2]], true);
                return true;
            }
        }
        false
    }

    pub fn set_position(&mut self, entity: Entity, pos: [f32; 3]) -> bool {
        if let Some(&handle) = self.entity_to_body.get(&entity) {
            if let Some(body) = self.rigid_body_set.get_mut(handle) {
                body.set_translation(vector![pos[0], pos[1], pos[2]], true);
                body.set_linvel(vector![0.0, 0.0, 0.0], true);
                return true;
            }
        }
        false
    }

    pub fn raycast(
        &self,
        world: &EngineWorld,
        origin: [f32; 3],
        direction: [f32; 3],
        max_toi: f32,
    ) -> Option<RaycastHit> {
        let dir = Vec3::from_array(direction).normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        let ray = Ray::new(
            point![origin[0], origin[1], origin[2]],
            vector![dir.x, dir.y, dir.z],
        );
        let (col_handle, inter) = self.query_pipeline.cast_ray_and_get_normal(
            &self.rigid_body_set,
            &self.collider_set,
            &ray,
            max_toi,
            true,
            QueryFilter::default(),
        )?;
        let hit_pt = ray.point_at(inter.time_of_impact);
        let entity = self.collider_to_entity.get(&col_handle).copied()?;
        let name = world
            .ecs
            .get::<Name>(entity)
            .map(|n| n.0.clone())
            .unwrap_or_else(|| format!("{entity:?}"));
        Some(RaycastHit {
            entity: name,
            distance: inter.time_of_impact,
            point: [hit_pt.x, hit_pt.y, hit_pt.z],
            normal: [inter.normal.x, inter.normal.y, inter.normal.z],
        })
    }

    /// Ground check that always excludes sensor triggers (prevents mid-air jumps inside pickups).
    pub fn is_grounded(&self, world: &EngineWorld, entity: Entity, probe_dist: f32) -> bool {
        let Some(tf) = world.ecs.get::<Transform>(entity) else {
            return false;
        };
        let exclude = self.entity_to_body.get(&entity).copied();
        let ray = Ray::new(
            point![tf.position.x, tf.position.y, tf.position.z],
            vector![0.0, -1.0, 0.0],
        );
        let mut filter = QueryFilter::default().exclude_sensors();
        if let Some(h) = exclude {
            filter = filter.exclude_rigid_body(h);
        }
        self.query_pipeline
            .cast_ray(&self.rigid_body_set, &self.collider_set, &ray, probe_dist, true, filter)
            .is_some()
    }

    /// Compute ground probe distance automatically from the entity's actual collider bottom + tolerance.
    pub fn is_grounded_auto(&self, world: &EngineWorld, entity: Entity) -> bool {
        let Some(tf) = world.ecs.get::<Transform>(entity) else {
            return false;
        };
        let sy = tf.scale.y.abs().max(0.01);
        let max_s = tf.scale.x.abs().max(sy).max(tf.scale.z.abs()).max(0.01);
        let half_h = if let Some(col) = world.ecs.get::<Collider>(entity) {
            match *col {
                Collider::Box { half_extents } => half_extents[1].abs() * sy,
                Collider::Sphere { radius } => radius.abs() * max_s,
                Collider::Cylinder { half_height, .. } => half_height.abs() * sy,
            }
        } else if let Some(mesh) = world.ecs.get::<MeshShape>(entity) {
            match mesh {
                MeshShape::Box { size } => size[1].abs() * 0.5 * sy,
                MeshShape::Sphere { radius } => radius.abs() * max_s,
                MeshShape::Cylinder { height, .. } => height.abs() * 0.5 * sy,
                MeshShape::Plane { .. } => 0.05,
                MeshShape::Gltf { .. } => 0.5 * sy,
            }
        } else {
            0.5
        };
        self.is_grounded(world, entity, half_h + 0.14)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use esr_core::{EntityDef, PhysicsDef, SceneFile};

    fn box_entity(name: &str, pos: [f32; 3], size: [f32; 3], body: BodyType, mass: f32, sensor: bool) -> EntityDef {
        EntityDef {
            name: name.into(),
            tags: vec![],
            position: pos,
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
            mesh: Some(MeshShape::Box { size }),
            material: None,
            physics: Some(PhysicsDef {
                body,
                mass,
                sensor,
                restitution: 0.2,
                ..Default::default()
            }),
            point_light: None,
            spin: None,
            bob: None,
            patrol: None,
        }
    }

    #[test]
    fn falling_box_is_deterministic_and_hits_floor() {
        let mut s = SceneFile::default();
        s.entities.push(box_entity("floor", [0.0, -0.5, 0.0], [20.0, 1.0, 20.0], BodyType::Static, 1.0, false));
        s.entities.push(box_entity("crate", [0.0, 5.0, 0.0], [1.0; 3], BodyType::Dynamic, 1.0, false));

        let mut w1 = EngineWorld::from_scene(&s).unwrap();
        let mut p1 = PhysicsWorld::from_engine_world(&mut w1);
        p1.step_n(&mut w1, 180);

        let mut w2 = EngineWorld::from_scene(&s).unwrap();
        let mut p2 = PhysicsWorld::from_engine_world(&mut w2);
        p2.step_n(&mut w2, 180);

        assert_eq!(w1.state_hash(), w2.state_hash());
        let c = w1.find_entity("crate").unwrap();
        let y = w1.ecs.get::<Transform>(c).unwrap().position.y;
        assert!(y > 0.3 && y < 0.7, "expected crate resting near y=0.5, got {y}");
    }

    #[test]
    fn dynamic_body_mass_matches_requested_mass_exactly() {
        let mut s = SceneFile::default();
        s.entities.push(box_entity("big_crate", [0.0, 2.0, 0.0], [2.0, 2.0, 2.0], BodyType::Dynamic, 1.5, false));
        let mut w = EngineWorld::from_scene(&s).unwrap();
        let p = PhysicsWorld::from_engine_world(&mut w);
        let e = w.find_entity("big_crate").unwrap();
        let mass = p.body_mass(e).unwrap();
        assert!((mass - 1.5).abs() < 1e-3, "expected exact mass 1.5 kg, got {mass}");
    }

    #[test]
    fn incremental_sync_preserves_existing_body_handle() {
        let mut s = SceneFile::default();
        s.entities.push(box_entity("floor", [0.0, -0.5, 0.0], [20.0, 1.0, 20.0], BodyType::Static, 1.0, false));
        s.entities.push(box_entity("a", [0.0, 2.0, 0.0], [1.0; 3], BodyType::Dynamic, 1.0, false));
        let mut w = EngineWorld::from_scene(&s).unwrap();
        let mut p = PhysicsWorld::from_engine_world(&mut w);
        let ea = w.find_entity("a").unwrap();
        let handle_before = p.body_handle(ea).unwrap();

        let eb = w.spawn_def(box_entity("b", [3.0, 2.0, 0.0], [1.0; 3], BodyType::Dynamic, 1.0, false));
        p.step(&mut w);
        assert_eq!(p.body_handle(ea), Some(handle_before), "existing body handle must not rebuild");
        assert!(p.body_handle(eb).is_some(), "new body must be added incrementally");

        w.delete_entity_by_name("b");
        p.step(&mut w);
        assert_eq!(p.body_handle(ea), Some(handle_before), "removing b must not disturb a");
        assert!(p.body_handle(eb).is_none(), "removed body must be cleaned up");
    }

    #[test]
    fn is_grounded_auto_ignores_sensors_and_scales_to_shape() {
        let mut s = SceneFile::default();
        s.entities.push(box_entity("floor", [0.0, -0.5, 0.0], [20.0, 1.0, 20.0], BodyType::Static, 1.0, false));
        s.entities.push(box_entity("trigger", [0.0, 2.0, 0.0], [4.0, 0.5, 4.0], BodyType::Static, 1.0, true));
        s.entities.push(box_entity("tiny_ball", [0.0, 2.5, 0.0], [0.4, 0.4, 0.4], BodyType::Dynamic, 1.0, false));
        let mut w = EngineWorld::from_scene(&s).unwrap();
        let p = PhysicsWorld::from_engine_world(&mut w);
        let ball = w.find_entity("tiny_ball").unwrap();
        assert!(!p.is_grounded_auto(&w, ball), "sensor trigger must not ground entity in mid-air");

        let mut s2 = SceneFile::default();
        s2.entities.push(box_entity("floor", [0.0, -0.5, 0.0], [20.0, 1.0, 20.0], BodyType::Static, 1.0, false));
        s2.entities.push(box_entity("tall_actor", [0.0, 1.5, 0.0], [0.8, 3.0, 0.8], BodyType::Dynamic, 1.0, false));
        let mut w2 = EngineWorld::from_scene(&s2).unwrap();
        let p2 = PhysicsWorld::from_engine_world(&mut w2);
        let tall = w2.find_entity("tall_actor").unwrap();
        assert!(p2.is_grounded_auto(&w2, tall), "tall 3m actor resting at y=1.5 must be grounded");
    }
}
