use bevy_ecs::prelude::Component;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct Name(pub String);

#[derive(Component, Clone, Debug, Default, Serialize, Deserialize)]
pub struct Tags(pub Vec<String>);

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    pub fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Default::default()
        }
    }

    pub fn from_pos_rot_scale(position: Vec3, euler_deg: [f32; 3], scale: [f32; 3]) -> Self {
        let rx = euler_deg[0].to_radians();
        let ry = euler_deg[1].to_radians();
        let rz = euler_deg[2].to_radians();
        Self {
            position,
            rotation: Quat::from_euler(glam::EulerRot::YXZ, ry, rx, rz),
            scale: Vec3::from_array(scale),
        }
    }

    pub fn to_euler_deg(&self) -> [f32; 3] {
        let (ry, rx, rz) = self.rotation.to_euler(glam::EulerRot::YXZ);
        [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
    }

    pub fn matrix(&self) -> glam::Mat4 {
        glam::Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    pub fn forward(&self) -> Vec3 {
        (self.rotation * Vec3::NEG_Z).normalize_or_zero()
    }
}

#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum MeshShape {
    Box { size: [f32; 3] },
    Sphere { radius: f32 },
    Cylinder { radius: f32, height: f32 },
    Plane { size: [f32; 2] },
    Gltf { path: String },
}

impl Default for MeshShape {
    fn default() -> Self {
        Self::Box {
            size: [1.0, 1.0, 1.0],
        }
    }
}

#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct Material {
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub checker: bool,
    pub checker_scale: f32,
    pub checker_color: [f32; 3],
    pub texture: Option<String>,
    pub cast_shadow: Option<bool>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            color: [0.8, 0.8, 0.82],
            metallic: 0.0,
            roughness: 0.55,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            checker: false,
            checker_scale: 1.0,
            checker_color: [0.32, 0.35, 0.40],
            texture: None,
            cast_shadow: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyType {
    Static,
    #[default]
    Dynamic,
    Kinematic,
}

#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct RigidBody {
    pub body_type: BodyType,
    pub mass: f32,
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub restitution: f32,
    pub friction: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub sensor: bool,
    pub lock_rotation: bool,
}

impl Default for RigidBody {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            mass: 1.0,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            restitution: 0.35,
            friction: 0.65,
            linear_damping: 0.05,
            angular_damping: 0.08,
            gravity_scale: 1.0,
            sensor: false,
            lock_rotation: false,
        }
    }
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Collider {
    Box { half_extents: [f32; 3] },
    Sphere { radius: f32 },
    Cylinder { half_height: f32, radius: f32 },
}

impl Collider {
    pub fn from_mesh(shape: &MeshShape) -> Self {
        match shape {
            MeshShape::Box { size } => Self::Box {
                half_extents: [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5],
            },
            MeshShape::Sphere { radius } => Self::Sphere { radius: *radius },
            MeshShape::Cylinder { radius, height } => Self::Cylinder {
                half_height: height * 0.5,
                radius: *radius,
            },
            MeshShape::Plane { size } => Self::Box {
                half_extents: [size[0] * 0.5, 0.05, size[1] * 0.5],
            },
            MeshShape::Gltf { .. } => Self::Box {
                half_extents: [0.5, 0.5, 0.5],
            },
        }
    }
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PointLight {
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    /// Optional spotlight (torch) world direction. When `None`, shines omnidirectionally.
    #[serde(default)]
    pub spot_dir: Option<[f32; 3]>,
    /// Optional spotlight inner full-intensity cone half-angle in degrees.
    #[serde(default)]
    pub inner_cone_deg: Option<f32>,
    /// Optional spotlight outer cutoff cone half-angle in degrees.
    #[serde(default)]
    pub outer_cone_deg: Option<f32>,
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            color: [1.0, 0.9, 0.7],
            intensity: 8.0,
            range: 14.0,
            spot_dir: None,
            inner_cone_deg: None,
            outer_cone_deg: None,
        }
    }
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Spin {
    pub axis: [f32; 3],
    pub speed_deg: f32,
}

#[derive(Component, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Bob {
    pub amplitude: f32,
    pub frequency: f32,
    pub base_y: f32,
}

#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct Patrol {
    pub point_a: [f32; 3],
    pub point_b: [f32; 3],
    pub speed: f32,
}
