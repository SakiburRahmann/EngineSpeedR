use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

use crate::components::{Bob, BodyType, Collider, Material, MeshShape, Patrol, PointLight, RigidBody, Spin};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    Low,
    #[default]
    Medium,
    High,
}

impl QualityPreset {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" | "l" => Ok(Self::Low),
            "medium" | "med" | "m" => Ok(Self::Medium),
            "high" | "hi" | "h" => Ok(Self::High),
            other => anyhow::bail!("Unknown quality preset '{other}' (expected low, medium, or high)"),
        }
    }

    pub fn shadow_map_size(self) -> u32 {
        match self {
            Self::Low => 1024,
            Self::Medium => 2048,
            Self::High => 4096,
        }
    }

    pub fn pcf_enabled(self) -> bool {
        !matches!(self, Self::Low)
    }

    pub fn bloom_enabled(self) -> bool {
        !matches!(self, Self::Low)
    }

    pub fn fxaa_enabled(self) -> bool {
        !matches!(self, Self::Low)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneMetadata {
    pub name: String,
    pub version: u32,
    pub tick_hz: u32,
    pub gravity: [f32; 3],
    pub description: String,
    pub script: Option<String>,
}

impl Default for SceneMetadata {
    fn default() -> Self {
        Self {
            name: "Untitled Scene".to_string(),
            version: 2,
            tick_hz: 60,
            gravity: [0.0, -9.81, 0.0],
            description: String::new(),
            script: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraDef {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub fov_deg: f32,
    pub near: f32,
    pub far: f32,
    pub follow_entity: Option<String>,
    pub follow_offset: [f32; 3],
}

impl Default for CameraDef {
    fn default() -> Self {
        Self {
            position: [0.0, 5.2, 15.6],
            target: [0.0, 2.0, 0.0],
            fov_deg: 48.0,
            near: 0.1,
            far: 220.0,
            follow_entity: None,
            follow_offset: [0.0, 6.2, 11.5],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LightDef {
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub ambient_sky: [f32; 3],
    pub ambient_ground: [f32; 3],
    pub ambient_intensity: f32,
}

impl Default for LightDef {
    fn default() -> Self {
        Self {
            direction: [0.65, -0.52, -0.55],
            color: [1.0, 0.91, 0.76],
            intensity: 4.8,
            ambient_sky: [0.34, 0.56, 0.92],
            ambient_ground: [0.16, 0.14, 0.13],
            ambient_intensity: 0.30,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvironmentDef {
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub exposure: f32,
    pub bloom_strength: f32,
    pub bloom_threshold: f32,
    pub quality: QualityPreset,
}

impl Default for EnvironmentDef {
    fn default() -> Self {
        Self {
            sky_zenith: [0.06, 0.20, 0.56],
            sky_horizon: [0.76, 0.82, 0.92],
            fog_color: [0.66, 0.74, 0.86],
            fog_density: 0.006,
            exposure: 1.06,
            bloom_strength: 0.38,
            bloom_threshold: 1.05,
            quality: QualityPreset::Medium,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialDef {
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

impl Default for MaterialDef {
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

impl From<MaterialDef> for Material {
    fn from(m: MaterialDef) -> Self {
        Self {
            color: m.color,
            metallic: m.metallic.clamp(0.0, 1.0),
            roughness: m.roughness.clamp(0.04, 1.0),
            emissive: m.emissive,
            emissive_strength: m.emissive_strength.max(0.0),
            checker: m.checker,
            checker_scale: m.checker_scale.max(0.05),
            checker_color: m.checker_color,
            texture: m.texture,
            cast_shadow: m.cast_shadow,
        }
    }
}

impl From<&Material> for MaterialDef {
    fn from(m: &Material) -> Self {
        Self {
            color: m.color,
            metallic: m.metallic,
            roughness: m.roughness,
            emissive: m.emissive,
            emissive_strength: m.emissive_strength,
            checker: m.checker,
            checker_scale: m.checker_scale,
            checker_color: m.checker_color,
            texture: m.texture.clone(),
            cast_shadow: m.cast_shadow,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicsDef {
    pub body: BodyType,
    pub mass: f32,
    pub restitution: f32,
    pub friction: f32,
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub sensor: bool,
    pub lock_rotation: bool,
    pub collider: Option<Collider>,
}

impl Default for PhysicsDef {
    fn default() -> Self {
        Self {
            body: BodyType::Dynamic,
            mass: 1.0,
            restitution: 0.35,
            friction: 0.65,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            linear_damping: 0.05,
            angular_damping: 0.08,
            gravity_scale: 1.0,
            sensor: false,
            lock_rotation: false,
            collider: None,
        }
    }
}

impl PhysicsDef {
    pub fn into_body_and_collider(self, mesh: Option<&MeshShape>) -> (RigidBody, Option<Collider>) {
        let collider = self.collider.or_else(|| mesh.map(Collider::from_mesh));
        let rb = RigidBody {
            body_type: self.body,
            mass: self.mass.max(0.01),
            linear_velocity: self.linear_velocity,
            angular_velocity: self.angular_velocity,
            restitution: self.restitution.clamp(0.0, 1.5),
            friction: self.friction.max(0.0),
            linear_damping: self.linear_damping.max(0.0),
            angular_damping: self.angular_damping.max(0.0),
            gravity_scale: self.gravity_scale,
            sensor: self.sensor,
            lock_rotation: self.lock_rotation,
        };
        (rb, collider)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntityDef {
    pub name: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default = "default_position")]
    pub position: [f32; 3],
    #[serde(default)]
    pub rotation_deg: [f32; 3],
    #[serde(default = "default_scale")]
    pub scale: [f32; 3],
    #[serde(default)]
    pub mesh: Option<MeshShape>,
    #[serde(default)]
    pub material: Option<MaterialDef>,
    #[serde(default)]
    pub physics: Option<PhysicsDef>,
    #[serde(default)]
    pub point_light: Option<PointLight>,
    #[serde(default)]
    pub spin: Option<Spin>,
    #[serde(default)]
    pub bob: Option<Bob>,
    #[serde(default)]
    pub patrol: Option<Patrol>,
}

fn default_position() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SceneFile {
    #[serde(default)]
    pub scene: SceneMetadata,
    #[serde(default)]
    pub camera: CameraDef,
    #[serde(default)]
    pub light: LightDef,
    #[serde(default)]
    pub environment: EnvironmentDef,
    #[serde(default, rename = "entity")]
    pub entities: Vec<EntityDef>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValidationIssue {
    pub severity: String,
    pub path: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValidationReport {
    pub valid: bool,
    pub entity_count: usize,
    pub point_light_count: usize,
    pub issue_count: usize,
    pub issues: Vec<ValidationIssue>,
}

impl SceneFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p)
            .with_context(|| format!("Failed to read scene file '{}'", p.display()))?;
        let scene: Self = toml::from_str(&text)
            .with_context(|| format!("Failed to parse scene TOML '{}'", p.display()))?;
        Ok(scene)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let p = path.as_ref();
        let text = toml::to_string_pretty(self).context("Failed to serialize scene to TOML")?;
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(p, text)
            .with_context(|| format!("Failed to write scene file '{}'", p.display()))?;
        Ok(())
    }

    pub fn validate(&self) -> ValidationReport {
        let mut issues = Vec::new();
        let mut seen_names = HashSet::new();
        let mut point_light_count = 0;

        if self.scene.tick_hz == 0 || self.scene.tick_hz > 240 {
            issues.push(ValidationIssue {
                severity: "error".into(),
                path: "scene.tick_hz".into(),
                message: format!("tick_hz must be between 1 and 240, got {}", self.scene.tick_hz),
            });
        }
        if self.camera.fov_deg <= 5.0 || self.camera.fov_deg >= 140.0 {
            issues.push(ValidationIssue {
                severity: "error".into(),
                path: "camera.fov_deg".into(),
                message: format!("fov_deg out of sensible range: {}", self.camera.fov_deg),
            });
        }
        if self.camera.near <= 0.0 || self.camera.near >= self.camera.far {
            issues.push(ValidationIssue {
                severity: "error".into(),
                path: "camera.near".into(),
                message: "camera.near must be > 0 and < camera.far".into(),
            });
        }

        for (i, e) in self.entities.iter().enumerate() {
            let prefix = format!("entity[{i}]({})", e.name);
            if e.name.trim().is_empty() {
                issues.push(ValidationIssue {
                    severity: "error".into(),
                    path: format!("{prefix}.name"),
                    message: "Entity name cannot be empty".into(),
                });
            } else if !seen_names.insert(e.name.as_str()) {
                issues.push(ValidationIssue {
                    severity: "error".into(),
                    path: format!("{prefix}.name"),
                    message: format!("Duplicate entity name '{}'", e.name),
                });
            }

            if e.scale.iter().any(|s| *s <= 0.0 || !s.is_finite()) {
                issues.push(ValidationIssue {
                    severity: "error".into(),
                    path: format!("{prefix}.scale"),
                    message: "Scale values must be positive finite numbers".into(),
                });
            }

            if let Some(mesh) = &e.mesh {
                match mesh {
                    MeshShape::Box { size } if size.iter().any(|v| *v <= 0.0) => {
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            path: format!("{prefix}.mesh.size"),
                            message: "Box size must be positive on all axes".into(),
                        });
                    }
                    MeshShape::Sphere { radius } if *radius <= 0.0 => {
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            path: format!("{prefix}.mesh.radius"),
                            message: "Sphere radius must be positive".into(),
                        });
                    }
                    MeshShape::Cylinder { radius, height } if *radius <= 0.0 || *height <= 0.0 => {
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            path: format!("{prefix}.mesh"),
                            message: "Cylinder radius and height must be positive".into(),
                        });
                    }
                    MeshShape::Plane { size } if size.iter().any(|v| *v <= 0.0) => {
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            path: format!("{prefix}.mesh.size"),
                            message: "Plane size must be positive".into(),
                        });
                    }
                    MeshShape::Gltf { path } if path.trim().is_empty() => {
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            path: format!("{prefix}.mesh.path"),
                            message: "glTF mesh path cannot be empty".into(),
                        });
                    }
                    _ => {}
                }
            }

            if e.point_light.is_some() {
                point_light_count += 1;
                if point_light_count > 16 {
                    issues.push(ValidationIssue {
                        severity: "warning".into(),
                        path: format!("{prefix}.point_light"),
                        message: "Renderer supports up to 16 active point lights per frame".into(),
                    });
                }
            }

            if let Some(ph) = &e.physics {
                if ph.body == BodyType::Dynamic && ph.mass <= 0.0 {
                    issues.push(ValidationIssue {
                        severity: "error".into(),
                        path: format!("{prefix}.physics.mass"),
                        message: "Dynamic rigid body mass must be > 0".into(),
                    });
                }
            }
        }

        let has_error = issues.iter().any(|i| i.severity == "error");
        ValidationReport {
            valid: !has_error,
            entity_count: self.entities.len(),
            point_light_count,
            issue_count: issues.len(),
            issues,
        }
    }
}
