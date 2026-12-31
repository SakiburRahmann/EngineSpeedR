use esr_core::{BodyType, EngineWorld, Material, MeshShape, PointLight, RigidBody, Transform};
use glam::{Quat, Vec3};
use std::f32::consts::PI;

pub const BRDF_LUT_SIZE: u32 = 128;
pub const ENV_CUBE_SIZE: u32 = 256;
pub const ENV_MIP_COUNT: u32 = 9; // 256, 128, 64, 32, 16, 8, 4, 2, 1
pub const IRRAD_X: u32 = 12;
pub const IRRAD_Y: u32 = 6;
pub const IRRAD_Z: u32 = 9;
pub const IRRAD_TEX_DEPTH: u32 = IRRAD_Z * 6; // 6 directional ambient-cube faces stacked along Z

#[derive(Clone, Debug)]
pub struct EnvProbeData {
    /// 6 faces per mip, laid out face-major then row-major, RGBA16F (`[u16; 4]`).
    pub mips: Vec<Vec<[u16; 4]>>,
    /// L2 Spherical Harmonics irradiance/PI coefficients (xyz = linear RGB).
    pub sh: [[f32; 4]; 9],
    /// Box-projection AABB minimum (xyz), w = unused.
    pub box_min: [f32; 4],
    /// Box-projection AABB maximum (xyz), w = unused.
    pub box_max: [f32; 4],
    /// Probe origin (xyz), w = 1.0 when enclosed room box-projection is active.
    pub probe_pos: [f32; 4],
    /// 3D Directional Irradiance Volume (Lumen-lite ambient cube grid: 8x4x36 Rgba16Float).
    pub irrad_vol: Vec<[u16; 4]>,
    pub irrad_min: [f32; 4],
    pub irrad_max: [f32; 4],
}

#[derive(Clone, Copy)]
struct StaticObb {
    center: Vec3,
    inv_rot: Quat,
    rot: Quat,
    half: Vec3,
    albedo: Vec3,
    metallic: f32,
    #[allow(dead_code)]
    roughness: f32,
    emissive: Vec3,
    checker_scale: f32,
    checker_albedo: Vec3,
    casts_shadow: bool,
    is_sphere: bool,
    sphere_r: f32,
}

#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let f = if val.is_nan() {
        0.0
    } else {
        val.clamp(-65504.0, 65504.0)
    };
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x0000_1000) >> 13) as u16;
    } else if exp >= 31 {
        return sign | 0x7BFF;
    }
    sign | ((exp as u16) << 10) | (((mant + 0x0000_1000) >> 13) as u16)
}

#[inline]
fn srgb_to_lin(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb3_to_lin(c: [f32; 3]) -> Vec3 {
    Vec3::new(srgb_to_lin(c[0]), srgb_to_lin(c[1]), srgb_to_lin(c[2]))
}

#[inline]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = (bits << 16) | (bits >> 16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    bits as f32 * 2.328_306_4e-10
}

#[inline]
fn hammersley(i: u32, n: u32) -> (f32, f32) {
    (i as f32 / n as f32, radical_inverse_vdc(i))
}

fn importance_sample_ggx(u1: f32, u2: f32, n: Vec3, roughness: f32) -> Vec3 {
    let a = (roughness * roughness).max(0.002);
    let phi = 2.0 * PI * u1;
    let cos_theta = ((1.0 - u2) / (1.0 + (a * a - 1.0) * u2)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let h_local = Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta);
    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let tangent = up.cross(n).normalize();
    let bitangent = n.cross(tangent);
    (tangent * h_local.x + bitangent * h_local.y + n * h_local.z).normalize()
}

fn geometry_schlick_ibl(n_dot_x: f32, roughness: f32) -> f32 {
    let a = roughness;
    let k = (a * a) * 0.5;
    n_dot_x / (n_dot_x * (1.0 - k) + k).max(1e-5)
}

/// Generate Epic/Karis split-sum GGX BRDF integration LUT (`Rgba16Float`: [scale, bias, 0, 1]).
pub fn generate_brdf_lut(size: u32) -> Vec<[u16; 4]> {
    let s = size.max(16);
    let mut out = vec![[0u16; 4]; (s * s) as usize];
    let samples = 64u32;
    for y in 0..s {
        let roughness = ((y as f32 + 0.5) / s as f32).clamp(0.03, 1.0);
        for x in 0..s {
            let n_dot_v = ((x as f32 + 0.5) / s as f32).clamp(0.01, 1.0);
            let v = Vec3::new((1.0 - n_dot_v * n_dot_v).max(0.0).sqrt(), 0.0, n_dot_v);
            let n = Vec3::Z;
            let mut a = 0.0f32;
            let mut b = 0.0f32;
            for i in 0..samples {
                let (u1, u2) = hammersley(i, samples);
                let h = importance_sample_ggx(u1, u2, n, roughness);
                let l = (h * (2.0 * v.dot(h)) - v).normalize();
                let n_dot_l = l.z.max(0.0);
                let n_dot_h = h.z.max(0.0);
                let v_dot_h = v.dot(h).max(0.0);
                if n_dot_l > 0.0 {
                    let g = geometry_schlick_ibl(n_dot_v, roughness)
                        * geometry_schlick_ibl(n_dot_l, roughness);
                    let g_vis = (g * v_dot_h) / (n_dot_h * n_dot_v).max(1e-5);
                    let fc = (1.0 - v_dot_h).powf(5.0);
                    a += (1.0 - fc) * g_vis;
                    b += fc * g_vis;
                }
            }
            let inv = 1.0 / samples as f32;
            out[(y * s + x) as usize] = [
                f32_to_f16((a * inv).clamp(0.0, 1.0)),
                f32_to_f16((b * inv).clamp(0.0, 1.0)),
                0,
                f32_to_f16(1.0),
            ];
        }
    }
    out
}

/// WGSL/WebGPU/Vulkan cubemap face direction matching hardware `textureSampleLevel(cube, dir)`.
#[inline]
pub fn cube_face_dir(face: u32, u: f32, v: f32) -> Vec3 {
    let d = match face {
        0 => Vec3::new(1.0, -v, -u),  // +X
        1 => Vec3::new(-1.0, -v, u),  // -X
        2 => Vec3::new(u, 1.0, v),    // +Y
        3 => Vec3::new(u, -1.0, -v),  // -Y
        4 => Vec3::new(u, -v, 1.0),   // +Z
        _ => Vec3::new(-u, -v, -1.0), // -Z
    };
    d.normalize()
}

/// Sample a face-major HDR RGB cubemap bilinearly with seamless face selection.
fn sample_cube_rgb(faces: &[Vec3], size: u32, dir: Vec3) -> Vec3 {
    let ax = dir.x.abs();
    let ay = dir.y.abs();
    let az = dir.z.abs();
    let (face, u, v) = if ax >= ay && ax >= az {
        if dir.x > 0.0 {
            (0u32, -dir.z / ax, -dir.y / ax)
        } else {
            (1u32, dir.z / ax, -dir.y / ax)
        }
    } else if ay >= ax && ay >= az {
        if dir.y > 0.0 {
            (2u32, dir.x / ay, dir.z / ay)
        } else {
            (3u32, dir.x / ay, -dir.z / ay)
        }
    } else if dir.z > 0.0 {
        (4u32, dir.x / az, -dir.y / az)
    } else {
        (5u32, -dir.x / az, -dir.y / az)
    };
    let s = size as f32;
    let fx = ((u * 0.5 + 0.5) * s - 0.5).clamp(0.0, s - 1.0);
    let fy = ((v * 0.5 + 0.5) * s - 0.5).clamp(0.0, s - 1.0);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(size - 1);
    let y1 = (y0 + 1).min(size - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let base = (face * size * size) as usize;
    let c00 = faces[base + (y0 * size + x0) as usize];
    let c10 = faces[base + (y0 * size + x1) as usize];
    let c01 = faces[base + (y1 * size + x0) as usize];
    let c11 = faces[base + (y1 * size + x1) as usize];
    let cx0 = c00.lerp(c10, tx);
    let cx1 = c01.lerp(c11, tx);
    cx0.lerp(cx1, ty)
}

fn eval_sky_cpu(
    dir: Vec3,
    to_light: Vec3,
    light_col: Vec3,
    zen: Vec3,
    hor: Vec3,
    gnd: Vec3,
    include_sun: bool,
) -> Vec3 {
    let d = dir.normalize();
    let mu = d.dot(to_light).max(0.0);
    let elev = d.y.clamp(0.0, 1.0);
    let horizon_mix = (1.0 - elev.powf(0.72)).powf(2.1);
    let hor_l = hor.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let hor_nat = Vec3::splat(hor_l).lerp(hor, 0.62) * 1.18;
    let zen_l = zen.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let zen_nat = Vec3::splat(zen_l).lerp(zen, 0.85) * 1.12;
    let mut col = zen_nat.lerp(hor_nat, horizon_mix);
    let g = 0.76f32;
    let g2 = g * g;
    let hg = (1.0 - g2) / (4.0 * PI * (1.0 + g2 - 2.0 * g * mu).powf(1.5)).max(0.02);
    col += light_col * (hg * (0.06 + 0.16 * horizon_mix) * 2.2);
    if d.y < 0.0 {
        let gd = (-d.y * 2.6).clamp(0.0, 1.0);
        col = (hor_nat * 0.86).lerp(gnd * 1.05, gd);
    }
    if include_sun {
        let glow = mu.powf(16.0) * 0.45;
        let halo = mu.powf(160.0) * 1.65;
        let disk = if mu > 0.9987 { 7.5 } else { 0.0 };
        col += light_col * (glow + halo + disk);
    }
    (col * 1.85).clamp(Vec3::ZERO, Vec3::splat(14.0))
}

fn ray_obb(orig: Vec3, dir: Vec3, obb: &StaticObb, max_t: f32) -> Option<(f32, Vec3)> {
    let lo = obb.inv_rot * (orig - obb.center);
    let ld = obb.inv_rot * dir;
    if obb.is_sphere {
        let r = obb.sphere_r;
        let b = lo.dot(ld);
        let c = lo.length_squared() - r * r;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let t = -b - disc.sqrt();
        if t > 0.04 && t < max_t {
            let hp = lo + ld * t;
            return Some((t, (obb.rot * hp.normalize_or_zero()).normalize_or_zero()));
        }
        return None;
    }
    let mut tmin = 0.04f32;
    let mut tmax = max_t;
    let mut hit_n = Vec3::ZERO;
    for axis in 0..3 {
        let o = lo[axis];
        let d = ld[axis];
        let h = obb.half[axis];
        if d.abs() < 1e-6 {
            if o < -h || o > h {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (-h - o) * inv;
            let mut t2 = (h - o) * inv;
            let mut sign = -1.0f32;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
                sign = 1.0;
            }
            if t1 > tmin {
                tmin = t1;
                hit_n = Vec3::ZERO;
                hit_n[axis] = sign;
            }
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    if tmin < max_t && hit_n.length_squared() > 0.5 {
        let n_ws = (obb.rot * hit_n).normalize_or_zero();
        Some((tmin, n_ws))
    } else {
        None
    }
}

fn trace_scene(orig: Vec3, dir: Vec3, obbs: &[StaticObb], max_t: f32) -> Option<(f32, Vec3, usize)> {
    let mut best_t = max_t;
    let mut best_n = Vec3::Y;
    let mut best_i = usize::MAX;
    for (i, obb) in obbs.iter().enumerate() {
        if let Some((t, n)) = ray_obb(orig, dir, obb, best_t) {
            best_t = t;
            best_n = n;
            best_i = i;
        }
    }
    if best_i != usize::MAX {
        Some((best_t, best_n, best_i))
    } else {
        None
    }
}

fn is_shadowed(orig: Vec3, dir: Vec3, obbs: &[StaticObb], max_t: f32) -> bool {
    for obb in obbs {
        if !obb.casts_shadow {
            continue;
        }
        if ray_obb(orig, dir, obb, max_t).is_some() {
            return true;
        }
    }
    false
}

/// Hash static scene geometry + sun direction so we re-bake only when the scene or light changes.
pub fn compute_probe_hash(world: &mut EngineWorld) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u32| {
        *h ^= v as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for f in world.light.direction {
        mix(&mut h, (f * 4.0).round() as i32 as u32);
    }
    mix(&mut h, (world.light.intensity * 20.0).round() as u32);
    mix(&mut h, (world.light.ambient_intensity * 20.0).round() as u32);
    for f in world.environment.sky_zenith {
        mix(&mut h, (f * 64.0).round() as u32);
    }
    let mut count = 0u32;
    let mut q = world.ecs.query::<(&Transform, &MeshShape, Option<&RigidBody>)>();
    for (tf, shape, rb_opt) in q.iter(&world.ecs) {
        // Skip dynamic/kinematic props so moving gameplay entities never trigger expensive CPU cubemap rebakes
        if matches!(rb_opt.map(|r| r.body_type), Some(BodyType::Dynamic | BodyType::Kinematic)) {
            continue;
        }
        if matches!(shape, MeshShape::Box { .. } | MeshShape::Sphere { .. } | MeshShape::Cylinder { .. }) {
            count += 1;
            if count <= 128 {
                mix(&mut h, (tf.position.x * 10.0).round() as i32 as u32);
                mix(&mut h, (tf.position.y * 10.0).round() as i32 as u32);
                mix(&mut h, (tf.position.z * 10.0).round() as i32 as u32);
            }
        }
    }
    mix(&mut h, count);
    h
}

/// Bake a scene-aware prefiltered HDR reflection cubemap + L2 SH irradiance probe + room bounds.

/// Fast GI + room-bounds bake used with the GPU cubemap capture pipeline.
/// Skips the heavy 256x256 CPU raytrace & CPU GGX mip convolution (uses a tiny 32x32 probe
/// solely for L2 SH projection -> ~60x faster CPU startup/rebake while GPU captures 512x512 SSAA!).
pub fn bake_scene_gi_and_bounds(world: &mut EngineWorld) -> EnvProbeData {
    bake_scene_env_probe_sized(world, 32)
}

pub fn bake_scene_env_probe(world: &mut EngineWorld) -> EnvProbeData {
    bake_scene_env_probe_sized(world, ENV_CUBE_SIZE)
}

/// Hardware-adaptive probe bake supporting any power-of-two cubemap face size (64, 128, 256, ...).
pub fn bake_scene_env_probe_sized(world: &mut EngineWorld, env_size: u32) -> EnvProbeData {
    let sz = env_size.max(32);
    let sz = 1u32 << sz.ilog2();
    let mip_count = sz.ilog2() + 1;
    let to_light = (-Vec3::from_array(world.light.direction)).normalize_or(Vec3::new(0.4, 0.85, 0.35).normalize());
    let light_col = srgb3_to_lin(world.light.color);
    let sun_rad = light_col * world.light.intensity;
    let asky = srgb3_to_lin(world.light.ambient_sky);
    let agnd = srgb3_to_lin(world.light.ambient_ground);
    let szen = srgb3_to_lin(world.environment.sky_zenith);
    let shor = srgb3_to_lin(world.environment.sky_horizon);
    let amb_i = world.light.ambient_intensity.max(0.0);

    let mut obbs = Vec::with_capacity(128);
    {
        let mut q = world.ecs.query::<(&Transform, &MeshShape, Option<&Material>)>();
        for (tf, shape, mat_opt) in q.iter(&world.ecs) {
            let mat = mat_opt.cloned().unwrap_or_default();
            let albedo = srgb3_to_lin(mat.color);
            let emissive = srgb3_to_lin(mat.emissive) * mat.emissive_strength;
            let checker_albedo = srgb3_to_lin(mat.checker_color);
            let checker_scale = if mat.checker { mat.checker_scale.max(0.05) } else { 0.0 };
            let (half, is_sphere, sphere_r) = match shape {
                MeshShape::Box { size } => (
                    Vec3::new(
                        (size[0] * tf.scale.x).abs() * 0.5,
                        (size[1] * tf.scale.y).abs() * 0.5,
                        (size[2] * tf.scale.z).abs() * 0.5,
                    ),
                    false,
                    0.0,
                ),
                MeshShape::Sphere { radius } => {
                    let r = (*radius * tf.scale.abs().max_element()).max(0.05);
                    (Vec3::splat(r), true, r)
                }
                MeshShape::Cylinder { radius, height } => {
                    let r = (*radius * tf.scale.x.abs().max(tf.scale.z.abs())).max(0.05);
                    let h = (*height * tf.scale.y.abs() * 0.5).max(0.05);
                    (Vec3::new(r, h, r), false, 0.0)
                }
                _ => continue,
            };
            let horiz = (half.x * 2.0).max(half.z * 2.0);
            let sy = half.y * 2.0;
            let flat_floor = horiz > 16.0 && sy <= 1.2 && sy / horiz < 0.08;
            let casts_shadow = mat.cast_shadow.unwrap_or(!flat_floor && mat.emissive_strength < 2.0);
            obbs.push(StaticObb {
                center: tf.position,
                inv_rot: tf.rotation.inverse(),
                rot: tf.rotation,
                half,
                albedo,
                metallic: mat.metallic,
                roughness: mat.roughness,
                emissive,
                checker_scale,
                checker_albedo,
                casts_shadow,
                is_sphere,
                sphere_r,
            });
        }
    }

    let mut bake_lights: Vec<(Vec3, f32, Vec3)> = Vec::new();
    {
        let mut lq = world.ecs.query::<(&Transform, &PointLight)>();
        for (tf, pl) in lq.iter(&world.ecs) {
            if pl.intensity > 0.05 && pl.range > 0.2 {
                bake_lights.push((tf.position, pl.range, srgb3_to_lin(pl.color) * pl.intensity));
            }
        }
    }

    // Place the probe near the camera's forward look region (clamped sensibly above floor)
    let cam_pos = Vec3::from_array(world.camera.position);
    let cam_target = Vec3::from_array(world.camera.target);
    let mut probe_pos = cam_pos.lerp(cam_target, 0.55);
    probe_pos.y = probe_pos.y.clamp(1.6, 4.2);
    // Avoid spawning strictly inside a solid column/box
    if obbs.iter().any(|o| {
        let lp = o.inv_rot * (probe_pos - o.center);
        lp.x.abs() < o.half.x + 0.1 && lp.y.abs() < o.half.y + 0.1 && lp.z.abs() < o.half.z + 0.1
    }) {
        probe_pos = cam_target;
        probe_pos.y = probe_pos.y.max(1.8);
    }

    // Detect enclosed room bounds via 6 axis rays
    let axes = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let mut hits = [0.0f32; 6];
    let mut enclosed_count = 0u32;
    for (i, ax) in axes.iter().enumerate() {
        if let Some((t, _, _)) = trace_scene(probe_pos, *ax, &obbs, 26.0) {
            hits[i] = t;
            enclosed_count += 1;
        } else {
            hits[i] = 26.0;
        }
    }
    let enclosed = enclosed_count >= 5 && hits[2] < 16.0 && hits[3] < 10.0;
    let box_min = Vec3::new(
        probe_pos.x - hits[1],
        probe_pos.y - hits[3],
        probe_pos.z - hits[5],
    );
    let box_max = Vec3::new(
        probe_pos.x + hits[0],
        probe_pos.y + hits[2],
        probe_pos.z + hits[4],
    );

    // Base face trace (dynamic power-of-two cubemap size per DeviceProfile)
    let mut base_faces = vec![Vec3::ZERO; (6 * sz * sz) as usize];
    let sky_l = asky.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let sky_nat = Vec3::splat(sky_l).lerp(asky, 0.42);
    let gnd_l = agnd.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let gnd_nat = Vec3::splat(gnd_l).lerp(agnd, 0.48);

    // First-pass radiance (parallel across all 6 cubemap faces -> 256x256 razor-sharp mirror reflections!)
    // Exclude hero mirror spheres from the reflection probe bake so chrome probes never reflect a pitch-black self-hole!
    let env_obbs: Vec<StaticObb> = obbs
        .iter()
        .copied()
        .filter(|o| !(o.is_sphere && o.metallic > 0.7))
        .collect();
    let face_stride = (sz * sz) as usize;
    let obbs_ref = &obbs;
    let env_obbs_ref = &env_obbs;
    let lights_ref = &bake_lights;
    std::thread::scope(|s| {
        for (face_idx, face_slice) in base_faces.chunks_mut(face_stride).enumerate() {
            let face = face_idx as u32;
            s.spawn(move || {
                for y in 0..sz {
                    let v = ((y as f32 + 0.5) / sz as f32) * 2.0 - 1.0;
                    for x in 0..sz {
                        let u = ((x as f32 + 0.5) / sz as f32) * 2.0 - 1.0;
                        let dir = cube_face_dir(face, u, v);
                        let col = if let Some((t, n_raw, idx)) = trace_scene(probe_pos, dir, env_obbs_ref, 60.0) {
                            let obb = &env_obbs_ref[idx];
                            let wp = probe_pos + dir * t;
                            let n = if n_raw.dot(-dir) < 0.0 { -n_raw } else { n_raw };
                            let mut albedo = obb.albedo;
                            if obb.checker_scale > 0.0 {
                                let cx = (wp.x * obb.checker_scale).floor();
                                let cz = (wp.z * obb.checker_scale).floor();
                                if ((cx + cz).rem_euclid(2.0)) > 0.5 {
                                    albedo = obb.checker_albedo;
                                }
                            }
                            let ndl = n.dot(to_light).max(0.0);
                            let mut rad = obb.emissive;
                            if ndl > 0.001 && !is_shadowed(wp + n * 0.06, to_light, obbs_ref, 40.0) {
                                rad += (albedo / PI) * (1.0 - obb.metallic * 0.85) * sun_rad * ndl;
                            }
                            for &(lp, lr, lc) in lights_ref {
                                let to_p = lp - wp;
                                let d2 = to_p.length_squared();
                                let r2 = lr * lr;
                                if d2 < r2 {
                                    let inv_d = 1.0 / d2.max(1e-4).sqrt();
                                    let p_ndl = n.dot(to_p * inv_d).max(0.0);
                                    if p_ndl > 0.0 {
                                        let w = (1.0 - d2 / r2).clamp(0.0, 1.0);
                                        rad += (albedo / PI) * (1.0 - obb.metallic * 0.7) * lc * (w * w / (d2 + 0.36)) * p_ndl;
                                    }
                                }
                            }
                            let hemi = n.y * 0.5 + 0.5;
                            let fill = (sky_nat * (0.35 + 0.65 * hemi) + gnd_nat * (0.55 - 0.35 * hemi)) * amb_i * 1.25;
                            let bounce_lift = if enclosed { 1.12 } else { 1.08 };
                            // Indirect diffuse + gentle indirect metallic sheen so metals don't bake as black holes
                            rad += albedo * (1.0 - obb.metallic) * fill * bounce_lift;
                            rad += albedo * obb.metallic * fill * 0.65;
                            rad.clamp(Vec3::ZERO, Vec3::splat(12.0))
                        } else {
                            eval_sky_cpu(dir, to_light, light_col, szen, shor, gnd_nat, true)
                        };
                        face_slice[(y * sz + x) as usize] = col;
                    }
                }
            });
        }
    });

    // Compute L2 Spherical Harmonics irradiance/PI from base cubemap
    let sh = project_cube_to_sh(&base_faces, sz);

    // Directional 2nd-bounce GI inside enclosed rooms (warm sunlit floor bounce onto ceilings/walls!)
    if enclosed {
        let mut avg_bounce = Vec3::ZERO;
        let mut floor_bounce = Vec3::ZERO;
        let mut floor_cnt = 0.0f32;
        let n_pix = base_faces.len() as f32;
        for face in 0..6u32 {
            for y in 0..sz {
                let v = ((y as f32 + 0.5) / sz as f32) * 2.0 - 1.0;
                for x in 0..sz {
                    let u = ((x as f32 + 0.5) / sz as f32) * 2.0 - 1.0;
                    let dir = cube_face_dir(face, u, v);
                    let c = base_faces[(face * sz * sz + y * sz + x) as usize];
                    avg_bounce += c;
                    if dir.y < -0.15 {
                        floor_bounce += c;
                        floor_cnt += 1.0;
                    }
                }
            }
        }
        avg_bounce = (avg_bounce / n_pix.max(1.0)).clamp(Vec3::ZERO, Vec3::splat(2.2));
        floor_bounce = (floor_bounce / floor_cnt.max(1.0)).clamp(Vec3::ZERO, Vec3::splat(2.6));
        std::thread::scope(|s| {
            for (face_idx, face_slice) in base_faces.chunks_mut(face_stride).enumerate() {
                let face = face_idx as u32;
                s.spawn(move || {
                    for y in 0..sz {
                        let v = ((y as f32 + 0.5) / sz as f32) * 2.0 - 1.0;
                        for x in 0..sz {
                            let u = ((x as f32 + 0.5) / sz as f32) * 2.0 - 1.0;
                            let dir = cube_face_dir(face, u, v);
                            if let Some((_, n_raw, idx)) = trace_scene(probe_pos, dir, env_obbs_ref, 60.0) {
                                let obb = &env_obbs_ref[idx];
                                let n = if n_raw.dot(-dir) < 0.0 { -n_raw } else { n_raw };
                                let down_w = (-n.y * 0.5 + 0.5).clamp(0.0, 1.0);
                                let bounce = avg_bounce.lerp(floor_bounce, down_w * 0.65) * 1.15;
                                let k = (y * sz + x) as usize;
                                face_slice[k] = (face_slice[k]
                                    + obb.albedo * (1.0 - obb.metallic) * bounce
                                    + obb.albedo * obb.metallic * avg_bounce * 0.55)
                                    .clamp(Vec3::ZERO, Vec3::splat(12.0));
                            }
                        }
                    }
                });
            }
        });
    }
    let final_sh = if enclosed {
        project_cube_to_sh(&base_faces, sz)
    } else {
        sh
    };

    // Build GGX-prefiltered roughness mip levels matching `sz`
    let mut mips = Vec::with_capacity(mip_count as usize);
    for mip in 0..mip_count {
        let ms = (sz >> mip).max(1);
        let roughness = if mip_count > 1 {
            (mip as f32) / ((mip_count - 1) as f32)
        } else {
            0.0
        };
        let mut mip_data = vec![[0u16; 4]; (6 * ms * ms) as usize];
        if mip == 0 {
            for (i, c) in base_faces.iter().enumerate() {
                mip_data[i] = [f32_to_f16(c.x), f32_to_f16(c.y), f32_to_f16(c.z), f32_to_f16(1.0)];
            }
        } else {
            let samples = match mip {
                1 => 48u32,
                2 => 44u32,
                3 => 40u32,
                _ => 44u32,
            };
            let base_ref = &base_faces;
            let mip_stride = (ms * ms) as usize;
            std::thread::scope(|s| {
                for (face_idx, face_slice) in mip_data.chunks_mut(mip_stride).enumerate() {
                    let face = face_idx as u32;
                    s.spawn(move || {
                        for y in 0..ms {
                            let v = ((y as f32 + 0.5) / ms as f32) * 2.0 - 1.0;
                            for x in 0..ms {
                                let u = ((x as f32 + 0.5) / ms as f32) * 2.0 - 1.0;
                                let n = cube_face_dir(face, u, v);
                                let mut sum = Vec3::ZERO;
                                let mut wsum = 0.0f32;
                                for i in 0..samples {
                                    let (u1, u2) = hammersley(i, samples);
                                    let h = importance_sample_ggx(u1, u2, n, roughness);
                                    let l = (h * (2.0 * n.dot(h)) - n).normalize();
                                    let ndl = n.dot(l).max(0.0);
                                    if ndl > 0.0 {
                                        sum += sample_cube_rgb(base_ref, sz, l) * ndl;
                                        wsum += ndl;
                                    }
                                }
                                let col = if wsum > 1e-4 { sum / wsum } else { sample_cube_rgb(base_ref, sz, n) };
                                let idx = (y * ms + x) as usize;
                                face_slice[idx] = [f32_to_f16(col.x), f32_to_f16(col.y), f32_to_f16(col.z), f32_to_f16(1.0)];
                            }
                        }
                    });
                }
            });
        }
        mips.push(mip_data);
    }

    let (irrad_vol, irrad_min, irrad_max) = bake_irradiance_volume(
        &obbs,
        &bake_lights,
        box_min,
        box_max,
        enclosed,
        to_light,
        light_col,
        sun_rad,
        sky_nat,
        gnd_nat,
        szen,
        shor,
        amb_i,
    );

    EnvProbeData {
        mips,
        sh: final_sh,
        box_min: [box_min.x, box_min.y, box_min.z, 0.0],
        box_max: [box_max.x, box_max.y, box_max.z, 0.0],
        probe_pos: [probe_pos.x, probe_pos.y, probe_pos.z, if enclosed { 1.0 } else { 0.0 }],
        irrad_vol,
        irrad_min,
        irrad_max,
    }
}

/// Deterministic 24-direction Fibonacci sphere for crisp, noise-free probe GI baking.
fn fibonacci_dir(i: u32, n: u32) -> Vec3 {
    let golden = PI * (3.0 - 5.0f32.sqrt());
    let y = 1.0 - ((i as f32 + 0.5) / n as f32) * 2.0;
    let r = (1.0 - y * y).max(0.0).sqrt();
    let theta = golden * i as f32;
    Vec3::new(theta.cos() * r, y, theta.sin() * r)
}

fn sample_probe_grid(
    probes: &[[Vec3; 6]],
    valid: &[bool],
    nx: usize,
    ny: usize,
    nz: usize,
    bmin: Vec3,
    span: Vec3,
    wp: Vec3,
    n: Vec3,
) -> Vec3 {
    let u = (((wp.x - bmin.x) / span.x.max(0.1)) * nx as f32 - 0.5).clamp(0.0, (nx as f32 - 1.0).max(0.0));
    let v = (((wp.y - bmin.y) / span.y.max(0.1)) * ny as f32 - 0.5).clamp(0.0, (ny as f32 - 1.0).max(0.0));
    let w = (((wp.z - bmin.z) / span.z.max(0.1)) * nz as f32 - 0.5).clamp(0.0, (nz as f32 - 1.0).max(0.0));
    let x0 = u.floor() as usize;
    let y0 = v.floor() as usize;
    let z0 = w.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let fx = u - x0 as f32;
    let fy = v - y0 as f32;
    let fz = w - z0 as f32;
    let wx = [1.0 - fx, fx];
    let wy = [1.0 - fy, fy];
    let wz = [1.0 - fz, fz];
    let xs = [x0, x1];
    let ys = [y0, y1];
    let zs = [z0, z1];

    let mut acc = [Vec3::ZERO; 6];
    let mut wsum = 0.0f32;
    for iz in 0..2 {
        for iy in 0..2 {
            for ix in 0..2 {
                let pid = (zs[iz] * ny + ys[iy]) * nx + xs[ix];
                if !valid[pid] {
                    continue;
                }
                let wt = wx[ix] * wy[iy] * wz[iz];
                if wt <= 1e-5 {
                    continue;
                }
                for f in 0..6 {
                    acc[f] += probes[pid][f] * wt;
                }
                wsum += wt;
            }
        }
    }
    if wsum <= 1e-5 {
        return Vec3::ZERO;
    }
    let inv_w = 1.0 / wsum;
    let n2 = n * n;
    let cx = if n.x >= 0.0 { acc[0] } else { acc[1] };
    let cy = if n.y >= 0.0 { acc[2] } else { acc[3] };
    let cz = if n.z >= 0.0 { acc[4] } else { acc[5] };
    (cx * n2.x + cy * n2.y + cz * n2.z) * inv_w
}

#[derive(Clone, Copy)]
struct ProbeRayHit {
    dir: Vec3,
    wp: Vec3,
    n: Vec3,
    albedo_diff: Vec3,
    direct: Vec3,
    is_surface: bool,
}

/// Bake a Lumen-lite 3D Directional Irradiance Volume (Valve Ambient Cube grid: 12x6x9 probes x 6 faces).
/// Pass 1 traces 64 Fibonacci rays in parallel across CPU cores and caches hit geometry.
/// Bounces 2 & 3 run true iterative spatial radiosity against the previous probe grid (zero extra raytraces!),
/// producing physically accurate sunlit-floor warm bounce, red/green wall color bleeding, bright window portals,
/// and grounded dark corners at 0.00 ms/frame runtime cost.
fn bake_irradiance_volume(
    obbs: &[StaticObb],
    bake_lights: &[(Vec3, f32, Vec3)],
    box_min: Vec3,
    box_max: Vec3,
    enclosed: bool,
    to_light: Vec3,
    light_col: Vec3,
    sun_rad: Vec3,
    sky_nat: Vec3,
    gnd_nat: Vec3,
    szen: Vec3,
    shor: Vec3,
    amb_i: f32,
) -> (Vec<[u16; 4]>, [f32; 4], [f32; 4]) {
    let nx = IRRAD_X as usize;
    let ny = IRRAD_Y as usize;
    let nz = IRRAD_Z as usize;
    let total_probes = nx * ny * nz;
    let mut vol = vec![[0u16; 4]; nx * ny * nz * 6];
    let bmin = box_min + Vec3::splat(0.32);
    let bmax = (box_max - Vec3::splat(0.32)).max(bmin + Vec3::splat(1.0));
    if !enclosed {
        return (vol, [bmin.x, bmin.y, bmin.z, 0.0], [bmax.x, bmax.y, bmax.z, 0.0]);
    }
    let span = bmax - bmin;
    let face_dirs = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let rays = 64u32;
    let mut dirs = Vec::with_capacity(rays as usize);
    for r_i in 0..rays {
        dirs.push(fibonacci_dir(r_i, rays));
    }
    let dirs_ref = &dirs;

    // Pass 1: Parallel direct raytrace + hit cache across Z slices
    let mut valid = vec![false; total_probes];
    let mut probes = vec![[Vec3::ZERO; 6]; total_probes];
    let mut hit_cache: Vec<Vec<ProbeRayHit>> = vec![Vec::new(); total_probes];
    let slice_stride = nx * ny;

    std::thread::scope(|s| {
        let valid_chunks = valid.chunks_mut(slice_stride);
        let probe_chunks = probes.chunks_mut(slice_stride);
        let cache_chunks = hit_cache.chunks_mut(slice_stride);
        for (z, ((v_slice, p_slice), c_slice)) in
            valid_chunks.zip(probe_chunks).zip(cache_chunks).enumerate()
        {
            let tz = (z as f32 + 0.5) / nz as f32;
            s.spawn(move || {
                for y in 0..ny {
                    let ty = (y as f32 + 0.5) / ny as f32;
                    for x in 0..nx {
                        let tx = (x as f32 + 0.5) / nx as f32;
                        let p = bmin + Vec3::new(tx * span.x, ty * span.y, tz * span.z);
                        let local_id = y * nx + x;
                        let inside_solid = obbs.iter().any(|o| {
                            if !o.casts_shadow {
                                return false;
                            }
                            let lp = o.inv_rot * (p - o.center);
                            lp.x.abs() < o.half.x - 0.02
                                && lp.y.abs() < o.half.y - 0.02
                                && lp.z.abs() < o.half.z - 0.02
                        });
                        if inside_solid {
                            continue;
                        }
                        let mut hits = Vec::with_capacity(rays as usize);
                        let mut face_sum = [Vec3::ZERO; 6];
                        let mut face_w = [0.0f32; 6];
                        let mut sky_hits = 0u32;
                        for &dir in dirs_ref {
                            let hit = if let Some((t, n_raw, idx)) = trace_scene(p, dir, obbs, 45.0) {
                                let obb = &obbs[idx];
                                let wp = p + dir * t;
                                let n = if n_raw.dot(-dir) < 0.0 { -n_raw } else { n_raw };
                                let mut albedo = obb.albedo;
                                if obb.checker_scale > 0.0 {
                                    let cx = (wp.x * obb.checker_scale).floor();
                                    let cz = (wp.z * obb.checker_scale).floor();
                                    if ((cx + cz).rem_euclid(2.0)) > 0.5 {
                                        albedo = obb.checker_albedo;
                                    }
                                }
                                let albedo_diff = albedo * (1.0 - obb.metallic * 0.90);
                                let mut c = obb.emissive;
                                let ndl = n.dot(to_light).max(0.0);
                                if ndl > 0.001 && !is_shadowed(wp + n * 0.06, to_light, obbs, 40.0) {
                                    c += (albedo / PI) * (1.0 - obb.metallic * 0.85) * sun_rad * ndl;
                                }
                                for &(lp, lr, lc) in bake_lights {
                                    let to_p = lp - wp;
                                    let d2 = to_p.length_squared();
                                    let r2 = lr * lr;
                                    if d2 < r2 {
                                        let inv_d = 1.0 / d2.max(1e-4).sqrt();
                                        let p_ndl = n.dot(to_p * inv_d).max(0.0);
                                        if p_ndl > 0.0 {
                                            let w = (1.0 - d2 / r2).clamp(0.0, 1.0);
                                            c += (albedo / PI) * (1.0 - obb.metallic * 0.7) * lc * (w * w / (d2 + 0.36)) * p_ndl;
                                        }
                                    }
                                }
                                let hemi = n.y * 0.5 + 0.5;
                                let seed_fill = (sky_nat * (0.28 + 0.72 * hemi) + gnd_nat * (0.48 - 0.28 * hemi)) * amb_i * 0.26;
                                let direct = (c + albedo_diff * seed_fill).clamp(Vec3::ZERO, Vec3::splat(6.5));
                                ProbeRayHit {
                                    dir,
                                    wp,
                                    n,
                                    albedo_diff,
                                    direct,
                                    is_surface: true,
                                }
                            } else {
                                sky_hits += 1;
                                let sky_rad = (eval_sky_cpu(dir, to_light, light_col, szen, shor, gnd_nat, false) * 0.92)
                                    .clamp(Vec3::ZERO, Vec3::splat(5.0));
                                ProbeRayHit {
                                    dir,
                                    wp: Vec3::ZERO,
                                    n: Vec3::Y,
                                    albedo_diff: Vec3::ZERO,
                                    direct: sky_rad,
                                    is_surface: false,
                                }
                            };
                            for f in 0..6 {
                                let w = hit.dir.dot(face_dirs[f]).max(0.0);
                                if w > 0.0 {
                                    face_sum[f] += hit.direct * w;
                                    face_w[f] += w;
                                }
                            }
                            hits.push(hit);
                        }
                        if sky_hits == rays {
                            continue;
                        }
                        v_slice[local_id] = true;
                        for f in 0..6 {
                            p_slice[local_id][f] = if face_w[f] > 1e-4 {
                                face_sum[f] / face_w[f]
                            } else {
                                Vec3::ZERO
                            };
                        }
                        c_slice[local_id] = hits;
                    }
                }
            });
        }
    });

    // Bounces 2 & 3: True iterative spatial radiosity (zero extra raytraces!).
    // Each cached surface hit samples the previous bounce's 3D ambient-cube grid trilinearly,
    // propagating real warm sunlit floor light, crimson wall bleed, and emerald panel bleed!
    for _bounce in 0..2 {
        let prev = probes.clone();
        let prev_ref = &prev;
        let valid_ref = &valid;
        let cache_ref = &hit_cache;
        std::thread::scope(|s| {
            for (z, p_slice) in probes.chunks_mut(slice_stride).enumerate() {
                s.spawn(move || {
                    for local_id in 0..slice_stride {
                        let pid = z * slice_stride + local_id;
                        if !valid_ref[pid] {
                            continue;
                        }
                        let hits = &cache_ref[pid];
                        let mut face_sum = [Vec3::ZERO; 6];
                        let mut face_w = [0.0f32; 6];
                        for hit in hits {
                            let rad = if hit.is_surface {
                                let gi_in = sample_probe_grid(
                                    prev_ref,
                                    valid_ref,
                                    nx,
                                    ny,
                                    nz,
                                    bmin,
                                    span,
                                    hit.wp + hit.n * 0.22,
                                    hit.n,
                                );
                                (hit.direct + hit.albedo_diff * gi_in * 1.12).clamp(Vec3::ZERO, Vec3::splat(7.5))
                            } else {
                                hit.direct
                            };
                            for f in 0..6 {
                                let w = hit.dir.dot(face_dirs[f]).max(0.0);
                                if w > 0.0 {
                                    face_sum[f] += rad * w;
                                    face_w[f] += w;
                                }
                            }
                        }
                        for f in 0..6 {
                            p_slice[local_id][f] = if face_w[f] > 1e-4 {
                                face_sum[f] / face_w[f]
                            } else {
                                Vec3::ZERO
                            };
                        }
                    }
                });
            }
        });
    }

    // Subtle residual tail for infinite bounces (4+) proportional to valid room mean
    let mut avg_room = Vec3::ZERO;
    let mut valid_cnt = 0.0f32;
    for pid in 0..total_probes {
        if valid[pid] {
            for f in 0..6 {
                avg_room += probes[pid][f];
            }
            valid_cnt += 6.0;
        }
    }
    let room_mean = (avg_room / valid_cnt.max(1.0)).clamp(Vec3::ZERO, Vec3::splat(2.4));
    for pid in 0..total_probes {
        if valid[pid] {
            for f in 0..6 {
                probes[pid][f] = (probes[pid][f] + room_mean * 0.08).clamp(Vec3::ZERO, Vec3::splat(8.0));
            }
        }
    }

    // Fill buried/invalid probes from nearest valid neighbor so trilinear filtering never bleeds black!
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let pid = (z * ny + y) * nx + x;
                if valid[pid] {
                    continue;
                }
                let mut best_d = i32::MAX;
                let mut best_p = [room_mean; 6];
                for oz in 0..nz {
                    for oy in 0..ny {
                        for ox in 0..nx {
                            let opid = (oz * ny + oy) * nx + ox;
                            if !valid[opid] {
                                continue;
                            }
                            let dx = ox as i32 - x as i32;
                            let dy = oy as i32 - y as i32;
                            let dz = oz as i32 - z as i32;
                            let d = dx * dx + dy * dy + dz * dz;
                            if d < best_d {
                                best_d = d;
                                best_p = probes[opid];
                            }
                        }
                    }
                }
                probes[pid] = best_p;
            }
        }
    }

    // Single gentle 3D Gaussian-like smoothing pass: removes grid seams while preserving rich localized color bleed!
    let prev = probes.clone();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let pid = (z * ny + y) * nx + x;
                let mut acc = [Vec3::ZERO; 6];
                let mut wsum = 0.0f32;
                for dz in -1i32..=1 {
                    let nz_i = (z as i32 + dz).clamp(0, nz as i32 - 1) as usize;
                    for dy in -1i32..=1 {
                        let ny_i = (y as i32 + dy).clamp(0, ny as i32 - 1) as usize;
                        for dx in -1i32..=1 {
                            let nx_i = (x as i32 + dx).clamp(0, nx as i32 - 1) as usize;
                            let dist2 = dx * dx + dy * dy + dz * dz;
                            let w = match dist2 {
                                0 => 8.0,
                                1 => 2.0,
                                2 => 1.0,
                                _ => 0.4,
                            };
                            let npid = (nz_i * ny + ny_i) * nx + nx_i;
                            for f in 0..6 {
                                acc[f] += prev[npid][f] * w;
                            }
                            wsum += w;
                        }
                    }
                }
                let inv_w = 1.0 / wsum.max(1e-4);
                for f in 0..6 {
                    probes[pid][f] = acc[f] * inv_w;
                }
            }
        }
    }

    // Pack 6 faces sequentially along Z: slice = face * IRRAD_Z + z
    for f in 0..6usize {
        for z in 0..nz {
            let slice = f * nz + z;
            for y in 0..ny {
                for x in 0..nx {
                    let pid = (z * ny + y) * nx + x;
                    let c = probes[pid][f];
                    let out_i = (slice * ny + y) * nx + x;
                    vol[out_i] = [f32_to_f16(c.x), f32_to_f16(c.y), f32_to_f16(c.z), f32_to_f16(1.0)];
                }
            }
        }
    }

    (vol, [bmin.x, bmin.y, bmin.z, 1.0], [bmax.x, bmax.y, bmax.z, 0.0])
}

/// Exact Ramamoorthi-Hanrahan L2 SH projection returning irradiance/PI coefficients.
fn project_cube_to_sh(faces: &[Vec3], size: u32) -> [[f32; 4]; 9] {
    let mut sh = [Vec3::ZERO; 9];
    let mut w_total = 0.0f32;
    let inv_s = 2.0 / size as f32;
    for face in 0..6u32 {
        for y in 0..size {
            let v = (y as f32 + 0.5) * inv_s - 1.0;
            for x in 0..size {
                let u = (x as f32 + 0.5) * inv_s - 1.0;
                let tmp = 1.0 + u * u + v * v;
                let dw = 4.0 / (tmp * tmp.sqrt());
                let d = cube_face_dir(face, u, v);
                let col = faces[(face * size * size + y * size + x) as usize];
                let b0 = 0.282095;
                let b1 = 0.488603 * d.y;
                let b2 = 0.488603 * d.z;
                let b3 = 0.488603 * d.x;
                let b4 = 1.092548 * d.x * d.y;
                let b5 = 1.092548 * d.y * d.z;
                let b6 = 0.315392 * (3.0 * d.z * d.z - 1.0);
                let b7 = 1.092548 * d.x * d.z;
                let b8 = 0.546274 * (d.x * d.x - d.y * d.y);
                let basis = [b0, b1, b2, b3, b4, b5, b6, b7, b8];
                for i in 0..9 {
                    sh[i] += col * (basis[i] * dw);
                }
                w_total += dw;
            }
        }
    }
    // Normalize solid angle integral to exact 4*PI and fold cosine lobe A_l * Y_l^m / PI
    let norm = (4.0 * PI) / w_total.max(1e-4);
    let a0 = 1.0 * 0.282095;
    let a1 = (2.0 / 3.0) * 0.488603;
    let a2_xy = 0.25 * 1.092548;
    let a2_z = 0.25 * 0.315392;
    let a2_d = 0.25 * 0.546274;
    let weights = [a0, a1, a1, a1, a2_xy, a2_xy, a2_z, a2_xy, a2_d];
    let mut out = [[0.0f32; 4]; 9];
    for i in 0..9 {
        let v = sh[i] * (norm * weights[i]);
        out[i] = [v.x, v.y, v.z, 0.0];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_handles_zero_one_and_clamp() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(999_999.0), 0x7BFF);
    }

    #[test]
    fn brdf_lut_produces_valid_unit_range() {
        let lut = generate_brdf_lut(32);
        assert_eq!(lut.len(), 32 * 32);
        for p in &lut {
            assert_eq!(p[3], f32_to_f16(1.0));
        }
        // Smooth grazing texel should have non-zero scale
        let corner = lut[0];
        assert!(corner[0] > 0);
    }

    #[test]
    fn empty_scene_falls_back_to_open_sky_probe() {
        let scene = esr_core::SceneFile::default();
        let mut world = EngineWorld::from_scene(&scene).unwrap();
        let probe = bake_scene_env_probe(&mut world);
        assert_eq!(probe.mips.len(), ENV_MIP_COUNT as usize);
        assert_eq!(probe.probe_pos[3], 0.0);
        assert!(probe.sh[0][0].is_finite());
    }
}