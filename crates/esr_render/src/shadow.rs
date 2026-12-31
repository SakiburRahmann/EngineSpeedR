use glam::{Mat4, Vec3};

pub const CSM_CASCADE_NEAR_EXTENT: f32 = 10.5;
pub const CSM_CASCADE_FAR_EXTENT: f32 = 28.0;
/// Maximum room half-extent (in meters) that locks Cascade 0 permanently to the room volume.
pub const CSM_SCENE_FIT_MAX_EXTENT: f32 = 14.0;

#[derive(Clone, Copy, Debug)]
pub struct CascadeMatrices {
    pub near: Mat4,
    pub far: Mat4,
    pub near_extent: f32,
    pub far_extent: f32,
    pub near_depth_span: f32,
    pub far_depth_span: f32,
    pub near_focus: Vec3,
    pub far_focus: Vec3,
    /// True when Cascade 0 is pinned statically to an enclosed room (zero camera swimming/popping!).
    pub room_locked: bool,
}

/// Roll the shadow-map XY axes by 26.5 deg around the sun ray so orthogonal X/Y/Z walls,
/// louvers, and pillars never align near 0 deg with the texel grid (eliminating periodic
/// sawtooth waves on straight edges across every camera angle).
#[inline]
fn stable_shadow_up(dir: Vec3) -> Vec3 {
    let base_up = if dir.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
    let r0 = base_up.cross(dir).normalize_or(Vec3::X);
    let u0 = dir.cross(r0).normalize_or(Vec3::Y);
    let (s, c) = 26.5f32.to_radians().sin_cos();
    (u0 * c + r0 * s).normalize()
}

/// Compute a texel-snapped, zenith-safe orthographic light matrix focused on `focus`.
/// Returns `(view_proj, depth_span)` so the fragment shader can compute exact world-space
/// normal-offset & receiver depth bias instead of hardcoded NDC biases that cause peter-panning.
pub fn compute_shadow_matrix_with_span(
    to_light: Vec3,
    focus: Vec3,
    extent: f32,
    cascade_res: u32,
) -> (Mat4, f32) {
    let dir = to_light.normalize_or(Vec3::new(0.4, 0.85, 0.35).normalize());
    let up = stable_shadow_up(dir);
    // Tighter pullback nearly doubles Depth32Float precision vs a 250 m slab while keeping tall roofs inside.
    let dist = extent * 1.45 + 18.0;
    let z_near = 1.0;
    let z_far = dist * 2.0 + 18.0;
    let eye = focus + dir * dist;
    let view = Mat4::look_at_rh(eye, focus, up);
    let mut proj = Mat4::orthographic_rh(-extent, extent, -extent, extent, z_near, z_far);

    // Snap world origin to exact shadow-map texels to prevent edge swimming as the camera moves.
    let origin_ndc = (proj * view).transform_point3(Vec3::ZERO);
    let half_res = (cascade_res.max(1) as f32) * 0.5;
    let tx = origin_ndc.x * half_res;
    let ty = origin_ndc.y * half_res;
    if tx.is_finite() && ty.is_finite() {
        proj.w_axis.x += (tx.round() - tx) / half_res;
        proj.w_axis.y += (ty.round() - ty) / half_res;
    }
    (proj * view, z_far - z_near)
}

pub fn compute_shadow_matrix(to_light: Vec3, focus: Vec3, extent: f32, cascade_res: u32) -> Mat4 {
    compute_shadow_matrix_with_span(to_light, focus, extent, cascade_res).0
}

/// Compute the tightest light-space square half-extent enclosing an AABB.
fn light_space_half_extent(to_light: Vec3, center: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let dir = to_light.normalize_or(Vec3::new(0.4, 0.85, 0.35).normalize());
    let up = stable_shadow_up(dir);
    let view = Mat4::look_at_rh(center + dir * 20.0, center, up);
    let mut max_xy = 1.0f32;
    for ix in 0..2 {
        let x = if ix == 0 { bmin.x } else { bmax.x };
        for iy in 0..2 {
            let y = if iy == 0 { bmin.y } else { bmax.y };
            for iz in 0..2 {
                let z = if iz == 0 { bmin.z } else { bmax.z };
                let lp = view.transform_point3(Vec3::new(x, y, z));
                max_xy = max_xy.max(lp.x.abs()).max(lp.y.abs());
            }
        }
    }
    max_xy
}

/// Choose a stable cascade focus point that keeps the camera foreground inside Cascade 0
/// (and anchors to the ground plane when flying high overhead).
pub fn compute_ground_anchored_focus(cam_pos: Vec3, cam_target: Vec3, forward: Vec3) -> Vec3 {
    let dir = forward.normalize_or(Vec3::NEG_Z);
    if cam_pos.y > 6.0 && dir.y < -0.06 {
        let t = (-cam_pos.y / dir.y).clamp(0.0, 95.0);
        let hit = cam_pos + dir * t;
        Vec3::new(hit.x, 0.0, hit.z)
    } else {
        let fwd_dist = (cam_target - cam_pos).length().clamp(1.0, 4.0);
        let p = cam_pos + dir * fwd_dist;
        Vec3::new(p.x, p.y.clamp(-2.0, 18.0), p.z)
    }
}

/// Compute 2-cascade CSM matrices with independent near/far resolutions.
/// When inside (or right at the threshold of) an enclosed room that fits within `CSM_SCENE_FIT_MAX_EXTENT`,
/// Cascade 0 locks statically to the room volume — eliminating shadow swimming, popping into
/// Cascade 1 on camera rotation, and per-frame Cascade 0 redraw cost!
/// When the camera walks outside the room, Cascade 0 smoothly follows the player tightly so
/// exterior ground shadows stay razor-sharp instead of dropping into Cascade 1.
pub fn compute_csm_matrices_smart(
    to_light: Vec3,
    cam_pos: Vec3,
    cam_target: Vec3,
    forward: Vec3,
    near_res: u32,
    far_res: u32,
    room_bounds: Option<(Vec3, Vec3)>,
) -> CascadeMatrices {
    let fwd = Vec3::new(forward.x, 0.0, forward.z).normalize_or(Vec3::ZERO);
    let anchor = compute_ground_anchored_focus(cam_pos, cam_target, forward);

    // Lock Cascade 0 tightly to the room when camera is inside or around the exterior doorway/windows
    if let Some((rmin, rmax)) = room_bounds {
        let pad = Vec3::new(0.25, 0.25, 0.25);
        let bmin = rmin - pad;
        let bmax = rmax + pad;
        let center = (bmin + bmax) * 0.5;
        let fit_ext = (light_space_half_extent(to_light, center, bmin, bmax) * 1.015).max(4.0);
        let d_out = (bmin - cam_pos).max(cam_pos - bmax).max(Vec3::ZERO).length();
        let cam_near_room = d_out <= 0.35 && cam_pos.y <= bmax.y + 0.5;
        if fit_ext <= CSM_SCENE_FIT_MAX_EXTENT && cam_near_room {
            let (near, near_depth_span) = compute_shadow_matrix_with_span(to_light, center, fit_ext, near_res);
            let far_ext = (fit_ext * 1.85).max(16.0).min(24.0);
            let (far, far_depth_span) = compute_shadow_matrix_with_span(to_light, center, far_ext, far_res);
            return CascadeMatrices {
                near,
                far,
                near_extent: fit_ext,
                far_extent: far_ext,
                near_depth_span,
                far_depth_span,
                near_focus: center,
                far_focus: center,
                room_locked: true,
            };
        }
    }

    // Open-world / exterior / high-altitude: keep Cascade 0 tightly focused around the player view!
    let near_ext = CSM_CASCADE_NEAR_EXTENT;
    let far_ext = CSM_CASCADE_FAR_EXTENT;
    let near_focus = if cam_pos.y > 6.0 {
        anchor
    } else {
        cam_pos + fwd * (near_ext * 0.62)
    };
    let far_focus = anchor + fwd * 10.0;
    let (near, near_depth_span) = compute_shadow_matrix_with_span(to_light, near_focus, near_ext, near_res);
    let (far, far_depth_span) = compute_shadow_matrix_with_span(to_light, far_focus, far_ext, far_res);
    CascadeMatrices {
        near,
        far,
        near_extent: near_ext,
        far_extent: far_ext,
        near_depth_span,
        far_depth_span,
        near_focus,
        far_focus,
        room_locked: false,
    }
}

pub fn compute_csm_matrices(
    to_light: Vec3,
    cam_target: Vec3,
    cam_forward_xz: Vec3,
    cascade_res: u32,
) -> CascadeMatrices {
    compute_csm_matrices_smart(to_light, cam_target - cam_forward_xz * 3.0, cam_target, cam_forward_xz, cascade_res, cascade_res, None)
}

pub fn compute_csm_matrices_anchored(
    to_light: Vec3,
    cam_pos: Vec3,
    cam_target: Vec3,
    forward: Vec3,
    cascade_res: u32,
) -> CascadeMatrices {
    compute_csm_matrices_smart(to_light, cam_pos, cam_target, forward, cascade_res, cascade_res, None)
}

pub fn is_flat_floor_box(size: [f32; 3], entity_scale: Vec3) -> bool {
    let sx = (size[0] * entity_scale.x).abs();
    let sy = (size[1] * entity_scale.y).abs();
    let sz = (size[2] * entity_scale.z).abs();
    let horiz = sx.max(sz);
    horiz > 16.0 && sy <= 1.2 && sy / horiz < 0.08
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csm_matrices_are_finite_for_zenith_and_horizon_sun() {
        let z = compute_csm_matrices(Vec3::Y, Vec3::new(5.0, 0.0, -3.0), Vec3::NEG_Z, 1024);
        assert!(z.near.is_finite() && z.far.is_finite());
        assert!(z.near_extent < z.far_extent);
        assert!(z.near_depth_span > 50.0 && z.far_depth_span > 100.0);

        let h = compute_csm_matrices(Vec3::new(1.0, 0.05, 0.0), Vec3::ZERO, Vec3::X, 512);
        assert!(h.near.is_finite() && h.far.is_finite());
    }

    #[test]
    fn high_altitude_camera_keeps_ground_inside_csm_depth_slab() {
        let cam_pos = Vec3::new(0.0, 68.0, 52.0);
        let cam_target = Vec3::new(0.0, 60.0, 40.0);
        let forward = (Vec3::new(0.0, 0.0, 0.0) - cam_pos).normalize();
        let csm = compute_csm_matrices_anchored(
            Vec3::new(-0.58, 0.62, 0.52).normalize(),
            cam_pos,
            cam_target,
            forward,
            1024,
        );
        let p0 = csm.near.project_point3(Vec3::ZERO);
        let p1 = csm.far.project_point3(Vec3::new(22.0, 0.0, -18.0));
        assert!(p0.x.abs() < 0.8 && p0.y.abs() < 0.8 && p0.z > 0.05 && p0.z < 0.95);
        assert!(p1.x.abs() < 0.8 && p1.y.abs() < 0.8 && p1.z > 0.05 && p1.z < 0.95);
    }

    #[test]
    fn room_locked_cascade_stays_invariant_when_camera_rotates_or_moves() {
        let to_light = Vec3::new(0.84, 0.40, 0.18).normalize();
        let room = Some((Vec3::new(-8.0, 0.0, -6.0), Vec3::new(8.0, 6.0, 6.0)));
        let c_a = compute_csm_matrices_smart(
            to_light,
            Vec3::new(-0.4, 1.15, -3.1),
            Vec3::new(0.6, 0.45, -4.45),
            Vec3::new(0.5, -0.35, -0.78).normalize(),
            4096,
            1024,
            room,
        );
        let c_b = compute_csm_matrices_smart(
            to_light,
            Vec3::new(2.0, 2.2, 1.0),
            Vec3::new(-8.0, 2.0, -1.0),
            Vec3::new(-0.98, -0.02, -0.2).normalize(),
            4096,
            1024,
            room,
        );
        assert!(c_a.room_locked && c_b.room_locked);
        assert!((c_a.near - c_b.near).abs_diff_eq(Mat4::ZERO, 1e-6));
        for pt in [
            Vec3::new(-7.9, 2.0, 0.0),
            Vec3::new(0.4, 0.5, -4.4),
            Vec3::new(7.9, 3.0, 0.0),
        ] {
            let p = c_a.near.project_point3(pt);
            assert!(p.x.abs() < 0.96 && p.y.abs() < 0.96 && p.z > 0.02 && p.z < 0.98);
        }
    }

    #[test]
    fn tall_wide_walls_cast_shadows_while_floors_skip() {
        assert!(is_flat_floor_box([40.0, 0.5, 40.0], Vec3::ONE));
        assert!(!is_flat_floor_box([30.0, 8.0, 1.0], Vec3::ONE));
        assert!(!is_flat_floor_box([4.0, 0.5, 4.0], Vec3::ONE));
    }
}
