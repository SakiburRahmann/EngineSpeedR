use glam::{Mat4, Vec3};

pub const CSM_CASCADE_NEAR_EXTENT: f32 = 16.0;
pub const CSM_CASCADE_FAR_EXTENT: f32 = 56.0;

#[derive(Clone, Copy, Debug)]
pub struct CascadeMatrices {
    pub near: Mat4,
    pub far: Mat4,
    pub near_extent: f32,
    pub far_extent: f32,
}

/// Compute a texel-snapped, zenith-safe orthographic light matrix focused on `focus`.
pub fn compute_shadow_matrix(to_light: Vec3, focus: Vec3, extent: f32, cascade_res: u32) -> Mat4 {
    let dir = to_light.normalize_or(Vec3::new(0.4, 0.85, 0.35).normalize());
    let up = if dir.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
    let dist = extent * 2.2;
    let eye = focus + dir * dist;
    let view = Mat4::look_at_rh(eye, focus, up);
    let mut proj = Mat4::orthographic_rh(-extent, extent, -extent, extent, 1.0, dist * 2.6);

    // Snap world origin to exact shadow-map texels to prevent edge swimming as the camera moves.
    let origin_ndc = (proj * view).transform_point3(Vec3::ZERO);
    let half_res = (cascade_res.max(1) as f32) * 0.5;
    let tx = origin_ndc.x * half_res;
    let ty = origin_ndc.y * half_res;
    if tx.is_finite() && ty.is_finite() {
        proj.w_axis.x += (tx.round() - tx) / half_res;
        proj.w_axis.y += (ty.round() - ty) / half_res;
    }
    proj * view
}

/// Compute 2-cascade CSM matrices covering up to ~112 m x 112 m around the camera focus.
pub fn compute_csm_matrices(
    to_light: Vec3,
    cam_target: Vec3,
    cam_forward_xz: Vec3,
    cascade_res: u32,
) -> CascadeMatrices {
    let fwd = Vec3::new(cam_forward_xz.x, 0.0, cam_forward_xz.z).normalize_or(Vec3::ZERO);
    let near_focus = cam_target + fwd * 3.0;
    let far_focus = cam_target + fwd * 10.0;
    CascadeMatrices {
        near: compute_shadow_matrix(to_light, near_focus, CSM_CASCADE_NEAR_EXTENT, cascade_res),
        far: compute_shadow_matrix(to_light, far_focus, CSM_CASCADE_FAR_EXTENT, cascade_res),
        near_extent: CSM_CASCADE_NEAR_EXTENT,
        far_extent: CSM_CASCADE_FAR_EXTENT,
    }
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

        let h = compute_csm_matrices(Vec3::new(1.0, 0.05, 0.0), Vec3::ZERO, Vec3::X, 512);
        assert!(h.near.is_finite() && h.far.is_finite());
    }

    #[test]
    fn tall_wide_walls_cast_shadows_while_floors_skip() {
        assert!(is_flat_floor_box([40.0, 0.5, 40.0], Vec3::ONE));
        assert!(!is_flat_floor_box([30.0, 8.0, 1.0], Vec3::ONE));
        assert!(!is_flat_floor_box([4.0, 0.5, 4.0], Vec3::ONE));
    }
}
