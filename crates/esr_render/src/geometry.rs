use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use esr_core::MeshShape;
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::Path;

use crate::textures::RawTextureData;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

impl Vertex {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        }
    }
}

#[derive(Clone)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

pub struct GltfPbrMaterial {
    pub has_textures: bool,
    pub base_color_factor: [f32; 3],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub emissive_factor: [f32; 3],
    pub albedo_tex: Option<RawTextureData>,
    pub mr_tex: Option<RawTextureData>,
    pub normal_tex: Option<RawTextureData>,
    pub emissive_tex: Option<RawTextureData>,
}

pub struct GltfAssetData {
    pub lod0: MeshData,
    pub lod1: MeshData,
    pub lod2: MeshData,
    pub bound_radius: f32,
    pub material: GltfPbrMaterial,
}

pub fn compute_bound_radius(mesh: &MeshData) -> f32 {
    let mut max_d2 = 0.0f32;
    for v in &mesh.vertices {
        let p = glam::Vec3::from_array(v.position);
        max_d2 = max_d2.max(p.length_squared());
    }
    max_d2.sqrt().max(0.1)
}

/// Fast O(N) spatial vertex-clustering mesh simplifier for automatic glTF LOD generation.
/// Preserves averaged vertex normals & UVs and discards collapsed degenerate triangles.
pub fn simplify_mesh(mesh: &MeshData, grid_dim: u32) -> MeshData {
    let tri_count = mesh.indices.len() / 3;
    if grid_dim < 2 || tri_count <= 24 || mesh.vertices.is_empty() {
        return mesh.clone();
    }
    let mut min_p = glam::Vec3::splat(f32::INFINITY);
    let mut max_p = glam::Vec3::splat(f32::NEG_INFINITY);
    for v in &mesh.vertices {
        let p = glam::Vec3::from_array(v.position);
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let extent = (max_p - min_p).max(glam::Vec3::splat(1e-5));
    let g = grid_dim as f32;
    let inv_cell = glam::Vec3::splat(g) / extent;

    #[derive(Default)]
    struct ClusterAcc {
        pos: glam::Vec3,
        norm: glam::Vec3,
        uv: glam::Vec2,
        count: f32,
        out_idx: u32,
    }

    let mut cell_map: HashMap<(i32, i32, i32), usize> = HashMap::new();
    let mut clusters: Vec<ClusterAcc> = Vec::new();
    let mut remap = vec![0u32; mesh.vertices.len()];

    for (vi, v) in mesh.vertices.iter().enumerate() {
        let p = glam::Vec3::from_array(v.position);
        let q = (p - min_p) * inv_cell;
        let max_c = (grid_dim - 1) as i32;
        let key = (
            (q.x.floor() as i32).clamp(0, max_c),
            (q.y.floor() as i32).clamp(0, max_c),
            (q.z.floor() as i32).clamp(0, max_c),
        );
        let cid = *cell_map.entry(key).or_insert_with(|| {
            let id = clusters.len();
            clusters.push(ClusterAcc { out_idx: id as u32, ..Default::default() });
            id
        });
        let c = &mut clusters[cid];
        c.pos += p;
        c.norm += glam::Vec3::from_array(v.normal);
        c.uv += glam::Vec2::from_array(v.uv);
        c.count += 1.0;
        remap[vi] = c.out_idx;
    }

    let mut new_verts = Vec::with_capacity(clusters.len());
    for c in clusters {
        let inv = 1.0 / c.count.max(1.0);
        new_verts.push(Vertex {
            position: (c.pos * inv).to_array(),
            normal: c.norm.normalize_or(glam::Vec3::Y).to_array(),
            uv: (c.uv * inv).to_array(),
        });
    }

    let mut new_indices = Vec::with_capacity(mesh.indices.len() / 2);
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = remap[tri[0] as usize];
        let b = remap[tri[1] as usize];
        let c = remap[tri[2] as usize];
        if a != b && b != c && a != c {
            new_indices.push(a);
            new_indices.push(b);
            new_indices.push(c);
        }
    }

    if new_indices.is_empty() {
        return mesh.clone();
    }
    MeshData {
        vertices: new_verts,
        indices: new_indices,
    }
}

/// Generate LOD1 (~40% tris) and LOD2 (~15% tris) automatically for imported meshes.
fn simplify_to_target(src: &MeshData, target_tris: usize, start_grid: u32) -> MeshData {
    let mut grid = start_grid.clamp(6, 96);
    let mut best = src.clone();
    for _ in 0..5 {
        let cand = simplify_mesh(src, grid);
        let cand_tris = cand.indices.len() / 3;
        if cand_tris >= 24 && cand_tris < best.indices.len() / 3 {
            best = cand;
        }
        if cand_tris <= target_tris || grid <= 6 {
            break;
        }
        grid = ((grid as f32) * 0.72).round().max(6.0) as u32;
    }
    best
}

pub fn build_gltf_lods(lod0: &MeshData) -> (MeshData, MeshData) {
    let tris = lod0.indices.len() / 3;
    if tris <= 300 {
        return (lod0.clone(), lod0.clone());
    }
    let g1 = ((tris as f32).sqrt() * 0.36).round().clamp(10.0, 64.0) as u32;
    let g2 = ((tris as f32).sqrt() * 0.18).round().clamp(6.0, 32.0) as u32;
    let target1 = (tris * 45 / 100).max(120);
    let target2 = (tris * 18 / 100).max(48);
    let lod1 = simplify_to_target(lod0, target1, g1);
    let lod2 = simplify_to_target(&lod1, target2, g2);
    (lod1, lod2)
}

fn decode_gltf_image(img: &gltf::image::Data, is_srgb: bool, is_normal: bool) -> Option<RawTextureData> {
    let w = img.width;
    let h = img.height;
    let pixels = (w as usize).checked_mul(h as usize)?;
    let mut rgba = Vec::with_capacity(pixels * 4);
    match img.format {
        gltf::image::Format::R8G8B8A8 => {
            if img.pixels.len() < pixels * 4 { return None; }
            rgba.extend_from_slice(&img.pixels[..pixels * 4]);
        }
        gltf::image::Format::R8G8B8 => {
            if img.pixels.len() < pixels * 3 { return None; }
            for rgb in img.pixels[..pixels * 3].as_chunks::<3>().0 {
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        gltf::image::Format::R8G8 => {
            if img.pixels.len() < pixels * 2 { return None; }
            for rg in img.pixels[..pixels * 2].as_chunks::<2>().0 {
                rgba.extend_from_slice(&[rg[0], rg[1], 0, 255]);
            }
        }
        gltf::image::Format::R8 => {
            if img.pixels.len() < pixels { return None; }
            for &r in &img.pixels[..pixels] {
                rgba.extend_from_slice(&[r, r, r, 255]);
            }
        }
        gltf::image::Format::R16G16B16A16 => {
            if img.pixels.len() < pixels * 8 { return None; }
            for px in img.pixels[..pixels * 8].as_chunks::<8>().0 {
                rgba.extend_from_slice(&[px[1], px[3], px[5], px[7]]);
            }
        }
        gltf::image::Format::R16G16B16 => {
            if img.pixels.len() < pixels * 6 { return None; }
            for px in img.pixels[..pixels * 6].as_chunks::<6>().0 {
                rgba.extend_from_slice(&[px[1], px[3], px[5], 255]);
            }
        }
        gltf::image::Format::R16G16 => {
            if img.pixels.len() < pixels * 4 { return None; }
            for px in img.pixels[..pixels * 4].as_chunks::<4>().0 {
                rgba.extend_from_slice(&[px[1], px[3], 0, 255]);
            }
        }
        gltf::image::Format::R16 => {
            if img.pixels.len() < pixels * 2 { return None; }
            for px in img.pixels[..pixels * 2].as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[1], px[1], px[1], 255]);
            }
        }
        _ => return None,
    }
    Some(RawTextureData {
        width: w,
        height: h,
        rgba,
        is_srgb,
        is_normal,
    })
}

fn append_gltf_node(
    node: gltf::Node<'_>,
    parent_mat: glam::Mat4,
    buffers: &[gltf::buffer::Data],
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    first_mat: &mut Option<usize>,
) {
    let local_mat = glam::Mat4::from_cols_array_2d(&node.transform().matrix());
    let world_mat = parent_mat * local_mat;
    let normal_mat = if world_mat.determinant().abs() > 1e-8 {
        world_mat.inverse().transpose()
    } else {
        glam::Mat4::IDENTITY
    };

    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            if first_mat.is_none() {
                if let Some(idx) = prim.material().index() {
                    *first_mat = Some(idx);
                }
            }
            let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let base = vertices.len() as u32;
            for (i, pos) in positions.iter().enumerate() {
                let p_ws = world_mat.transform_point3(glam::Vec3::from_array(*pos));
                let n_raw = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let n_ws = normal_mat
                    .transform_vector3(glam::Vec3::from_array(n_raw))
                    .normalize_or(glam::Vec3::Y);
                vertices.push(Vertex {
                    position: p_ws.to_array(),
                    normal: n_ws.to_array(),
                    uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                });
            }
            if let Some(ind_iter) = reader.read_indices() {
                for idx in ind_iter.into_u32() {
                    indices.push(base + idx);
                }
            } else {
                for i in 0..positions.len() as u32 {
                    indices.push(base + i);
                }
            }
        }
    }

    for child in node.children() {
        append_gltf_node(child, world_mat, buffers, vertices, indices, first_mat);
    }
}

pub fn load_gltf_asset(path: impl AsRef<Path>) -> Result<GltfAssetData> {
    let p = path.as_ref();
    let (doc, buffers, images) =
        gltf::import(p).with_context(|| format!("Failed to load glTF asset '{}'", p.display()))?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut first_mat = None;
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            append_gltf_node(node, glam::Mat4::IDENTITY, &buffers, &mut vertices, &mut indices, &mut first_mat);
        }
    } else {
        for node in doc.nodes() {
            append_gltf_node(node, glam::Mat4::IDENTITY, &buffers, &mut vertices, &mut indices, &mut first_mat);
        }
    }
    if vertices.is_empty() {
        anyhow::bail!("glTF asset '{}' contained no triangle mesh geometry", p.display());
    }

    let lod0 = MeshData { vertices, indices };
    let bound_radius = compute_bound_radius(&lod0);
    let (lod1, lod2) = build_gltf_lods(&lod0);

    let mut material = GltfPbrMaterial {
        has_textures: false,
        base_color_factor: [1.0, 1.0, 1.0],
        metallic_factor: 1.0,
        roughness_factor: 1.0,
        emissive_factor: [0.0, 0.0, 0.0],
        albedo_tex: None,
        mr_tex: None,
        normal_tex: None,
        emissive_tex: None,
    };

    if let Some(mat) = first_mat.and_then(|idx| doc.materials().nth(idx)) {
        let pbr = mat.pbr_metallic_roughness();
        let bc = pbr.base_color_factor();
        material.base_color_factor = [bc[0], bc[1], bc[2]];
        material.metallic_factor = pbr.metallic_factor();
        material.roughness_factor = pbr.roughness_factor();
        material.emissive_factor = mat.emissive_factor();

        if let Some(info) = pbr.base_color_texture() {
            if let Some(img) = images.get(info.texture().source().index()) {
                material.albedo_tex = decode_gltf_image(img, true, false);
            }
        }
        if let Some(info) = pbr.metallic_roughness_texture() {
            if let Some(img) = images.get(info.texture().source().index()) {
                material.mr_tex = decode_gltf_image(img, false, false);
            }
        }
        if let Some(info) = mat.normal_texture() {
            if let Some(img) = images.get(info.texture().source().index()) {
                material.normal_tex = decode_gltf_image(img, false, true);
            }
        }
        if let Some(info) = mat.emissive_texture() {
            if let Some(img) = images.get(info.texture().source().index()) {
                material.emissive_tex = decode_gltf_image(img, true, false);
            }
        }
        material.has_textures = material.albedo_tex.is_some()
            || material.mr_tex.is_some()
            || material.normal_tex.is_some()
            || material.emissive_tex.is_some();
    }

    Ok(GltfAssetData {
        lod0,
        lod1,
        lod2,
        bound_radius,
        material,
    })
}

pub fn load_gltf_mesh(path: impl AsRef<Path>) -> Result<MeshData> {
    Ok(load_gltf_asset(path)?.lod0)
}

pub fn build_unit_box() -> MeshData {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]),
        ([0.0, 0.0, -1.0], [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]]),
        ([1.0, 0.0, 0.0], [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]]),
        ([-1.0, 0.0, 0.0], [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]]),
        ([0.0, 1.0, 0.0], [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]]),
        ([0.0, -1.0, 0.0], [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]]),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (i, (n, corners)) in faces.iter().enumerate() {
        let base = (i * 4) as u32;
        for j in 0..4 {
            vertices.push(Vertex {
                position: corners[j],
                normal: *n,
                uv: uvs[j],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData { vertices, indices }
}

pub fn build_unit_plane() -> MeshData {
    let vertices = vec![
        Vertex { position: [-0.5, 0.0,  0.5], normal: [0.0, 1.0, 0.0], uv: [0.0, 1.0] },
        Vertex { position: [ 0.5, 0.0,  0.5], normal: [0.0, 1.0, 0.0], uv: [1.0, 1.0] },
        Vertex { position: [ 0.5, 0.0, -0.5], normal: [0.0, 1.0, 0.0], uv: [1.0, 0.0] },
        Vertex { position: [-0.5, 0.0, -0.5], normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0] },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData { vertices, indices }
}

pub fn build_unit_sphere(stacks: u32, slices: u32) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * std::f32::consts::PI;
        let sin_p = phi.sin();
        let cos_p = phi.cos();
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = u * TAU;
            let x = sin_p * theta.cos();
            let y = cos_p;
            let z = sin_p * theta.sin();
            vertices.push(Vertex {
                position: [x, y, z],
                normal: [x, y, z],
                uv: [u, v],
            });
        }
    }
    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    MeshData { vertices, indices }
}

pub fn build_unit_cylinder(segments: u32) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=segments {
        let u = i as f32 / segments as f32;
        let a = u * TAU;
        let (x, z) = (a.cos(), a.sin());
        vertices.push(Vertex { position: [x, -0.5, z], normal: [x, 0.0, z], uv: [u, 1.0] });
        vertices.push(Vertex { position: [x,  0.5, z], normal: [x, 0.0, z], uv: [u, 0.0] });
    }
    for i in 0..segments {
        let b = i * 2;
        indices.extend_from_slice(&[b, b + 1, b + 2, b + 2, b + 1, b + 3]);
    }

    let top_center = vertices.len() as u32;
    vertices.push(Vertex { position: [0.0, 0.5, 0.0], normal: [0.0, 1.0, 0.0], uv: [0.5, 0.5] });
    for i in 0..=segments {
        let a = (i as f32 / segments as f32) * TAU;
        let (x, z) = (a.cos(), a.sin());
        vertices.push(Vertex {
            position: [x, 0.5, z],
            normal: [0.0, 1.0, 0.0],
            uv: [x * 0.5 + 0.5, z * 0.5 + 0.5],
        });
    }
    for i in 0..segments {
        indices.extend_from_slice(&[top_center, top_center + 1 + i + 1, top_center + 1 + i]);
    }

    let bot_center = vertices.len() as u32;
    vertices.push(Vertex { position: [0.0, -0.5, 0.0], normal: [0.0, -1.0, 0.0], uv: [0.5, 0.5] });
    for i in 0..=segments {
        let a = (i as f32 / segments as f32) * TAU;
        let (x, z) = (a.cos(), a.sin());
        vertices.push(Vertex {
            position: [x, -0.5, z],
            normal: [0.0, -1.0, 0.0],
            uv: [x * 0.5 + 0.5, z * 0.5 + 0.5],
        });
    }
    for i in 0..segments {
        indices.extend_from_slice(&[bot_center, bot_center + 1 + i, bot_center + 1 + i + 1]);
    }

    MeshData { vertices, indices }
}

pub fn shape_scale(shape: &MeshShape) -> glam::Vec3 {
    match shape {
        MeshShape::Box { size } => glam::Vec3::from_array(*size),
        MeshShape::Sphere { radius } => glam::Vec3::splat(*radius),
        MeshShape::Cylinder { radius, height } => glam::Vec3::new(*radius, *height, *radius),
        MeshShape::Plane { size } => glam::Vec3::new(size[0], 1.0, size[1]),
        MeshShape::Gltf { .. } => glam::Vec3::ONE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gltf_auto_lod_reduces_triangles_progressively() {
        let high = build_unit_sphere(36, 56);
        let t0 = high.indices.len() / 3;
        assert!(t0 > 3000);
        let (lod1, lod2) = build_gltf_lods(&high);
        let t1 = lod1.indices.len() / 3;
        let t2 = lod2.indices.len() / 3;
        assert!(t1 < t0, "LOD1 ({t1}) must have fewer tris than LOD0 ({t0})");
        assert!(t2 < t1, "LOD2 ({t2}) must have fewer tris than LOD1 ({t1})");
        assert!(t2 >= 24, "LOD2 ({t2}) should remain valid geometry");
        let r = compute_bound_radius(&high);
        assert!((r - 1.0).abs() < 0.02);
    }
}
