use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use esr_core::MeshShape;
use std::f32::consts::TAU;
use std::path::Path;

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

pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

fn append_gltf_node(
    node: gltf::Node<'_>,
    parent_mat: glam::Mat4,
    buffers: &[gltf::buffer::Data],
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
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
        append_gltf_node(child, world_mat, buffers, vertices, indices);
    }
}

pub fn load_gltf_mesh(path: impl AsRef<Path>) -> Result<MeshData> {
    let p = path.as_ref();
    let (doc, buffers, _) =
        gltf::import(p).with_context(|| format!("Failed to load glTF asset '{}'", p.display()))?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            append_gltf_node(node, glam::Mat4::IDENTITY, &buffers, &mut vertices, &mut indices);
        }
    } else {
        for node in doc.nodes() {
            append_gltf_node(node, glam::Mat4::IDENTITY, &buffers, &mut vertices, &mut indices);
        }
    }
    if vertices.is_empty() {
        anyhow::bail!("glTF asset '{}' contained no triangle mesh geometry", p.display());
    }
    Ok(MeshData { vertices, indices })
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