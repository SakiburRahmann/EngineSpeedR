pub mod font;
pub mod geometry;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use esr_core::{EngineWorld, HudState, Material, MeshShape, PointLight, QualityPreset, Transform};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use wgpu::util::DeviceExt;

use font::glyph_5x7;
use geometry::{
    build_unit_box, build_unit_cylinder, build_unit_plane, build_unit_sphere, load_gltf_mesh,
    shape_scale, MeshData, Vertex,
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RenderStats {
    pub draws: usize,
    pub culled: usize,
    pub triangles: u64,
    pub point_lights: usize,
    pub particles: usize,
    pub bloom_enabled: bool,
    pub aa_mode: String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointLightGpu {
    pos_range: [f32; 4],
    color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    light_dir: [f32; 4],
    light_color: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    fog_color: [f32; 4],
    point_lights: [PointLightGpu; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    base_color: [f32; 4],
    emissive: [f32; 4],
    checker: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniform {
    params: [f32; 4], // x = exposure, y = bloom_strength, z = threshold, w = blur_dir_x
    texel: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParticleCorner {
    corner: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParticleInstance {
    pos_size: [f32; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudVert {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

impl GpuMesh {
    fn upload(device: &wgpu::Device, data: &MeshData) -> Self {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("esr_vb"),
            contents: bytemuck::cast_slice(&data.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("esr_ib"),
            contents: bytemuck::cast_slice(&data.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vb,
            ib,
            index_count: data.indices.len() as u32,
        }
    }
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb3_to_linear(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_channel(rgb[0]),
        srgb_to_linear_channel(rgb[1]),
        srgb_to_linear_channel(rgb[2]),
    ]
}

enum MeshRef {
    Builtin(u8),
    Gltf(String),
}

struct DrawItem {
    mesh: MeshRef,
    uniform: ObjectUniform,
    skip_shadow: bool,
    in_camera: bool,
    in_shadow_range: bool,
}

/// Extract 6 normalized frustum planes (Gribb-Hartmann) from view_proj.
fn extract_frustum_planes(vp: Mat4) -> [Vec4; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    let planes = [
        r3 + r0, // left
        r3 - r0, // right
        r3 + r1, // bottom
        r3 - r1, // top
        r2,      // near (0..1)
        r3 - r2, // far
    ];
    planes.map(|p| {
        let n_len = p.truncate().length().max(1e-6);
        p / n_len
    })
}

fn sphere_in_frustum(planes: &[Vec4; 6], center: Vec3, radius: f32) -> bool {
    for p in planes {
        let dist = p.x * center.x + p.y * center.y + p.z * center.z + p.w;
        if dist < -radius {
            return false;
        }
    }
    true
}

fn compute_shadow_matrix(to_light: Vec3, focus: Vec3, extent: f32, shadow_size: u32) -> Mat4 {
    let dir = to_light.normalize_or(Vec3::new(0.4, 0.85, 0.35).normalize());
    let up = if dir.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
    let dist = extent * 2.2;
    let eye = focus + dir * dist;
    let view = Mat4::look_at_rh(eye, focus, up);
    let mut proj = Mat4::orthographic_rh(-extent, extent, -extent, extent, 1.0, dist * 2.4);

    // Snap world origin to exact shadow-map texels to prevent edge swimming as the camera moves.
    let origin_ndc = (proj * view).transform_point3(Vec3::ZERO);
    let half_res = (shadow_size.max(1) as f32) * 0.5;
    let tx = origin_ndc.x * half_res;
    let ty = origin_ndc.y * half_res;
    if tx.is_finite() && ty.is_finite() {
        proj.w_axis.x += (tx.round() - tx) / half_res;
        proj.w_axis.y += (ty.round() - ty) / half_res;
    }
    proj * view
}

fn safe_normal_matrix(model: Mat4) -> Mat4 {
    if model.determinant().abs() > 1e-8 {
        model.inverse().transpose()
    } else {
        Mat4::IDENTITY
    }
}

fn is_flat_floor_box(size: [f32; 3], entity_scale: Vec3) -> bool {
    let sx = (size[0] * entity_scale.x).abs();
    let sy = (size[1] * entity_scale.y).abs();
    let sz = (size[2] * entity_scale.z).abs();
    let horiz = sx.max(sz);
    horiz > 16.0 && sy <= 1.2 && sy / horiz < 0.08
}

pub fn default_backends() -> wgpu::Backends {
    if let Some(env_b) = wgpu::Backends::from_env() {
        return env_b;
    }
    if cfg!(target_os = "windows") {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::PRIMARY
    }
}

pub struct Renderer {
    pub adapter_name: String,
    pub backend_name: String,
    pub quality: QualityPreset,
    pub width: u32,
    pub height: u32,
    pub color_format: wgpu::TextureFormat,

    global_buf: wgpu::Buffer,
    global_bgl: wgpu::BindGroupLayout,
    object_bgl: wgpu::BindGroupLayout,
    shadow_global_bg: wgpu::BindGroup,
    global_bg: wgpu::BindGroup,

    shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    shadow_size: u32,

    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,

    // HDR + half-res bloom ping-pong targets
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    bloom_a_tex: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    bloom_b_tex: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    aa_tex: wgpu::Texture,
    aa_view: wgpu::TextureView,
    linear_sampler: wgpu::Sampler,
    post_bgl: wgpu::BindGroupLayout,
    post_bright_buf: wgpu::Buffer,
    post_blur_h_buf: wgpu::Buffer,
    post_blur_v_buf: wgpu::Buffer,
    post_comp_buf: wgpu::Buffer,
    post_bright_bg: wgpu::BindGroup,
    post_blur_h_bg: wgpu::BindGroup,
    post_blur_v_bg: wgpu::BindGroup,
    post_comp_bg: wgpu::BindGroup,
    post_fxaa_bg: wgpu::BindGroup,

    shadow_pipeline: wgpu::RenderPipeline,
    main_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    bright_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    tonemap_luma_pipeline: wgpu::RenderPipeline,
    fxaa_pipeline: wgpu::RenderPipeline,
    hud_pipeline: wgpu::RenderPipeline,

    box_mesh: GpuMesh,
    sphere_mesh: GpuMesh,
    cylinder_mesh: GpuMesh,
    plane_mesh: GpuMesh,
    gltf_cache: HashMap<String, GpuMesh>,
    failed_gltf: HashSet<String>,

    particle_quad_vb: wgpu::Buffer,
    particle_inst_buf: wgpu::Buffer,
    particle_cap: usize,

    _hud_atlas_tex: wgpu::Texture,
    hud_bg: wgpu::BindGroup,
    hud_vb: wgpu::Buffer,
    hud_cap: usize,

    obj_pool: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
}

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const AA_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter_info: &wgpu::AdapterInfo,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        quality: QualityPreset,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let shadow_size = quality.shadow_map_size();

        let main_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("esr_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("esr_post_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("post.wgsl").into()),
        });
        let hud_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("esr_hud_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("hud.wgsl").into()),
        });

        let global_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_global_uniform"),
            size: std::mem::size_of::<GlobalUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (shadow_tex, shadow_view) = create_shadow_tex(device, shadow_size);
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("esr_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("esr_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_global_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let shadow_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_shadow_global_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let object_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_object_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_post_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let shadow_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("esr_shadow_global_bg"),
            layout: &shadow_global_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: global_buf.as_entire_binding(),
            }],
        });
        let global_bg = make_global_bg(device, &global_bgl, &global_buf, &shadow_view, &shadow_sampler);

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_shadow_layout"),
            bind_group_layouts: &[&shadow_global_bgl, &object_bgl],
            push_constant_ranges: &[],
        });
        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_main_layout"),
            bind_group_layouts: &[&global_bgl, &object_bgl],
            push_constant_ranges: &[],
        });
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_sky_layout"),
            bind_group_layouts: &[&global_bgl],
            push_constant_ranges: &[],
        });
        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_post_layout"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });
        let hud_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_hud_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let (hud_atlas_tex, hud_atlas_view) = create_hud_font_atlas(device, queue);
        let hud_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("esr_hud_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let hud_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("esr_hud_bg"),
            layout: &hud_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hud_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&hud_sampler),
                },
            ],
        });
        let hud_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_hud_layout"),
            bind_group_layouts: &[&hud_bgl],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_shadow_pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &main_shader,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc()],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_main_pipeline"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &main_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &main_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_sky_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &main_shader,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &main_shader,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_particle_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &main_shader,
                entry_point: Some("vs_particle"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ParticleCorner>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x2,
                        }],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ParticleInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 1,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 16,
                                shader_location: 2,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                        ],
                    },
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &main_shader,
                entry_point: Some("fs_particle"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bright_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_bright", HDR_FORMAT);
        let blur_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_blur", HDR_FORMAT);
        let composite_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_composite", color_format);
        let tonemap_luma_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_tonemap_luma", AA_FORMAT);
        let fxaa_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_fxaa", color_format);

        let hud_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_hud_pipeline"),
            layout: Some(&hud_layout),
            vertex: wgpu::VertexState {
                module: &hud_shader,
                entry_point: Some("vs_hud"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<HudVert>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                        wgpu::VertexAttribute {
                            offset: 8,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                        wgpu::VertexAttribute {
                            offset: 16,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x4,
                        },
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &hud_shader,
                entry_point: Some("fs_hud"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (depth_tex, depth_view) = create_depth_tex(device, width, height);
        let (hdr_tex, hdr_view) = create_hdr_tex(device, "esr_hdr", width, height);
        let bw = (width / 2).max(1);
        let bh = (height / 2).max(1);
        let (bloom_a_tex, bloom_a_view) = create_hdr_tex(device, "esr_bloom_a", bw, bh);
        let (bloom_b_tex, bloom_b_view) = create_hdr_tex(device, "esr_bloom_b", bw, bh);
        let (aa_tex, aa_view) = create_aa_tex(device, width, height);

        let make_post_buf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<PostUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let post_bright_buf = make_post_buf("post_bright");
        let post_blur_h_buf = make_post_buf("post_blur_h");
        let post_blur_v_buf = make_post_buf("post_blur_v");
        let post_comp_buf = make_post_buf("post_comp");

        let post_bright_bg = make_post_bg(device, &post_bgl, &post_bright_buf, &hdr_view, &bloom_b_view, &linear_sampler);
        let post_blur_h_bg = make_post_bg(device, &post_bgl, &post_blur_h_buf, &bloom_a_view, &hdr_view, &linear_sampler);
        let post_blur_v_bg = make_post_bg(device, &post_bgl, &post_blur_v_buf, &bloom_b_view, &hdr_view, &linear_sampler);
        let post_comp_bg = make_post_bg(device, &post_bgl, &post_comp_buf, &hdr_view, &bloom_a_view, &linear_sampler);
        let post_fxaa_bg = make_post_bg(device, &post_bgl, &post_comp_buf, &aa_view, &bloom_a_view, &linear_sampler);

        let quad = [
            ParticleCorner { corner: [-1.0, -1.0] },
            ParticleCorner { corner: [ 1.0, -1.0] },
            ParticleCorner { corner: [ 1.0,  1.0] },
            ParticleCorner { corner: [-1.0, -1.0] },
            ParticleCorner { corner: [ 1.0,  1.0] },
            ParticleCorner { corner: [-1.0,  1.0] },
        ];
        let particle_quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("esr_particle_quad"),
            contents: bytemuck::cast_slice(&quad),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let particle_cap = 2048;
        let particle_inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_particle_inst"),
            size: (particle_cap * std::mem::size_of::<ParticleInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hud_cap = 8192;
        let hud_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_hud_vb"),
            size: (hud_cap * std::mem::size_of::<HudVert>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            adapter_name: adapter_info.name.clone(),
            backend_name: format!("{:?}", adapter_info.backend),
            quality,
            width,
            height,
            color_format,
            global_buf,
            global_bgl,
            object_bgl,
            shadow_global_bg,
            global_bg,
            shadow_tex,
            shadow_view,
            shadow_sampler,
            shadow_size,
            depth_tex,
            depth_view,
            hdr_tex,
            hdr_view,
            bloom_a_tex,
            bloom_a_view,
            bloom_b_tex,
            bloom_b_view,
            aa_tex,
            aa_view,
            linear_sampler,
            post_bgl,
            post_bright_buf,
            post_blur_h_buf,
            post_blur_v_buf,
            post_comp_buf,
            post_bright_bg,
            post_blur_h_bg,
            post_blur_v_bg,
            post_comp_bg,
            post_fxaa_bg,
            shadow_pipeline,
            main_pipeline,
            sky_pipeline,
            particle_pipeline,
            bright_pipeline,
            blur_pipeline,
            composite_pipeline,
            tonemap_luma_pipeline,
            fxaa_pipeline,
            hud_pipeline,
            box_mesh: GpuMesh::upload(device, &build_unit_box()),
            sphere_mesh: GpuMesh::upload(device, &build_unit_sphere(28, 44)),
            cylinder_mesh: GpuMesh::upload(device, &build_unit_cylinder(44)),
            plane_mesh: GpuMesh::upload(device, &build_unit_plane()),
            gltf_cache: HashMap::new(),
            failed_gltf: HashSet::new(),
            particle_quad_vb,
            particle_inst_buf,
            particle_cap,
            _hud_atlas_tex: hud_atlas_tex,
            hud_bg,
            hud_vb,
            hud_cap,
            obj_pool: Vec::new(),
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.width = width;
        self.height = height;
        let (dt, dv) = create_depth_tex(device, width, height);
        self.depth_tex = dt;
        self.depth_view = dv;
        let (ht, hv) = create_hdr_tex(device, "esr_hdr", width, height);
        self.hdr_tex = ht;
        self.hdr_view = hv;
        let bw = (width / 2).max(1);
        let bh = (height / 2).max(1);
        let (at, av) = create_hdr_tex(device, "esr_bloom_a", bw, bh);
        self.bloom_a_tex = at;
        self.bloom_a_view = av;
        let (bt, bv) = create_hdr_tex(device, "esr_bloom_b", bw, bh);
        self.bloom_b_tex = bt;
        self.bloom_b_view = bv;
        let (atx, avx) = create_aa_tex(device, width, height);
        self.aa_tex = atx;
        self.aa_view = avx;

        self.post_bright_bg = make_post_bg(device, &self.post_bgl, &self.post_bright_buf, &self.hdr_view, &self.bloom_b_view, &self.linear_sampler);
        self.post_blur_h_bg = make_post_bg(device, &self.post_bgl, &self.post_blur_h_buf, &self.bloom_a_view, &self.hdr_view, &self.linear_sampler);
        self.post_blur_v_bg = make_post_bg(device, &self.post_bgl, &self.post_blur_v_buf, &self.bloom_b_view, &self.hdr_view, &self.linear_sampler);
        self.post_comp_bg = make_post_bg(device, &self.post_bgl, &self.post_comp_buf, &self.hdr_view, &self.bloom_a_view, &self.linear_sampler);
        self.post_fxaa_bg = make_post_bg(device, &self.post_bgl, &self.post_comp_buf, &self.aa_view, &self.bloom_a_view, &self.linear_sampler);
    }

    pub fn set_quality(&mut self, device: &wgpu::Device, quality: QualityPreset) {
        self.quality = quality;
        let new_size = quality.shadow_map_size();
        if new_size != self.shadow_size {
            self.shadow_size = new_size;
            let (t, v) = create_shadow_tex(device, new_size);
            self.shadow_tex = t;
            self.shadow_view = v;
            self.global_bg = make_global_bg(device, &self.global_bgl, &self.global_buf, &self.shadow_view, &self.shadow_sampler);
        }
    }

    fn ensure_pool(&mut self, device: &wgpu::Device, count: usize) {
        while self.obj_pool.len() < count {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("esr_obj_uniform"),
                size: std::mem::size_of::<ObjectUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("esr_obj_bg"),
                layout: &self.object_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            self.obj_pool.push((buf, bg));
        }
    }

    pub fn reset_scene_caches(&mut self) {
        self.gltf_cache.clear();
        self.failed_gltf.clear();
    }

    fn get_or_load_gltf(&mut self, device: &wgpu::Device, path: &str) {
        if self.gltf_cache.contains_key(path) || self.failed_gltf.contains(path) {
            return;
        }
        match load_gltf_mesh(path) {
            Ok(mesh) => {
                let gpu = GpuMesh::upload(device, &mesh);
                self.gltf_cache.insert(path.to_string(), gpu);
            }
            Err(err) => {
                eprintln!("[speedr] Skipping broken glTF asset '{path}': {err}");
                self.failed_gltf.insert(path.to_string());
            }
        }
    }

    fn resolve_mesh(&self, mr: &MeshRef) -> Option<&GpuMesh> {
        match mr {
            MeshRef::Builtin(0) => Some(&self.box_mesh),
            MeshRef::Builtin(1) => Some(&self.sphere_mesh),
            MeshRef::Builtin(2) => Some(&self.cylinder_mesh),
            MeshRef::Builtin(_) => Some(&self.plane_mesh),
            MeshRef::Gltf(path) => self.gltf_cache.get(path),
        }
    }

    pub fn render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        world: &mut EngineWorld,
    ) -> RenderStats {
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let cam_pos = Vec3::from_array(world.camera.position);
        let cam_target = Vec3::from_array(world.camera.target);
        let forward = (cam_target - cam_pos).normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        let view = Mat4::look_at_rh(cam_pos, cam_target, Vec3::Y);
        let proj = Mat4::perspective_rh(world.camera.fov_deg.to_radians(), aspect, world.camera.near, world.camera.far);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let frustum = extract_frustum_planes(view_proj);

        let to_light = (-Vec3::from_array(world.light.direction)).normalize_or(Vec3::new(0.4, 0.85, 0.35).normalize());
        let shadow_extent = 30.0;
        let light_view_proj = compute_shadow_matrix(to_light, cam_target, shadow_extent, self.shadow_size);

        // Select nearest 16 active dynamic PointLights to the camera
        let mut pl_candidates: Vec<(f32, PointLightGpu)> = Vec::new();
        {
            let mut lq = world.ecs.query::<(&Transform, &PointLight)>();
            for (tf, pl) in lq.iter(&world.ecs) {
                if pl.intensity <= 0.0 || pl.range <= 0.05 {
                    continue;
                }
                let dist_sq = tf.position.distance_squared(cam_pos);
                let lc = srgb3_to_linear(pl.color);
                pl_candidates.push((
                    dist_sq,
                    PointLightGpu {
                        pos_range: [tf.position.x, tf.position.y, tf.position.z, pl.range.max(0.5)],
                        color_intensity: [lc[0], lc[1], lc[2], pl.intensity.max(0.0)],
                    },
                ));
            }
        }
        pl_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut pl_gpu = [PointLightGpu {
            pos_range: [0.0; 4],
            color_intensity: [0.0; 4],
        }; 16];
        let pl_count = pl_candidates.len().min(16);
        for (i, (_, gpu)) in pl_candidates.into_iter().take(16).enumerate() {
            pl_gpu[i] = gpu;
        }

        let lc = srgb3_to_linear(world.light.color);
        let asky = srgb3_to_linear(world.light.ambient_sky);
        let agnd = srgb3_to_linear(world.light.ambient_ground);
        let szen = srgb3_to_linear(world.environment.sky_zenith);
        let shor = srgb3_to_linear(world.environment.sky_horizon);
        let fogc = srgb3_to_linear(world.environment.fog_color);

        let g = GlobalUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
            camera_right: [right.x, right.y, right.z, 0.0],
            camera_up: [up.x, up.y, up.z, 0.0],
            light_dir: [to_light.x, to_light.y, to_light.z, if self.quality.pcf_enabled() { 1.0 } else { 0.0 }],
            light_color: [lc[0], lc[1], lc[2], world.light.intensity],
            ambient_sky: [asky[0], asky[1], asky[2], world.light.ambient_intensity],
            ambient_ground: [agnd[0], agnd[1], agnd[2], world.environment.exposure],
            sky_zenith: [szen[0], szen[1], szen[2], world.environment.fog_density],
            sky_horizon: [shor[0], shor[1], shor[2], 1.0 / (self.shadow_size as f32)],
            fog_color: [fogc[0], fogc[1], fogc[2], pl_count as f32],
            point_lights: pl_gpu,
        };
        queue.write_buffer(&self.global_buf, 0, bytemuck::bytes_of(&g));

        // Gather & frustum-cull draw items
        let mut gltf_paths = Vec::new();
        let mut items: Vec<DrawItem> = Vec::new();
        let mut culled = 0usize;
        {
            let mut q = world.ecs.query::<(&Transform, &MeshShape, Option<&Material>, Option<&PointLight>)>();
            for (tf, shape, mat_opt, light_opt) in q.iter(&world.ecs) {
                let s = shape_scale(shape);
                let bound_r = (tf.scale * s).abs().max_element() * 1.15 + 1.0;
                let (mesh, shape_skip_shadow) = match shape {
                    MeshShape::Box { size } => (MeshRef::Builtin(0), is_flat_floor_box(*size, tf.scale)),
                    MeshShape::Sphere { .. } => (MeshRef::Builtin(1), false),
                    MeshShape::Cylinder { .. } => (MeshRef::Builtin(2), false),
                    MeshShape::Plane { .. } => (MeshRef::Builtin(3), true),
                    MeshShape::Gltf { path } => {
                        gltf_paths.push(path.clone());
                        (MeshRef::Gltf(path.clone()), false)
                    }
                };
                let mat = mat_opt.cloned().unwrap_or_default();
                // Self-luminous light sources should not cast dark shadows unless explicitly forced.
                let is_emissive_light_source = (light_opt.is_some() && mat.emissive_strength >= 0.5)
                    || mat.emissive_strength >= 2.0;
                let casts_shadow = mat.cast_shadow.unwrap_or(!is_emissive_light_source);
                let skip_shadow = shape_skip_shadow || !casts_shadow;

                let in_camera = bound_r >= 25.0 || sphere_in_frustum(&frustum, tf.position, bound_r);
                let in_shadow_range = !skip_shadow && tf.position.distance(cam_target) <= shadow_extent * 1.8 + bound_r;
                if !in_camera {
                    culled += 1;
                    if !in_shadow_range {
                        continue;
                    }
                }

                let model = tf.matrix() * Mat4::from_scale(s);
                let normal_mat = safe_normal_matrix(model);
                let bc = srgb3_to_linear(mat.color);
                let em = srgb3_to_linear(mat.emissive);
                let cc = srgb3_to_linear(mat.checker_color);
                items.push(DrawItem {
                    mesh,
                    skip_shadow,
                    in_camera,
                    in_shadow_range,
                    uniform: ObjectUniform {
                        model: model.to_cols_array_2d(),
                        normal_mat: normal_mat.to_cols_array_2d(),
                        base_color: [bc[0], bc[1], bc[2], mat.metallic],
                        emissive: [em[0] * mat.emissive_strength, em[1] * mat.emissive_strength, em[2] * mat.emissive_strength, mat.roughness],
                        checker: [cc[0], cc[1], cc[2], if mat.checker { mat.checker_scale } else { 0.0 }],
                    },
                });
            }
        }
        for p in gltf_paths {
            self.get_or_load_gltf(device, &p);
        }

        self.ensure_pool(device, items.len());
        for (i, item) in items.iter().enumerate() {
            queue.write_buffer(&self.obj_pool[i].0, 0, bytemuck::bytes_of(&item.uniform));
        }

        // Upload active particle instances
        let particle_count = world.particles.particles.len().min(self.particle_cap);
        if particle_count > 0 {
            let inst: Vec<ParticleInstance> = world
                .particles
                .particles
                .iter()
                .take(particle_count)
                .map(|p| {
                    let c = srgb3_to_linear([p.color[0], p.color[1], p.color[2]]);
                    ParticleInstance {
                        pos_size: [p.position[0], p.position[1], p.position[2], p.size],
                        color: [c[0], c[1], c[2], p.color[3]],
                    }
                })
                .collect();
            queue.write_buffer(&self.particle_inst_buf, 0, bytemuck::cast_slice(&inst));
        }

        // Single encoder/submit per frame for lower DX12 CPU/GPU overhead
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("esr_frame_enc") });
        // 1. Directional Shadow Pass
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("esr_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.shadow_pipeline);
            rp.set_bind_group(0, &self.shadow_global_bg, &[]);
            for (i, item) in items.iter().enumerate() {
                if item.skip_shadow || !item.in_shadow_range {
                    continue;
                }
                if let Some(mesh) = self.resolve_mesh(&item.mesh) {
                    rp.set_bind_group(1, &self.obj_pool[i].1, &[]);
                    rp.set_vertex_buffer(0, mesh.vb.slice(..));
                    rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }
        // 2. Main HDR PBR Pass + Sky Dome + Additive Glowing Particles
        let mut triangles = 0u64;
        let mut drawn = 0usize;
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("esr_hdr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: shor[0] as f64, g: shor[1] as f64, b: shor[2] as f64, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.main_pipeline);
            rp.set_bind_group(0, &self.global_bg, &[]);
            for (i, item) in items.iter().enumerate() {
                if !item.in_camera {
                    continue;
                }
                if let Some(mesh) = self.resolve_mesh(&item.mesh) {
                    rp.set_bind_group(1, &self.obj_pool[i].1, &[]);
                    rp.set_vertex_buffer(0, mesh.vb.slice(..));
                    rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..mesh.index_count, 0, 0..1);
                    drawn += 1;
                    triangles += (mesh.index_count / 3) as u64;
                }
            }

            rp.set_pipeline(&self.sky_pipeline);
            rp.set_bind_group(0, &self.global_bg, &[]);
            rp.draw(0..3, 0..1);

            if particle_count > 0 {
                rp.set_pipeline(&self.particle_pipeline);
                rp.set_bind_group(0, &self.global_bg, &[]);
                rp.set_vertex_buffer(0, self.particle_quad_vb.slice(..));
                rp.set_vertex_buffer(1, self.particle_inst_buf.slice(..));
                rp.draw(0..6, 0..particle_count as u32);
                triangles += (particle_count * 2) as u64;
            }
        }

        // 3. Fast Half-Res Bloom Pass (enabled on Medium / High)
        let bloom_enabled = self.quality.bloom_enabled() && world.environment.bloom_strength > 0.001;
        let bw = (self.width / 2).max(1) as f32;
        let bh = (self.height / 2).max(1) as f32;
        let bright_u = PostUniform {
            params: [world.environment.exposure, world.environment.bloom_strength, world.environment.bloom_threshold, 0.0],
            texel: [1.0 / (self.width as f32), 1.0 / (self.height as f32), 0.0, 0.0],
        };
        let blur_h_u = PostUniform {
            params: [world.environment.exposure, world.environment.bloom_strength, world.environment.bloom_threshold, 1.0],
            texel: [1.2 / bw, 1.2 / bh, 0.0, 0.0],
        };
        let blur_v_u = PostUniform {
            params: [world.environment.exposure, world.environment.bloom_strength, world.environment.bloom_threshold, 0.0],
            texel: [1.2 / bw, 1.2 / bh, 0.0, 0.0],
        };
        let comp_u = PostUniform {
            params: [
                world.environment.exposure,
                if bloom_enabled { world.environment.bloom_strength } else { 0.0 },
                world.environment.bloom_threshold,
                0.0,
            ],
            texel: [1.0 / (self.width as f32), 1.0 / (self.height as f32), 0.0, 0.0],
        };
        queue.write_buffer(&self.post_bright_buf, 0, bytemuck::bytes_of(&bright_u));
        queue.write_buffer(&self.post_blur_h_buf, 0, bytemuck::bytes_of(&blur_h_u));
        queue.write_buffer(&self.post_blur_v_buf, 0, bytemuck::bytes_of(&blur_v_u));
        queue.write_buffer(&self.post_comp_buf, 0, bytemuck::bytes_of(&comp_u));

        if bloom_enabled {
            run_post_pass(&mut enc, "esr_bloom_bright", &self.bloom_a_view, &self.bright_pipeline, &self.post_bright_bg);
            run_post_pass(&mut enc, "esr_bloom_blur_h", &self.bloom_b_view, &self.blur_pipeline, &self.post_blur_h_bg);
            run_post_pass(&mut enc, "esr_bloom_blur_v", &self.bloom_a_view, &self.blur_pipeline, &self.post_blur_v_bg);
        }

        // 4. ACES Tonemap + Bloom + FXAA 3.11 (Medium/High) + Crisp HUD Overlay
        let fxaa_enabled = self.quality.fxaa_enabled();
        if fxaa_enabled {
            run_post_pass(&mut enc, "esr_tonemap_luma", &self.aa_view, &self.tonemap_luma_pipeline, &self.post_comp_bg);
        }

        let hud_verts = build_hud_vertices(&world.hud, self.width as f32, self.height as f32);
        let hud_count = hud_verts.len().min(self.hud_cap);
        if hud_count > 0 {
            queue.write_buffer(&self.hud_vb, 0, bytemuck::cast_slice(&hud_verts[..hud_count]));
        }

        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("esr_composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if fxaa_enabled {
                rp.set_pipeline(&self.fxaa_pipeline);
                rp.set_bind_group(0, &self.post_fxaa_bg, &[]);
            } else {
                rp.set_pipeline(&self.composite_pipeline);
                rp.set_bind_group(0, &self.post_comp_bg, &[]);
            }
            rp.draw(0..3, 0..1);

            if hud_count > 0 {
                rp.set_pipeline(&self.hud_pipeline);
                rp.set_bind_group(0, &self.hud_bg, &[]);
                rp.set_vertex_buffer(0, self.hud_vb.slice(..));
                rp.draw(0..hud_count as u32, 0..1);
            }
        }

        queue.submit(std::iter::once(enc.finish()));
        RenderStats {
            draws: drawn,
            culled,
            triangles,
            point_lights: pl_count,
            particles: particle_count,
            bloom_enabled,
            aa_mode: if fxaa_enabled { "fxaa".to_string() } else { "none".to_string() },
        }
    }
}

const ATLAS_W: u32 = 128;
const ATLAS_H: u32 = 64;
const ATLAS_CELL: u32 = 8;
const ATLAS_COLS: u32 = ATLAS_W / ATLAS_CELL;
const SOLID_UV: [f32; 2] = [4.0 / ATLAS_W as f32, 60.0 / ATLAS_H as f32];

fn create_hud_font_atlas(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::Texture, wgpu::TextureView) {
    let mut pixels = vec![0u8; (ATLAS_W * ATLAS_H) as usize];
    for code in 32u8..=95u8 {
        let idx = (code - 32) as u32;
        let col = idx % ATLAS_COLS;
        let row = idx / ATLAS_COLS;
        let ox = col * ATLAS_CELL;
        let oy = row * ATLAS_CELL;
        let glyph = glyph_5x7(code as char);
        for (ry, row_bits) in glyph.iter().enumerate() {
            for cx in 0..5u32 {
                if (row_bits >> (4 - cx)) & 1 == 1 {
                    let px = ox + cx;
                    let py = oy + ry as u32;
                    pixels[(py * ATLAS_W + px) as usize] = 255;
                }
            }
        }
    }
    // Solid white 8x8 block at cell (0, 7) for bars, backdrops, and crosshair with zero branching.
    for dy in 0..ATLAS_CELL {
        for dx in 0..ATLAS_CELL {
            let py = 7 * ATLAS_CELL + dy;
            pixels[(py * ATLAS_W + dx) as usize] = 255;
        }
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_hud_font_atlas"),
        size: wgpu::Extent3d { width: ATLAS_W, height: ATLAS_H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(ATLAS_W),
            rows_per_image: Some(ATLAS_H),
        },
        wgpu::Extent3d { width: ATLAS_W, height: ATLAS_H, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn glyph_uv_rect(ch: char) -> (f32, f32, f32, f32) {
    let up = ch.to_ascii_uppercase();
    let code = if (32..=95).contains(&(up as u32)) { up as u32 } else { b' ' as u32 };
    let idx = code - 32;
    let col = idx % ATLAS_COLS;
    let row = idx / ATLAS_COLS;
    let x0 = (col * ATLAS_CELL) as f32;
    let y0 = (row * ATLAS_CELL) as f32;
    (
        x0 / ATLAS_W as f32,
        y0 / ATLAS_H as f32,
        (x0 + 5.0) / ATLAS_W as f32,
        (y0 + 7.0) / ATLAS_H as f32,
    )
}

fn build_hud_vertices(hud: &HudState, width: f32, height: f32) -> Vec<HudVert> {
    let mut verts = Vec::with_capacity(256);
    let push_quad = |verts: &mut Vec<HudVert>, x_px: f32, y_px: f32, w_px: f32, h_px: f32, u0: f32, v0: f32, u1: f32, v1: f32, color: [f32; 4]| {
        let x0 = (x_px / width) * 2.0 - 1.0;
        let x1 = ((x_px + w_px) / width) * 2.0 - 1.0;
        let y0 = 1.0 - (y_px / height) * 2.0;
        let y1 = 1.0 - ((y_px + h_px) / height) * 2.0;
        verts.push(HudVert { pos: [x0, y0], uv: [u0, v0], color });
        verts.push(HudVert { pos: [x1, y0], uv: [u1, v0], color });
        verts.push(HudVert { pos: [x1, y1], uv: [u1, v1], color });
        verts.push(HudVert { pos: [x0, y0], uv: [u0, v0], color });
        verts.push(HudVert { pos: [x1, y1], uv: [u1, v1], color });
        verts.push(HudVert { pos: [x0, y1], uv: [u0, v1], color });
    };
    let push_rect = |verts: &mut Vec<HudVert>, x_px: f32, y_px: f32, w_px: f32, h_px: f32, color: [f32; 4]| {
        push_quad(verts, x_px, y_px, w_px, h_px, SOLID_UV[0], SOLID_UV[1], SOLID_UV[0], SOLID_UV[1], color);
    };

    for bar in &hud.bars {
        let bx = bar.x * width;
        let by = bar.y * height;
        let bw = bar.width * width;
        let bh = bar.height * height;
        push_rect(&mut verts, bx - 2.0, by - 2.0, bw + 4.0, bh + 4.0, [0.02, 0.04, 0.08, 0.85]);
        push_rect(&mut verts, bx, by, bw, bh, bar.bg_color);
        push_rect(&mut verts, bx, by, bw * bar.value.clamp(0.0, 1.0), bh, bar.fill_color);
    }

    for item in &hud.texts {
        let px_size = (item.scale * 3.0).max(2.0);
        let char_w = 6.0 * px_size;
        let glyph_w = 5.0 * px_size;
        let text_h = 7.0 * px_size;
        let text_w = (item.text.chars().count() as f32) * char_w;
        let ox = item.x * width;
        let oy = item.y * height;
        // Clean dark backdrop for crisp legibility over any 3D scene
        push_rect(&mut verts, ox - 8.0, oy - 6.0, text_w + 14.0, text_h + 12.0, [0.02, 0.04, 0.09, 0.62]);
        for (ci, ch) in item.text.chars().enumerate() {
            if ch == ' ' {
                continue;
            }
            let (u0, v0, u1, v1) = glyph_uv_rect(ch);
            let gx = ox + (ci as f32) * char_w;
            push_quad(&mut verts, gx, oy, glyph_w, text_h, u0, v0, u1, v1, item.color);
        }
    }

    if hud.crosshair {
        let cx = width * 0.5;
        let cy = height * 0.5;
        let c = [0.95, 0.98, 1.0, 0.85];
        push_rect(&mut verts, cx - 10.0, cy - 1.0, 7.0, 2.0, c);
        push_rect(&mut verts, cx + 3.0, cy - 1.0, 7.0, 2.0, c);
        push_rect(&mut verts, cx - 1.0, cy - 10.0, 2.0, 7.0, c);
        push_rect(&mut verts, cx - 1.0, cy + 3.0, 2.0, 7.0, c);
    }

    verts
}

fn run_post_pass(
    enc: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
) {
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    rp.set_pipeline(pipeline);
    rp.set_bind_group(0, bg, &[]);
    rp.draw(0..3, 0..1);
}

fn make_post_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs_entry),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_post"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn create_shadow_tex(device: &wgpu::Device, size: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_shadow_map"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_depth_tex(device: &wgpu::Device, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_depth"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}



fn create_hdr_tex(device: &wgpu::Device, label: &str, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_aa_tex(device: &wgpu::Device, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_aa_luma"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: AA_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn make_global_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    shadow_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("esr_global_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(shadow_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(shadow_sampler) },
        ],
    })
}

fn make_post_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    tex1: &wgpu::TextureView,
    tex2: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("esr_post_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(tex1) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(tex2) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

pub struct HeadlessContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: Renderer,
    target_tex: wgpu::Texture,
    target_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

impl HeadlessContext {
    pub fn new(width: u32, height: u32, quality: QualityPreset) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: default_backends(),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .context("No compatible GPU adapter found")?;
        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("esr_headless_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))
        .context("Failed to create GPU device")?;

        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let renderer = Renderer::new(&device, &queue, &adapter_info, format, width, height, quality);
        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("esr_headless_target"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_readback"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            renderer,
            target_tex,
            target_view,
            readback_buf,
            padded_bytes_per_row,
        })
    }

    pub fn render_to_png(&mut self, world: &mut EngineWorld, output: impl AsRef<Path>) -> Result<RenderStats> {
        let stats = self.renderer.render_to_view(&self.device, &self.queue, &self.target_view, world);
        let w = self.renderer.width;
        let h = self.renderer.height;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("esr_copy_enc") });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().context("GPU readback channel closed")??;

        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        let row_bytes = (w * 4) as usize;
        for row in 0..h as usize {
            let start = row * self.padded_bytes_per_row as usize;
            pixels.extend_from_slice(&data[start..start + row_bytes]);
        }
        drop(data);
        self.readback_buf.unmap();

        let out_path = output.as_ref();
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        image::save_buffer(out_path, &pixels, w, h, image::ColorType::Rgba8)
            .with_context(|| format!("Failed to save screenshot '{}'", out_path.display()))?;
        Ok(stats)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_matrix_is_finite_for_zenith_sun() {
        let m = compute_shadow_matrix(Vec3::Y, Vec3::new(10.0, 0.0, -5.0), 30.0, 1024);
        assert!(m.is_finite());
        let m2 = compute_shadow_matrix(Vec3::NEG_Y, Vec3::ZERO, 30.0, 2048);
        assert!(m2.is_finite());
    }

    #[test]
    fn safe_normal_matrix_guards_singular_scale() {
        let singular = Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0));
        let n = safe_normal_matrix(singular);
        assert!(n.is_finite());
        assert_eq!(n, Mat4::IDENTITY);
    }

    #[test]
    fn tall_wide_walls_cast_shadows_while_floors_skip() {
        assert!(is_flat_floor_box([40.0, 0.5, 40.0], Vec3::ONE));
        assert!(!is_flat_floor_box([30.0, 8.0, 1.0], Vec3::ONE));
        assert!(!is_flat_floor_box([4.0, 0.5, 4.0], Vec3::ONE));
    }

    #[test]
    fn hud_atlas_emits_one_quad_per_character() {
        let mut hud = HudState::default();
        hud.set_text("score", "ABCD".to_string(), 0.02, 0.02, 1.0, [1.0, 1.0, 1.0, 1.0]);
        let verts = build_hud_vertices(&hud, 1280.0, 720.0);
        // 1 backdrop quad + 4 glyph quads = 5 quads = 30 vertices (was ~1000 verts!)
        assert_eq!(verts.len(), 30);
    }
}
