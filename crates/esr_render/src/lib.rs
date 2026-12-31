pub mod cache;
pub mod device_profile;
pub mod drs;
pub mod font;
pub mod geometry;
pub mod headless;
pub mod hud;
pub mod ibl;
pub mod shadow;
pub mod textures;

use bytemuck::{Pod, Zeroable};
use esr_core::{EngineWorld, Material, MeshShape, PointLight, QualityPreset, Transform};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

use cache::{recommended_mesh_budget, ByteSized, LruByteCache};
use device_profile::{build_profile, DeviceProfile};
pub use drs::DrsController;
use geometry::{
    build_unit_box, build_unit_cylinder, build_unit_plane, build_unit_sphere, load_gltf_asset,
    shape_scale, MeshData, Vertex,
};
pub use headless::HeadlessContext;
use textures::{recommended_max_tex_dim, upload_mipmapped_texture, RawTextureData};
use hud::{build_hud_vertices_into, create_hud_font_atlas, HudVert};
use shadow::{compute_csm_matrices_smart, is_flat_floor_box};

const FALLBACK_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

fn quality_level(q: QualityPreset) -> u8 {
    match q {
        QualityPreset::Low => 0,
        QualityPreset::Medium => 1,
        QualityPreset::High => 2,
    }
}
const AA_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const INITIAL_INSTANCE_CAP: usize = 4096;
const INSTANCE_SHRINK_IDLE_FRAMES: u32 = 300;
const MESH_BOX: u32 = 0;
const MESH_SPHERE_LOD0: u32 = 1;
const MESH_SPHERE_LOD1: u32 = 2;
const MESH_SPHERE_LOD2: u32 = 3;
const MESH_CYL_LOD0: u32 = 4;
const MESH_CYL_LOD1: u32 = 5;
const MESH_CYL_LOD2: u32 = 6;
const MESH_PLANE: u32 = 7;
const FIRST_GLTF_MESH_ID: u32 = 8;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RenderStats {
    /// Total mesh instances drawn in the main pass.
    pub draws: usize,
    /// Actual GPU instanced draw calls across main + shadow passes (O(unique meshes)).
    pub draw_calls: usize,
    pub culled: usize,
    pub triangles: u64,
    pub point_lights: usize,
    pub particles: usize,
    pub bloom_enabled: bool,
    pub aa_mode: String,
    pub csm_cascades: u32,
    pub csm_far_skipped: bool,
    pub render_scale: f32,
    pub mesh_cache_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointLightGpu {
    pos_range: [f32; 4],
    color_intensity: [f32; 4],
    spot_dir_inner: [f32; 4],
    spot_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj_0: [[f32; 4]; 4],
    light_view_proj_1: [[f32; 4]; 4],
    shadow_params: [f32; 4],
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
    env_box_min: [f32; 4],
    env_box_max: [f32; 4],
    env_probe_pos: [f32; 4],
    irrad_min: [f32; 4],
    irrad_max: [f32; 4],
    env_sh: [[f32; 4]; 9],
    point_lights: [PointLightGpu; 16],
}

/// Per-instance GPU payload: 160 bytes, 16-byte aligned, 13/16 vertex attributes (portable).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectInstance {
    model: [[f32; 4]; 4],
    normal_c0: [f32; 4],
    normal_c1: [f32; 4],
    normal_c2: [f32; 4],
    base_color: [f32; 4],
    emissive: [f32; 4],
    checker: [f32; 4],
}

impl ObjectInstance {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        const ATTRS: [wgpu::VertexAttribute; 10] = [
            wgpu::VertexAttribute { offset: 0, shader_location: 3, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 16, shader_location: 4, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 32, shader_location: 5, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 48, shader_location: 6, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 64, shader_location: 7, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 80, shader_location: 8, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 96, shader_location: 9, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 112, shader_location: 10, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 128, shader_location: 11, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 144, shader_location: 12, format: wgpu::VertexFormat::Float32x4 },
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ObjectInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &ATTRS,
        }
    }

    fn shadow_desc() -> wgpu::VertexBufferLayout<'static> {
        const ATTRS: [wgpu::VertexAttribute; 4] = [
            wgpu::VertexAttribute { offset: 0, shader_location: 3, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 16, shader_location: 4, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 32, shader_location: 5, format: wgpu::VertexFormat::Float32x4 },
            wgpu::VertexAttribute { offset: 48, shader_location: 6, format: wgpu::VertexFormat::Float32x4 },
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ObjectInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &ATTRS,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniform {
    params: [f32; 4],
    texel: [f32; 4],
    vol_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AoUniform {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    light_view_proj_0: [[f32; 4]; 4],
    camera_pos: [f32; 4],   // xyz = cam pos, w = full_w
    light_dir: [f32; 4],    // xyz = dir toward sun, w = full_h
    ao_params: [f32; 4],    // x = ao_strength, y = contact_shadow_len, z = 1/ao_w, w = 1/ao_h
    vol_params: [f32; 4],   // x = vol_strength, y = 1/vol_w, z = vol_steps, w = 1/vol_h
    room_min: [f32; 4],     // xyz = enclosed room AABB min
    room_max: [f32; 4],     // xyz = enclosed room AABB max, w = 1.0 if enclosed
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrefilterUniform {
    face_roughness: [f32; 4], // x = face, y = roughness, z = sample_count, w = src_size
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

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    gpu_bytes: usize,
}

impl GpuMesh {
    fn upload(device: &wgpu::Device, data: &MeshData) -> Self {
        let vb_bytes = std::mem::size_of_val(data.vertices.as_slice());
        let ib_bytes = std::mem::size_of_val(data.indices.as_slice());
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
            gpu_bytes: vb_bytes + ib_bytes,
        }
    }
}

impl ByteSized for GpuMesh {
    fn byte_size(&self) -> usize {
        self.gpu_bytes
    }
}

/// Complete cached glTF asset: 3 LOD mesh tiers + exact bounding radius + mipmapped PBR textures.
struct GpuGltfAsset {
    lod0: GpuMesh,
    lod1: GpuMesh,
    lod2: GpuMesh,
    bound_radius: f32,
    has_textures: bool,
    base_color_factor: [f32; 3],
    metallic_factor: f32,
    roughness_factor: f32,
    emissive_factor: [f32; 3],
    _albedo_tex: Option<wgpu::Texture>,
    _mr_tex: Option<wgpu::Texture>,
    _normal_tex: Option<wgpu::Texture>,
    _emissive_tex: Option<wgpu::Texture>,
    mat_bg: wgpu::BindGroup,
    total_bytes: usize,
}

impl GpuGltfAsset {
    fn lod_mesh(&self, lod: u32) -> &GpuMesh {
        match lod {
            0 => &self.lod0,
            1 => &self.lod1,
            _ => &self.lod2,
        }
    }
}

impl ByteSized for GpuGltfAsset {
    fn byte_size(&self) -> usize {
        self.total_bytes
    }
}

#[derive(Clone, Copy, Debug)]
struct DrawBatch {
    mesh_id: u32,
    start: usize,
    count: u32,
}

#[inline]
fn srgb_to_linear_channel(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c * (1.0 / 12.92)
    } else {
        c * (c * (c * 0.305_306 + 0.682_171_1) + 0.012_522_9)
    }
}

fn srgb3_to_linear(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_channel(rgb[0]),
        srgb_to_linear_channel(rgb[1]),
        srgb_to_linear_channel(rgb[2]),
    ]
}

fn extract_frustum_planes(vp: Mat4) -> [Vec4; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2].map(|p| {
        let n_len = p.truncate().length().max(1e-6);
        p / n_len
    })
}

fn sphere_in_frustum(planes: &[Vec4; 6], center: Vec3, radius: f32) -> bool {
    for p in planes {
        if p.x * center.x + p.y * center.y + p.z * center.z + p.w < -radius {
            return false;
        }
    }
    true
}

/// Exact analytical normal matrix for TRS transforms (no 4x4 matrix inverse!).
#[inline]
fn fast_normal_matrix(tf: &Transform, shape_scale: Vec3) -> Mat4 {
    let s = tf.scale * shape_scale;
    let rot = Mat4::from_quat(tf.rotation);
    let inv_s = Vec3::new(
        if s.x.abs() > 1e-5 { 1.0 / s.x } else { 0.0 },
        if s.y.abs() > 1e-5 { 1.0 / s.y } else { 0.0 },
        if s.z.abs() > 1e-5 { 1.0 / s.z } else { 0.0 },
    );
    Mat4::from_cols(
        rot.x_axis * inv_s.x,
        rot.y_axis * inv_s.y,
        rot.z_axis * inv_s.z,
        Vec4::W,
    )
}

#[cfg(test)]
fn safe_normal_matrix(model: Mat4) -> Mat4 {
    if model.determinant().abs() > 1e-8 {
        model.inverse().transpose()
    } else {
        Mat4::IDENTITY
    }
}

/// Group tagged `(mesh_id, instance)` items into contiguous GPU batches inside `upload_out`.
fn pack_instanced_batches<T: Copy>(
    tagged: &mut [(u32, T)],
    upload_out: &mut Vec<T>,
    batches_out: &mut Vec<DrawBatch>,
) {
    batches_out.clear();
    if tagged.is_empty() {
        return;
    }
    tagged.sort_unstable_by_key(|(mesh_id, _)| *mesh_id);
    let mut i = 0;
    while i < tagged.len() {
        let mesh_id = tagged[i].0;
        let start = upload_out.len();
        while i < tagged.len() && tagged[i].0 == mesh_id {
            upload_out.push(tagged[i].1);
            i += 1;
        }
        let count = (upload_out.len() - start) as u32;
        batches_out.push(DrawBatch {
            mesh_id,
            start,
            count,
        });
    }
}



/// Screen-space coverage LOD selector (0 = full, 1 = mid ~4x fewer tris, 2 = far ~13x fewer tris).
pub fn select_mesh_lod(dist: f32, world_radius: f32, fov_rad: f32) -> u8 {
    let half_tan = (fov_rad * 0.5).tan().max(0.05);
    let proj_frac = (world_radius.max(0.05) * 2.0) / (dist.max(0.01) * 2.0 * half_tan);
    if proj_frac >= 0.16 {
        0
    } else if proj_frac >= 0.065 {
        1
    } else {
        2
    }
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
    adapter_info: wgpu::AdapterInfo,
    device_limits: wgpu::Limits,
    pub profile: DeviceProfile,
    pub quality: QualityPreset,
    pub width: u32,
    pub height: u32,
    pub render_scale: f32,
    pub lod_enabled: bool,
    internal_w: u32,
    internal_h: u32,
    pub color_format: wgpu::TextureFormat,
    hdr_format: wgpu::TextureFormat,

    frame_index: u64,

    global_buf: wgpu::Buffer,
    global_bgl: wgpu::BindGroupLayout,
    shadow_global_bg: wgpu::BindGroup,
    global_bg: wgpu::BindGroup,

    mat_bgl: wgpu::BindGroupLayout,
    mat_sampler: wgpu::Sampler,
    default_mat_bg: wgpu::BindGroup,
    _default_white_tex: wgpu::Texture,
    default_white_view: wgpu::TextureView,
    _default_normal_tex: wgpu::Texture,
    default_normal_view: wgpu::TextureView,
    _default_black_tex: wgpu::Texture,
    default_black_view: wgpu::TextureView,
    max_gltf_tex_dim: u32,

    shadow_tex_0: wgpu::Texture,
    shadow_view_0: wgpu::TextureView,
    shadow_tex_1: wgpu::Texture,
    shadow_view_1: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    env_cube_tex: wgpu::Texture,
    env_cube_view: wgpu::TextureView,
    irrad_vol_tex: wgpu::Texture,
    irrad_vol_view: wgpu::TextureView,
    _brdf_lut_tex: wgpu::Texture,
    brdf_lut_view: wgpu::TextureView,
    env_sampler: wgpu::Sampler,
    env_probe_hash: u64,
    env_probe_valid: bool,
    env_probe_gpu_dirty: bool,
    env_probe_last_frame: u64,
    env_box_min: [f32; 4],
    env_box_max: [f32; 4],
    env_probe_pos: [f32; 4],
    irrad_min: [f32; 4],
    irrad_max: [f32; 4],
    env_sh: [[f32; 4]; 9],
    csm_near_res: u32,
    csm_far_res: u32,
    env_cube_size: u32,
    env_max_mip: u32,
    last_near_focus: Vec3,
    last_near_light_dir: Vec3,
    last_near_vp: Mat4,
    last_near_valid: bool,
    last_near_hash: u64,
    last_far_focus: Vec3,
    last_light_dir: Vec3,
    last_far_vp: Mat4,
    last_far_valid: bool,
    last_room_locked: bool,
    far_shadow_age: u32,

    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,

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
    ao_a_tex: wgpu::Texture,
    ao_a_view: wgpu::TextureView,
    ao_b_tex: wgpu::Texture,
    ao_b_view: wgpu::TextureView,
    _ao_white_tex: wgpu::Texture,
    ao_white_view: wgpu::TextureView,
    ao_bgl: wgpu::BindGroupLayout,
    ao_buf: wgpu::Buffer,
    ao_bg: wgpu::BindGroup,
    ao_blur_bg: wgpu::BindGroup,
    ao_blur_v_bg: wgpu::BindGroup,
    vol_a_tex: wgpu::Texture,
    vol_a_view: wgpu::TextureView,
    vol_b_tex: wgpu::Texture,
    vol_b_view: wgpu::TextureView,
    _vol_zero_tex: wgpu::Texture,
    vol_zero_view: wgpu::TextureView,
    vol_blur_h_bg: wgpu::BindGroup,
    vol_blur_v_bg: wgpu::BindGroup,

    probe_global_bgl: wgpu::BindGroupLayout,
    probe_ds_bgl: wgpu::BindGroupLayout,
    probe_pf_bgl: wgpu::BindGroupLayout,
    probe_color_pipeline: wgpu::RenderPipeline,
    probe_planar_pipeline: wgpu::RenderPipeline,
    probe_sky_pipeline: wgpu::RenderPipeline,
    probe_ds_pipeline: wgpu::RenderPipeline,
    probe_box_ds_pipeline: wgpu::RenderPipeline,
    probe_pf_pipeline: wgpu::RenderPipeline,
    planar_blur_h_pipeline: wgpu::RenderPipeline,
    planar_blur_v_pipeline: wgpu::RenderPipeline,

    planar_tex: wgpu::Texture,
    planar_view: wgpu::TextureView,
    planar_mip_views: [wgpu::TextureView; 4],
    planar_tmp_tex: wgpu::Texture,
    planar_tmp_mip_views: [wgpu::TextureView; 4],
    planar_depth_tex: wgpu::Texture,
    planar_depth_view: wgpu::TextureView,
    planar_blur_h_bgs: [wgpu::BindGroup; 3],
    planar_blur_v_bgs: [wgpu::BindGroup; 3],
    planar_global_buf: wgpu::Buffer,
    planar_global_bg: wgpu::BindGroup,

    shadow_pipeline_0: wgpu::RenderPipeline,
    shadow_pipeline_1: wgpu::RenderPipeline,
    depth_prepass_pipeline: wgpu::RenderPipeline,
    main_layout: wgpu::PipelineLayout,
    main_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    ao_pipeline: wgpu::RenderPipeline,
    ao_blur_pipeline: wgpu::RenderPipeline,
    ao_blur_v_pipeline: wgpu::RenderPipeline,
    vol_raw_pipeline: wgpu::RenderPipeline,
    vol_blur_h_pipeline: wgpu::RenderPipeline,
    vol_blur_v_pipeline: wgpu::RenderPipeline,
    bright_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    composite_aa_pipeline: wgpu::RenderPipeline,
    tonemap_luma_pipeline: wgpu::RenderPipeline,
    fxaa_pipeline: wgpu::RenderPipeline,
    hud_pipeline: wgpu::RenderPipeline,

    box_mesh: GpuMesh,
    sphere_lod0: GpuMesh,
    sphere_lod1: GpuMesh,
    sphere_lod2: GpuMesh,
    cylinder_lod0: GpuMesh,
    cylinder_lod1: GpuMesh,
    cylinder_lod2: GpuMesh,
    plane_mesh: GpuMesh,
    mesh_cache: LruByteCache<GpuGltfAsset>,

    instance_buf: wgpu::Buffer,
    instance_cap: usize,
    low_usage_frames: u32,

    particle_quad_vb: wgpu::Buffer,
    particle_inst_buf: wgpu::Buffer,
    particle_cap: usize,

    _hud_atlas_tex: wgpu::Texture,
    hud_bg: wgpu::BindGroup,
    hud_vb: wgpu::Buffer,
    hud_cap: usize,

    // Persistent per-frame scratch buffers (zero steady-state heap allocations)
    scratch_gltf_paths: Vec<String>,
    scratch_gltf_ids: HashMap<String, u32>,
    scratch_main: Vec<(u32, ObjectInstance)>,
    scratch_c0: Vec<(u32, ObjectInstance)>,
    scratch_c1: Vec<(u32, ObjectInstance)>,
    scratch_upload: Vec<ObjectInstance>,
    scratch_main_batches: Vec<DrawBatch>,
    scratch_c0_batches: Vec<DrawBatch>,
    scratch_c1_batches: Vec<DrawBatch>,
    scratch_planar: Vec<(u32, ObjectInstance)>,
    scratch_planar_batches: Vec<DrawBatch>,
    scratch_pl_candidates: Vec<(f32, PointLightGpu)>,
    scratch_particles: Vec<ParticleInstance>,
    scratch_hud: Vec<HudVert>,
}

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
        let device_limits = device.limits();
        let profile = build_profile(adapter_info, &device_limits, quality_level(quality));
        let csm_near_res = profile.csm_near_res;
        let csm_far_res = profile.csm_far_res;
        let env_cube_size = profile.env_cube_size;
        let env_mip_count = profile.env_mip_count();
        let env_max_mip = env_mip_count.saturating_sub(1);
        // Half-bandwidth HDR (UE5 PF_FloatR11G11B10): 33 MB vs 66 MB at native 4K!
        let hdr_format = if device.features().contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            FALLBACK_HDR_FORMAT
        };

        let main_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("esr_pbr_csm_inst_shader"),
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

        let (shadow_tex_0, shadow_view_0) = create_shadow_tex(device, "esr_csm_0", csm_near_res);
        let (shadow_tex_1, shadow_view_1) = create_shadow_tex(device, "esr_csm_1", csm_far_res);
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
        let env_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("esr_env_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (env_cube_tex, env_cube_view) = create_env_cube_tex(device, hdr_format, env_cube_size, env_mip_count);
        let (irrad_vol_tex, irrad_vol_view) = create_irrad_vol_tex(device);
        let brdf_data = ibl::generate_brdf_lut(ibl::BRDF_LUT_SIZE);
        let (brdf_lut_tex, brdf_lut_view) = create_brdf_lut_tex(device, queue, &brdf_data);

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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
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
        let (planar_w, planar_h) = planar_size(width, height);
        let (planar_tex, planar_view, planar_mip_views) = create_planar_tex(device, "esr_planar", hdr_format, planar_w, planar_h);
        let (planar_tmp_tex, _planar_tmp_view, planar_tmp_mip_views) = create_planar_tex(device, "esr_planar_tmp", hdr_format, planar_w, planar_h);
        let (planar_depth_tex, planar_depth_view) = create_depth_tex(device, planar_w, planar_h);
        let global_bg = make_global_bg(device, &global_bgl, &global_buf, &shadow_view_0, &shadow_view_1, &shadow_sampler, &env_cube_view, &brdf_lut_view, &env_sampler, &irrad_vol_view, &planar_view);

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_shadow_layout"),
            bind_group_layouts: &[&shadow_global_bgl],
            push_constant_ranges: &[],
        });
        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_mat_bgl"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let mat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("esr_mat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 1,
            ..Default::default()
        });
        let (default_white_tex, default_white_view, _) = upload_mipmapped_texture(
            device, queue, "esr_def_white", &RawTextureData::solid(255, 255, 255, 255, true, false), 1,
        );
        let (default_normal_tex, default_normal_view, _) = upload_mipmapped_texture(
            device, queue, "esr_def_normal", &RawTextureData::solid(128, 128, 255, 255, false, true), 1,
        );
        let (default_black_tex, default_black_view, _) = upload_mipmapped_texture(
            device, queue, "esr_def_black", &RawTextureData::solid(0, 0, 0, 255, true, false), 1,
        );
        let default_mat_bg = make_mat_bg(
            device,
            &mat_bgl,
            &default_white_view,
            &default_white_view,
            &default_normal_view,
            &default_black_view,
            &mat_sampler,
        );
        let max_gltf_tex_dim = recommended_max_tex_dim(adapter_info.device_type);

        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_main_layout"),
            bind_group_layouts: &[&global_bgl, &mat_bgl],
            push_constant_ranges: &[],
        });
        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_post_layout"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });

        let ao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("esr_ao_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ao.wgsl").into()),
        });
        let ao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_ao_bgl"),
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
                        sample_type: wgpu::TextureSampleType::Depth,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let ao_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_ao_layout"),
            bind_group_layouts: &[&ao_bgl],
            push_constant_ranges: &[],
        });
        let ao_pipeline = make_post_pipeline(device, &ao_layout, &ao_shader, "fs_ao_raw", wgpu::TextureFormat::Rgba8Unorm);
        let ao_blur_pipeline = make_post_pipeline(device, &ao_layout, &ao_shader, "fs_ao_blur_h", wgpu::TextureFormat::Rgba8Unorm);
        let ao_blur_v_pipeline = make_post_pipeline(device, &ao_layout, &ao_shader, "fs_ao_blur_v", wgpu::TextureFormat::Rgba8Unorm);
        let vol_raw_pipeline = make_post_pipeline(device, &ao_layout, &ao_shader, "fs_vol_raw", wgpu::TextureFormat::Rg16Float);
        let vol_blur_h_pipeline = make_post_pipeline(device, &ao_layout, &ao_shader, "fs_vol_blur_h", wgpu::TextureFormat::Rg16Float);
        let vol_blur_v_pipeline = make_post_pipeline(device, &ao_layout, &ao_shader, "fs_vol_blur_v", wgpu::TextureFormat::Rg16Float);

        // GPU SSAA Cubemap Probe Capture + GGX Prefilter Pipelines
        let probe_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("esr_probe_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("probe.wgsl").into()),
        });
        let probe_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_probe_global_bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let probe_scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_probe_scene_layout"),
            bind_group_layouts: &[&probe_global_bgl, &mat_bgl],
            push_constant_ranges: &[],
        });
        let probe_color_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_probe_color_pipeline"),
            layout: Some(&probe_scene_layout),
            vertex: wgpu::VertexState {
                module: &probe_shader,
                entry_point: Some("vs_probe"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc(), ObjectInstance::desc()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &probe_shader,
                entry_point: Some("fs_probe"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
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
        // Proper look_at_rh mirror camera (det = +1) preserves triangle winding; keep Back-face culling!
        let probe_planar_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_probe_planar_pipeline"),
            layout: Some(&probe_scene_layout),
            vertex: wgpu::VertexState {
                module: &probe_shader,
                entry_point: Some("vs_probe"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc(), ObjectInstance::desc()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &probe_shader,
                entry_point: Some("fs_probe"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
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
        let probe_sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_probe_sky_pipeline"),
            layout: Some(&probe_scene_layout),
            vertex: wgpu::VertexState {
                module: &probe_shader,
                entry_point: Some("vs_probe_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &probe_shader,
                entry_point: Some("fs_probe_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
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
        let probe_ds_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_probe_ds_bgl"),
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
        let probe_ds_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_probe_ds_layout"),
            bind_group_layouts: &[&probe_ds_bgl],
            push_constant_ranges: &[],
        });
        let probe_ds_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_probe_ds_pipeline"),
            layout: Some(&probe_ds_layout),
            vertex: wgpu::VertexState {
                module: &probe_shader,
                entry_point: Some("vs_quad"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &probe_shader,
                entry_point: Some("fs_downsample"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let probe_box_ds_pipeline = make_probe_quad_pipeline(device, &probe_ds_layout, &probe_shader, "fs_box_ds", hdr_format);
        let planar_blur_h_pipeline = make_probe_quad_pipeline(device, &probe_ds_layout, &probe_shader, "fs_planar_blur_h", hdr_format);
        let planar_blur_v_pipeline = make_probe_quad_pipeline(device, &probe_ds_layout, &probe_shader, "fs_planar_blur_v", hdr_format);
        let probe_pf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_probe_pf_bgl"),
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
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let probe_pf_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_probe_pf_layout"),
            bind_group_layouts: &[&probe_pf_bgl],
            push_constant_ranges: &[],
        });
        let probe_pf_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_probe_pf_pipeline"),
            layout: Some(&probe_pf_layout),
            vertex: wgpu::VertexState {
                module: &probe_shader,
                entry_point: Some("vs_quad"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &probe_shader,
                entry_point: Some("fs_prefilter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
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

        let shadow_pipeline_0 = make_shadow_pipeline(device, &shadow_layout, &main_shader, "vs_shadow_0");
        let shadow_pipeline_1 = make_shadow_pipeline(device, &shadow_layout, &main_shader, "vs_shadow_1");

        // Early-Z Depth Pre-Pass: eliminates 100% of occluded PBR fragment shading at native 4K!
        let depth_prepass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_depth_prepass_pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &main_shader,
                entry_point: Some("vs_depth_prepass"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc(), ObjectInstance::shadow_desc()],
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
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let main_pipeline = create_main_pipeline(device, &main_layout, hdr_format, profile.shadow_filter_mode);

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_sky_pipeline"),
            layout: Some(&main_layout),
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
                    format: hdr_format,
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
            layout: Some(&main_layout),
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
                    format: hdr_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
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

        let bright_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_bright", hdr_format);
        let blur_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_blur", hdr_format);
        let composite_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_composite", color_format);
        let composite_aa_pipeline = make_post_pipeline(device, &post_layout, &post_shader, "fs_composite_aa", color_format);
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
                        wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x2 },
                        wgpu::VertexAttribute { offset: 8, shader_location: 1, format: wgpu::VertexFormat::Float32x2 },
                        wgpu::VertexAttribute { offset: 16, shader_location: 2, format: wgpu::VertexFormat::Float32x4 },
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
        let (hdr_tex, hdr_view) = create_hdr_tex(device, "esr_hdr", hdr_format, width, height);
        let (bw, bh) = profile.bloom_size(width, height);
        let (aw, ah) = profile.ao_size(width, height);
        let (vw, vh) = profile.vol_size(width, height);
        let (bloom_a_tex, bloom_a_view) = create_hdr_tex(device, "esr_bloom_a", hdr_format, bw, bh);
        let (bloom_b_tex, bloom_b_view) = create_hdr_tex(device, "esr_bloom_b", hdr_format, bw, bh);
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

        let (ao_a_tex, ao_a_view) = create_ao_tex(device, "esr_ao_a", aw, ah);
        let (ao_b_tex, ao_b_view) = create_ao_tex(device, "esr_ao_b", aw, ah);
        let (_ao_white_tex, ao_white_view) = create_ao_white_tex(device, queue);
        let ao_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_ao_buf"),
            size: std::mem::size_of::<AoUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (vol_a_tex, vol_a_view) = create_vol_tex(device, "esr_vol_a", vw, vh);
        let (vol_b_tex, vol_b_view) = create_vol_tex(device, "esr_vol_b", vw, vh);
        let (vol_zero_tex, vol_zero_view) = create_vol_zero_tex(device, queue);
        let ao_bg = make_ao_bg(device, &ao_bgl, &ao_buf, &depth_view, &ao_white_view, &linear_sampler, &shadow_view_0, &shadow_sampler, &vol_zero_view);
        let ao_blur_bg = make_ao_bg(device, &ao_bgl, &ao_buf, &depth_view, &ao_a_view, &linear_sampler, &shadow_view_0, &shadow_sampler, &vol_zero_view);
        let ao_blur_v_bg = make_ao_bg(device, &ao_bgl, &ao_buf, &depth_view, &ao_b_view, &linear_sampler, &shadow_view_0, &shadow_sampler, &vol_a_view);
        let vol_blur_h_bg = make_ao_bg(device, &ao_bgl, &ao_buf, &depth_view, &ao_white_view, &linear_sampler, &shadow_view_0, &shadow_sampler, &vol_a_view);
        let vol_blur_v_bg = make_ao_bg(device, &ao_bgl, &ao_buf, &depth_view, &ao_white_view, &linear_sampler, &shadow_view_0, &shadow_sampler, &vol_b_view);
        let planar_blur_h_bgs = make_planar_blur_bgs(device, &probe_ds_bgl, &planar_mip_views, &linear_sampler);
        let planar_blur_v_bgs = make_planar_blur_v_bgs(device, &probe_ds_bgl, &planar_tmp_mip_views, &linear_sampler);
        let planar_global_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_planar_global_u"),
            size: std::mem::size_of::<GlobalUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let planar_global_bg = make_probe_global_bg(device, &probe_global_bgl, &planar_global_buf, &shadow_view_0, &shadow_sampler, &irrad_vol_view, &env_sampler);

        let post_bright_bg = make_post_bg(device, &post_bgl, &post_bright_buf, &hdr_view, &bloom_b_view, &linear_sampler, &ao_white_view);
        let post_blur_h_bg = make_post_bg(device, &post_bgl, &post_blur_h_buf, &bloom_a_view, &hdr_view, &linear_sampler, &ao_white_view);
        let post_blur_v_bg = make_post_bg(device, &post_bgl, &post_blur_v_buf, &bloom_b_view, &hdr_view, &linear_sampler, &ao_white_view);
        let post_comp_bg = make_post_bg(device, &post_bgl, &post_comp_buf, &hdr_view, &bloom_a_view, &linear_sampler, &ao_a_view);
        let post_fxaa_bg = make_post_bg(device, &post_bgl, &post_comp_buf, &aa_view, &bloom_a_view, &linear_sampler, &ao_white_view);

        let instance_cap = INITIAL_INSTANCE_CAP;
        let instance_buf = create_instance_buf(device, instance_cap);

        let quad = [
            ParticleCorner { corner: [-1.0, -1.0] },
            ParticleCorner { corner: [1.0, -1.0] },
            ParticleCorner { corner: [1.0, 1.0] },
            ParticleCorner { corner: [-1.0, -1.0] },
            ParticleCorner { corner: [1.0, 1.0] },
            ParticleCorner { corner: [-1.0, 1.0] },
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

        let mesh_budget = recommended_mesh_budget(adapter_info.device_type);

        Self {
            adapter_name: adapter_info.name.clone(),
            backend_name: format!("{:?}", adapter_info.backend),
            adapter_info: adapter_info.clone(),
            device_limits,
            profile,
            quality,
            width,
            height,
            render_scale: 1.0,
            lod_enabled: true,
            internal_w: width,
            internal_h: height,
            color_format,
            hdr_format,
            frame_index: 0,
            global_buf,
            global_bgl,
            shadow_global_bg,
            global_bg,
            mat_bgl,
            mat_sampler,
            default_mat_bg,
            _default_white_tex: default_white_tex,
            default_white_view,
            _default_normal_tex: default_normal_tex,
            default_normal_view,
            _default_black_tex: default_black_tex,
            default_black_view,
            max_gltf_tex_dim,
            shadow_tex_0,
            shadow_view_0,
            shadow_tex_1,
            shadow_view_1,
            shadow_sampler,
            env_cube_tex,
            env_cube_view,
            irrad_vol_tex,
            irrad_vol_view,
            _brdf_lut_tex: brdf_lut_tex,
            brdf_lut_view,
            env_sampler,
            env_probe_hash: 0,
            env_probe_valid: false,
            env_probe_gpu_dirty: true,
            env_probe_last_frame: 0,
            env_box_min: [0.0; 4],
            env_box_max: [0.0; 4],
            env_probe_pos: [0.0; 4],
            irrad_min: [0.0; 4],
            irrad_max: [0.0; 4],
            env_sh: [[0.0; 4]; 9],
            csm_near_res,
            csm_far_res,
            env_cube_size,
            env_max_mip,
            last_near_focus: Vec3::ZERO,
            last_near_light_dir: Vec3::ZERO,
            last_near_vp: Mat4::IDENTITY,
            last_near_valid: false,
            last_near_hash: 0,
            last_far_focus: Vec3::ZERO,
            last_light_dir: Vec3::ZERO,
            last_far_vp: Mat4::IDENTITY,
            last_far_valid: false,
            last_room_locked: false,
            far_shadow_age: 0,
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
            ao_a_tex,
            ao_a_view,
            ao_b_tex,
            ao_b_view,
            _ao_white_tex,
            ao_white_view,
            ao_bgl,
            ao_buf,
            ao_bg,
            ao_blur_bg,
            ao_blur_v_bg,
            vol_a_tex,
            vol_a_view,
            vol_b_tex,
            vol_b_view,
            _vol_zero_tex: vol_zero_tex,
            vol_zero_view,
            vol_blur_h_bg,
            vol_blur_v_bg,
            probe_global_bgl,
            probe_ds_bgl,
            probe_pf_bgl,
            probe_color_pipeline,
            probe_planar_pipeline,
            probe_sky_pipeline,
            probe_ds_pipeline,
            probe_box_ds_pipeline,
            probe_pf_pipeline,
            planar_blur_h_pipeline,
            planar_blur_v_pipeline,
            planar_tex,
            planar_view,
            planar_mip_views,
            planar_tmp_tex,
            planar_tmp_mip_views,
            planar_depth_tex,
            planar_depth_view,
            planar_blur_h_bgs,
            planar_blur_v_bgs,
            planar_global_buf,
            planar_global_bg,
            shadow_pipeline_0,
            shadow_pipeline_1,
            depth_prepass_pipeline,
            main_layout,
            main_pipeline,
            sky_pipeline,
            particle_pipeline,
            ao_pipeline,
            ao_blur_pipeline,
            ao_blur_v_pipeline,
            vol_raw_pipeline,
            vol_blur_h_pipeline,
            vol_blur_v_pipeline,
            bright_pipeline,
            blur_pipeline,
            composite_pipeline,
            composite_aa_pipeline,
            tonemap_luma_pipeline,
            fxaa_pipeline,
            hud_pipeline,
            box_mesh: GpuMesh::upload(device, &build_unit_box()),
            sphere_lod0: GpuMesh::upload(device, &build_unit_sphere(28, 44)),
            sphere_lod1: GpuMesh::upload(device, &build_unit_sphere(14, 22)),
            sphere_lod2: GpuMesh::upload(device, &build_unit_sphere(8, 12)),
            cylinder_lod0: GpuMesh::upload(device, &build_unit_cylinder(44)),
            cylinder_lod1: GpuMesh::upload(device, &build_unit_cylinder(20)),
            cylinder_lod2: GpuMesh::upload(device, &build_unit_cylinder(10)),
            plane_mesh: GpuMesh::upload(device, &build_unit_plane()),
            mesh_cache: LruByteCache::new(mesh_budget),
            instance_buf,
            instance_cap,
            low_usage_frames: 0,
            particle_quad_vb,
            particle_inst_buf,
            particle_cap,
            _hud_atlas_tex: hud_atlas_tex,
            hud_bg,
            hud_vb,
            hud_cap,
            scratch_gltf_paths: Vec::new(),
            scratch_gltf_ids: HashMap::new(),
            scratch_main: Vec::with_capacity(128),
            scratch_c0: Vec::with_capacity(128),
            scratch_c1: Vec::with_capacity(128),
            scratch_upload: Vec::with_capacity(384),
            scratch_main_batches: Vec::with_capacity(16),
            scratch_c0_batches: Vec::with_capacity(16),
            scratch_c1_batches: Vec::with_capacity(16),
            scratch_planar: Vec::with_capacity(128),
            scratch_planar_batches: Vec::with_capacity(16),
            scratch_pl_candidates: Vec::with_capacity(32),
            scratch_particles: Vec::with_capacity(256),
            scratch_hud: Vec::with_capacity(256),
        }
    }

    fn recreate_internal_targets(&mut self, device: &wgpu::Device) {
        let rw = ((self.width as f32) * self.render_scale).round().max(1.0) as u32;
        let rh = ((self.height as f32) * self.render_scale).round().max(1.0) as u32;
        self.internal_w = rw;
        self.internal_h = rh;
        let (dt, dv) = create_depth_tex(device, rw, rh);
        self.depth_tex = dt;
        self.depth_view = dv;
        let (ht, hv) = create_hdr_tex(device, "esr_hdr", self.hdr_format, rw, rh);
        self.hdr_tex = ht;
        self.hdr_view = hv;
        let (bw, bh) = self.profile.bloom_size(rw, rh);
        let (aw, ah) = self.profile.ao_size(rw, rh);
        let (vw, vh) = self.profile.vol_size(rw, rh);
        let (at, av) = create_hdr_tex(device, "esr_bloom_a", self.hdr_format, bw, bh);
        self.bloom_a_tex = at;
        self.bloom_a_view = av;
        let (bt, bv) = create_hdr_tex(device, "esr_bloom_b", self.hdr_format, bw, bh);
        self.bloom_b_tex = bt;
        self.bloom_b_view = bv;
        let (atx, avx) = create_aa_tex(device, rw, rh);
        self.aa_tex = atx;
        self.aa_view = avx;

        let (aa0t, aa0v) = create_ao_tex(device, "esr_ao_a", aw, ah);
        self.ao_a_tex = aa0t;
        self.ao_a_view = aa0v;
        let (ab0t, ab0v) = create_ao_tex(device, "esr_ao_b", aw, ah);
        self.ao_b_tex = ab0t;
        self.ao_b_view = ab0v;
        let (va_t, va_v) = create_vol_tex(device, "esr_vol_a", vw, vh);
        self.vol_a_tex = va_t;
        self.vol_a_view = va_v;
        let (vb_t, vb_v) = create_vol_tex(device, "esr_vol_b", vw, vh);
        self.vol_b_tex = vb_t;
        self.vol_b_view = vb_v;
        self.ao_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_white_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_zero_view);
        self.ao_blur_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_a_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_zero_view);
        self.ao_blur_v_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_b_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_a_view);
        self.vol_blur_h_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_white_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_a_view);
        self.vol_blur_v_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_white_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_b_view);

        let (pw, ph) = planar_size(rw, rh);
        let (pt, pv, pmv) = create_planar_tex(device, "esr_planar", self.hdr_format, pw, ph);
        let (ptt, _ptv, ptmv) = create_planar_tex(device, "esr_planar_tmp", self.hdr_format, pw, ph);
        let (pdt, pdv) = create_depth_tex(device, pw, ph);
        self.planar_tex = pt;
        self.planar_view = pv;
        self.planar_mip_views = pmv;
        self.planar_tmp_tex = ptt;
        self.planar_tmp_mip_views = ptmv;
        self.planar_depth_tex = pdt;
        self.planar_depth_view = pdv;
        self.planar_blur_h_bgs = make_planar_blur_bgs(device, &self.probe_ds_bgl, &self.planar_mip_views, &self.linear_sampler);
        self.planar_blur_v_bgs = make_planar_blur_v_bgs(device, &self.probe_ds_bgl, &self.planar_tmp_mip_views, &self.linear_sampler);
        self.global_bg = make_global_bg(device, &self.global_bgl, &self.global_buf, &self.shadow_view_0, &self.shadow_view_1, &self.shadow_sampler, &self.env_cube_view, &self.brdf_lut_view, &self.env_sampler, &self.irrad_vol_view, &self.planar_view);

        self.post_bright_bg = make_post_bg(device, &self.post_bgl, &self.post_bright_buf, &self.hdr_view, &self.bloom_b_view, &self.linear_sampler, &self.ao_white_view);
        self.post_blur_h_bg = make_post_bg(device, &self.post_bgl, &self.post_blur_h_buf, &self.bloom_a_view, &self.hdr_view, &self.linear_sampler, &self.ao_white_view);
        self.post_blur_v_bg = make_post_bg(device, &self.post_bgl, &self.post_blur_v_buf, &self.bloom_b_view, &self.hdr_view, &self.linear_sampler, &self.ao_white_view);
        self.post_comp_bg = make_post_bg(device, &self.post_bgl, &self.post_comp_buf, &self.hdr_view, &self.bloom_a_view, &self.linear_sampler, &self.ao_a_view);
        self.post_fxaa_bg = make_post_bg(device, &self.post_bgl, &self.post_comp_buf, &self.aa_view, &self.bloom_a_view, &self.linear_sampler, &self.ao_white_view);
    }

    pub fn set_render_scale(&mut self, device: &wgpu::Device, scale: f32) {
        let clamped = scale.clamp(0.5, 1.0);
        if (clamped - self.render_scale).abs() > 0.005 {
            self.render_scale = clamped;
            self.recreate_internal_targets(device);
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.width = width;
        self.height = height;
        self.recreate_internal_targets(device);
    }

    pub fn set_quality(&mut self, device: &wgpu::Device, quality: QualityPreset) {
        let old_ao = self.profile.ao_size(self.internal_w, self.internal_h);
        let old_bloom = self.profile.bloom_size(self.internal_w, self.internal_h);
        let old_filter = self.profile.shadow_filter_mode;
        self.quality = quality;
        let new_profile = build_profile(&self.adapter_info, &self.device_limits, quality_level(quality));
        let shadow_changed = new_profile.csm_near_res != self.csm_near_res || new_profile.csm_far_res != self.csm_far_res;
        let env_changed = new_profile.env_cube_size != self.env_cube_size;
        self.profile = new_profile;
        self.csm_near_res = new_profile.csm_near_res;
        self.csm_far_res = new_profile.csm_far_res;
        self.env_cube_size = new_profile.env_cube_size;
        self.env_max_mip = new_profile.env_mip_count().saturating_sub(1);
        if new_profile.shadow_filter_mode != old_filter {
            self.main_pipeline = create_main_pipeline(device, &self.main_layout, self.hdr_format, new_profile.shadow_filter_mode);
        }
        if shadow_changed {
            let (t0, v0) = create_shadow_tex(device, "esr_csm_0", self.csm_near_res);
            let (t1, v1) = create_shadow_tex(device, "esr_csm_1", self.csm_far_res);
            self.shadow_tex_0 = t0;
            self.shadow_view_0 = v0;
            self.shadow_tex_1 = t1;
            self.shadow_view_1 = v1;
            self.last_near_valid = false;
            self.last_far_valid = false;
        }
        if env_changed {
            let (et, ev) = create_env_cube_tex(device, self.hdr_format, self.env_cube_size, new_profile.env_mip_count());
            self.env_cube_tex = et;
            self.env_cube_view = ev;
            self.env_probe_valid = false;
            self.env_probe_gpu_dirty = true;
        }
        if shadow_changed || env_changed {
            self.global_bg = make_global_bg(device, &self.global_bgl, &self.global_buf, &self.shadow_view_0, &self.shadow_view_1, &self.shadow_sampler, &self.env_cube_view, &self.brdf_lut_view, &self.env_sampler, &self.irrad_vol_view, &self.planar_view);
            self.planar_global_bg = make_probe_global_bg(device, &self.probe_global_bgl, &self.planar_global_buf, &self.shadow_view_0, &self.shadow_sampler, &self.irrad_vol_view, &self.env_sampler);
            self.ao_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_white_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_zero_view);
            self.ao_blur_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_a_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_zero_view);
            self.ao_blur_v_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_b_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_a_view);
            self.vol_blur_h_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_white_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_a_view);
            self.vol_blur_v_bg = make_ao_bg(device, &self.ao_bgl, &self.ao_buf, &self.depth_view, &self.ao_white_view, &self.linear_sampler, &self.shadow_view_0, &self.shadow_sampler, &self.vol_b_view);
        }
        if self.profile.ao_size(self.internal_w, self.internal_h) != old_ao
            || self.profile.bloom_size(self.internal_w, self.internal_h) != old_bloom
        {
            self.recreate_internal_targets(device);
        }
    }

    pub fn reset_scene_caches(&mut self) {
        self.mesh_cache.clear();
        self.low_usage_frames = 0;
        self.last_near_valid = false;
        self.last_far_valid = false;
        self.far_shadow_age = 0;
        self.env_probe_valid = false;
        self.env_probe_gpu_dirty = true;
    }

    fn ensure_instance_buf(&mut self, device: &wgpu::Device, needed: usize) {
        if needed > self.instance_cap {
            let new_cap = needed.next_power_of_two().max(INITIAL_INSTANCE_CAP);
            self.instance_buf = create_instance_buf(device, new_cap);
            self.instance_cap = new_cap;
            self.low_usage_frames = 0;
        } else if self.instance_cap > INITIAL_INSTANCE_CAP && needed < self.instance_cap / 4 {
            self.low_usage_frames += 1;
            if self.low_usage_frames >= INSTANCE_SHRINK_IDLE_FRAMES {
                let new_cap = (self.instance_cap / 2).max(INITIAL_INSTANCE_CAP);
                self.instance_buf = create_instance_buf(device, new_cap);
                self.instance_cap = new_cap;
                self.low_usage_frames = 0;
            }
        } else {
            self.low_usage_frames = 0;
        }
    }

    fn intern_gltf_slot(&mut self, path: &str) -> u32 {
        if let Some(&slot) = self.scratch_gltf_ids.get(path) {
            return slot;
        }
        let slot = self.scratch_gltf_paths.len() as u32;
        self.scratch_gltf_paths.push(path.to_string());
        self.scratch_gltf_ids.insert(path.to_string(), slot);
        slot
    }

    fn ensure_gltf_loaded(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: u64) {
        let max_dim = self.max_gltf_tex_dim;
        for i in 0..self.scratch_gltf_paths.len() {
            let path = &self.scratch_gltf_paths[i];
            if self.mesh_cache.get_touch(path, frame).is_some() || self.mesh_cache.is_failed(path) {
                continue;
            }
            match load_gltf_asset(path) {
                Ok(asset) => {
                    let lod0 = GpuMesh::upload(device, &asset.lod0);
                    let lod1 = GpuMesh::upload(device, &asset.lod1);
                    let lod2 = GpuMesh::upload(device, &asset.lod2);
                    let mut total_bytes = lod0.gpu_bytes + lod1.gpu_bytes + lod2.gpu_bytes;

                    let (albedo_tex, albedo_v) = match &asset.material.albedo_tex {
                        Some(raw) => {
                            let (t, v, b) = upload_mipmapped_texture(device, queue, "esr_gltf_albedo", raw, max_dim);
                            total_bytes += b;
                            (Some(t), Some(v))
                        }
                        None => (None, None),
                    };
                    let (mr_tex, mr_v) = match &asset.material.mr_tex {
                        Some(raw) => {
                            let (t, v, b) = upload_mipmapped_texture(device, queue, "esr_gltf_mr", raw, max_dim);
                            total_bytes += b;
                            (Some(t), Some(v))
                        }
                        None => (None, None),
                    };
                    let (normal_tex, normal_v) = match &asset.material.normal_tex {
                        Some(raw) => {
                            let (t, v, b) = upload_mipmapped_texture(device, queue, "esr_gltf_normal", raw, max_dim);
                            total_bytes += b;
                            (Some(t), Some(v))
                        }
                        None => (None, None),
                    };
                    let (emissive_tex, emissive_v) = match &asset.material.emissive_tex {
                        Some(raw) => {
                            let (t, v, b) = upload_mipmapped_texture(device, queue, "esr_gltf_emissive", raw, max_dim);
                            total_bytes += b;
                            (Some(t), Some(v))
                        }
                        None => (None, None),
                    };

                    let mat_bg = make_mat_bg(
                        device,
                        &self.mat_bgl,
                        albedo_v.as_ref().unwrap_or(&self.default_white_view),
                        mr_v.as_ref().unwrap_or(&self.default_white_view),
                        normal_v.as_ref().unwrap_or(&self.default_normal_view),
                        emissive_v.as_ref().unwrap_or(&self.default_black_view),
                        &self.mat_sampler,
                    );

                    eprintln!(
                        "[speedr] Loaded glTF '{path}' (tris {} -> {} -> {}, r={:.2}, tex={}, {:.2} MB)",
                        asset.lod0.indices.len() / 3,
                        asset.lod1.indices.len() / 3,
                        asset.lod2.indices.len() / 3,
                        asset.bound_radius,
                        asset.material.has_textures,
                        total_bytes as f32 / (1024.0 * 1024.0),
                    );

                    self.mesh_cache.insert(
                        path.clone(),
                        GpuGltfAsset {
                            lod0,
                            lod1,
                            lod2,
                            bound_radius: asset.bound_radius,
                            has_textures: asset.material.has_textures,
                            base_color_factor: asset.material.base_color_factor,
                            metallic_factor: asset.material.metallic_factor,
                            roughness_factor: asset.material.roughness_factor,
                            emissive_factor: asset.material.emissive_factor,
                            _albedo_tex: albedo_tex,
                            _mr_tex: mr_tex,
                            _normal_tex: normal_tex,
                            _emissive_tex: emissive_tex,
                            mat_bg,
                            total_bytes,
                        },
                        frame,
                    );
                }
                Err(err) => {
                    eprintln!("[speedr] Skipping broken glTF asset '{path}': {err}");
                    self.mesh_cache.mark_failed(path.clone());
                }
            }
        }
    }

    fn resolve_mesh_by_id(&self, mesh_id: u32) -> Option<&GpuMesh> {
        self.resolve_mesh_and_bg(mesh_id).map(|(m, _)| m)
    }

    fn resolve_mesh_and_bg(&self, mesh_id: u32) -> Option<(&GpuMesh, &wgpu::BindGroup)> {
        match mesh_id {
            MESH_BOX => Some((&self.box_mesh, &self.default_mat_bg)),
            MESH_SPHERE_LOD0 => Some((&self.sphere_lod0, &self.default_mat_bg)),
            MESH_SPHERE_LOD1 => Some((&self.sphere_lod1, &self.default_mat_bg)),
            MESH_SPHERE_LOD2 => Some((&self.sphere_lod2, &self.default_mat_bg)),
            MESH_CYL_LOD0 => Some((&self.cylinder_lod0, &self.default_mat_bg)),
            MESH_CYL_LOD1 => Some((&self.cylinder_lod1, &self.default_mat_bg)),
            MESH_CYL_LOD2 => Some((&self.cylinder_lod2, &self.default_mat_bg)),
            MESH_PLANE => Some((&self.plane_mesh, &self.default_mat_bg)),
            id => {
                let rel = id - FIRST_GLTF_MESH_ID;
                let slot = (rel / 3) as usize;
                let lod = rel % 3;
                let path = self.scratch_gltf_paths.get(slot)?;
                let asset = self.mesh_cache.get(path)?;
                Some((asset.lod_mesh(lod), &asset.mat_bg))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_env_cube_gpu(
        &self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        base_global: &GlobalUniform,
        probe_origin: Vec3,
        probe_batches: &[DrawBatch],
        probe_inst_buf: &wgpu::Buffer,
        inst_stride: u64,
    ) {
        let size = self.env_cube_size;
        let ssaa = (size * 2).min(1024);
        let mip_count = self.env_max_mip + 1;

        let face_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("esr_probe_ssaa_color"),
            size: wgpu::Extent3d { width: ssaa, height: ssaa, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.hdr_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let face_color_view = face_color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let (_face_depth_tex, face_depth_view) = create_depth_tex(device, ssaa, ssaa);

        let ds_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("esr_probe_ds_bg"),
            layout: &self.probe_ds_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&face_color_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
            ],
        });

        let face_dirs: [(Vec3, Vec3); 6] = [
            (Vec3::X, Vec3::Y),
            (Vec3::NEG_X, Vec3::Y),
            (Vec3::Y, Vec3::NEG_Z),
            (Vec3::NEG_Y, Vec3::Z),
            (Vec3::Z, Vec3::Y),
            (Vec3::NEG_Z, Vec3::Y),
        ];
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.15, 180.0);

        let (scratch_cube_tex, scratch_cube_view) = create_env_cube_tex(device, self.hdr_format, size, mip_count);
        for (face, (dir, up)) in face_dirs.iter().enumerate() {
            let view = Mat4::look_at_rh(probe_origin, probe_origin + *dir, *up);
            let vp = proj * view;
            let mut fg = *base_global;
            fg.view_proj = vp.to_cols_array_2d();
            fg.inv_view_proj = vp.inverse().to_cols_array_2d();
            fg.camera_pos = [probe_origin.x, probe_origin.y, probe_origin.z, 1.0];

            let fbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("esr_probe_face_u"),
                contents: bytemuck::bytes_of(&fg),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let fbg = make_probe_global_bg(device, &self.probe_global_bgl, &fbuf, &self.shadow_view_0, &self.shadow_sampler, &self.irrad_vol_view, &self.env_sampler);

            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("esr_probe_capture_face"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &face_color_view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &face_depth_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.probe_color_pipeline);
                rp.set_bind_group(0, &fbg, &[]);
                rp.set_bind_group(1, &self.default_mat_bg, &[]);
                let mut bound_gltf_slot: Option<u32> = None;
                for batch in probe_batches {
                    if let Some((mesh, mat_bg)) = self.resolve_mesh_and_bg(batch.mesh_id) {
                        let want_slot = if batch.mesh_id >= FIRST_GLTF_MESH_ID {
                            Some((batch.mesh_id - FIRST_GLTF_MESH_ID) / 3)
                        } else {
                            None
                        };
                        if want_slot != bound_gltf_slot {
                            rp.set_bind_group(1, mat_bg, &[]);
                            bound_gltf_slot = want_slot;
                        }
                        let off = (batch.start as u64) * inst_stride;
                        let len = (batch.count as u64) * inst_stride;
                        rp.set_vertex_buffer(0, mesh.vb.slice(..));
                        rp.set_vertex_buffer(1, probe_inst_buf.slice(off..off + len));
                        rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..mesh.index_count, 0, 0..batch.count);
                    }
                }
                rp.set_pipeline(&self.probe_sky_pipeline);
                rp.set_bind_group(0, &fbg, &[]);
                rp.draw(0..3, 0..1);
            }

            let dst_view = self.env_cube_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("esr_env_mip0_face"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: face as u32,
                array_layer_count: Some(1),
                ..Default::default()
            });
            run_post_pass(enc, "esr_probe_ssaa_ds", &dst_view, &self.probe_ds_pipeline, &ds_bg);

            // Seed temporary scratch cubemap mip 0 with identical U-flipped face for box mip chain
            let scratch_dst0 = scratch_cube_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("esr_scratch_mip0_face"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: face as u32,
                array_layer_count: Some(1),
                ..Default::default()
            });
            run_post_pass(enc, "esr_probe_scratch_ds", &scratch_dst0, &self.probe_ds_pipeline, &ds_bg);
        }

        // Build clean box-filtered mip chain on scratch_cube (eliminates aliasing before GGX importance sampling!)
        for mip in 1..mip_count {
            for face in 0u32..6u32 {
                let src_view = scratch_cube_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("esr_scratch_src"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_mip_level: mip - 1,
                    mip_level_count: Some(1),
                    base_array_layer: face,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                let dst_view = scratch_cube_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("esr_scratch_dst"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    base_array_layer: face,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                let box_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("esr_probe_box_bg"),
                    layout: &self.probe_ds_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src_view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                    ],
                });
                run_post_pass(enc, "esr_probe_box_mip", &dst_view, &self.probe_box_ds_pipeline, &box_bg);
            }
        }

        // Colbert & Krivanek (2007) solid-angle mip-filtered GGX prefilter (zero skylight streaking!)
        let max_mip_f = self.env_max_mip.max(1) as f32;
        for mip in 1..mip_count {
            let roughness = (mip as f32 / max_mip_f).clamp(0.02, 1.0);
            let samples = if mip <= 2 { 32.0 } else if mip <= 5 { 48.0 } else { 64.0 };
            for face in 0u32..6u32 {
                let pfu = PrefilterUniform {
                    face_roughness: [face as f32, roughness, samples, size as f32],
                };
                let pf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("esr_probe_pf_u"),
                    contents: bytemuck::bytes_of(&pfu),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let pf_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("esr_probe_pf_bg"),
                    layout: &self.probe_pf_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: pf_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&scratch_cube_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
                    ],
                });
                let dst_view = self.env_cube_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("esr_env_pf_face"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    base_array_layer: face,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                run_post_pass(enc, "esr_probe_prefilter", &dst_view, &self.probe_pf_pipeline, &pf_bg);
            }
        }
    }

    pub fn render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        world: &mut EngineWorld,
    ) -> RenderStats {
        self.frame_index += 1;
        let frame = self.frame_index;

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

        // Bake scene reflection probe & room bounds BEFORE CSM so even Frame 1 locks Cascade 0 to the room!
        let probe_hash = ibl::compute_probe_hash(world);
        let probe_cooldown_ok = !self.env_probe_valid || frame.saturating_sub(self.env_probe_last_frame) >= 24;
        if probe_cooldown_ok && (!self.env_probe_valid || probe_hash != self.env_probe_hash) {
            let probe = ibl::bake_scene_gi_and_bounds(world);
            upload_irrad_vol(queue, &self.irrad_vol_tex, &probe);
            self.env_box_min = probe.box_min;
            self.env_box_max = probe.box_max;
            self.env_probe_pos = probe.probe_pos;
            self.irrad_min = probe.irrad_min;
            self.irrad_max = probe.irrad_max;
            self.env_sh = probe.sh;
            self.env_probe_hash = probe_hash;
            self.env_probe_valid = true;
            self.env_probe_gpu_dirty = true;
            self.env_probe_last_frame = frame;
        }

        let to_light = (-Vec3::from_array(world.light.direction)).normalize_or(Vec3::new(0.4, 0.85, 0.35).normalize());
        let room_bounds = if self.env_probe_pos[3] > 0.5 {
            Some((
                Vec3::new(self.env_box_min[0], self.env_box_min[1], self.env_box_min[2]),
                Vec3::new(self.env_box_max[0], self.env_box_max[1], self.env_box_max[2]),
            ))
        } else {
            None
        };
        let csm = compute_csm_matrices_smart(
            to_light,
            cam_pos,
            cam_target,
            forward,
            self.csm_near_res,
            self.csm_far_res,
            room_bounds,
        );
        let c0_res_f = self.csm_near_res as f32;
        let c1_res_f = self.csm_far_res as f32;
        let far_focus = csm.far_focus;
        let update_c1 = !self.last_far_valid
            || csm.room_locked != self.last_room_locked
            || far_focus.distance(self.last_far_focus) > 0.8
            || to_light.dot(self.last_light_dir) < 0.999
            || (!csm.room_locked && self.far_shadow_age >= 3);
        if update_c1 {
            self.last_far_focus = far_focus;
            self.last_light_dir = to_light;
            self.last_far_vp = csm.far;
            self.last_far_valid = true;
            self.last_room_locked = csm.room_locked;
            self.far_shadow_age = 0;
        } else {
            self.far_shadow_age += 1;
        }

        // Select nearest 16 active dynamic PointLights to the camera (reusing scratch buffer)
        self.scratch_pl_candidates.clear();
        {
            let mut lq = world.ecs.query::<(&Transform, &PointLight)>();
            for (tf, pl) in lq.iter(&world.ecs) {
                if pl.intensity <= 0.0 || pl.range <= 0.05 {
                    continue;
                }
                let dist_sq = tf.position.distance_squared(cam_pos);
                let importance = -(pl.intensity.max(0.0) / (dist_sq + 8.0));
                let lc = srgb3_to_linear(pl.color);
                let (spot_dir_inner, spot_params) = if let Some(raw_dir) = pl.spot_dir {
                    let d = Vec3::from_array(raw_dir).normalize_or(Vec3::NEG_Y);
                    let cos_in = pl.inner_cone_deg.unwrap_or(22.0).clamp(1.0, 88.0).to_radians().cos();
                    let cos_out = pl.outer_cone_deg.unwrap_or(36.0).clamp(2.0, 89.5).to_radians().cos().min(cos_in - 0.001);
                    let spot_gain = (2.0 / (1.0 - cos_out).max(0.02)).clamp(1.0, 12.0);
                    ([d.x, d.y, d.z, cos_in], [cos_out, spot_gain, 0.0, 0.0])
                } else {
                    ([0.0; 4], [0.0; 4])
                };
                self.scratch_pl_candidates.push((
                    importance,
                    PointLightGpu {
                        pos_range: [tf.position.x, tf.position.y, tf.position.z, pl.range.max(0.5)],
                        color_intensity: [lc[0], lc[1], lc[2], pl.intensity.max(0.0)],
                        spot_dir_inner,
                        spot_params,
                    },
                ));
            }
        }
        self.scratch_pl_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut pl_gpu = [PointLightGpu {
            pos_range: [0.0; 4],
            color_intensity: [0.0; 4],
            spot_dir_inner: [0.0; 4],
            spot_params: [0.0; 4],
        }; 16];
        let pl_count = self.scratch_pl_candidates.len().min(16);
        for (i, (_, gpu)) in self.scratch_pl_candidates.iter().take(pl_count).enumerate() {
            pl_gpu[i] = *gpu;
        }

        let lc = srgb3_to_linear(world.light.color);
        let asky = srgb3_to_linear(world.light.ambient_sky);
        let agnd = srgb3_to_linear(world.light.ambient_ground);
        let szen = srgb3_to_linear(world.environment.sky_zenith);
        let shor = srgb3_to_linear(world.environment.sky_horizon);
        let fogc = srgb3_to_linear(world.environment.fog_color);

        let mut env_box_min_u = self.env_box_min;
        env_box_min_u[3] = 1.0 / c1_res_f;
        let mut env_box_max_u = self.env_box_max;
        env_box_max_u[3] = self.profile.shadow_filter_mode as f32;
        let mut irrad_max_u = self.irrad_max;
        irrad_max_u[3] = self.env_max_mip as f32;

        let planar_active = self.env_probe_pos[3] > 0.5 && cam_pos.y > 0.05 && !matches!(self.quality, QualityPreset::Low);
        let g = GlobalUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj_0: csm.near.to_cols_array_2d(),
            light_view_proj_1: self.last_far_vp.to_cols_array_2d(),
            shadow_params: [csm.near_depth_span, csm.far_depth_span, csm.near_extent, csm.far_extent],
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, if planar_active { 2.0 } else { 1.0 }],
            camera_right: [right.x, right.y, right.z, 1.0 / (self.internal_w as f32)],
            camera_up: [up.x, up.y, up.z, 1.0 / (self.internal_h as f32)],
            light_dir: [to_light.x, to_light.y, to_light.z, if self.quality.pcf_enabled() { 1.0 } else { 0.0 }],
            light_color: [lc[0], lc[1], lc[2], world.light.intensity],
            ambient_sky: [asky[0], asky[1], asky[2], world.light.ambient_intensity],
            ambient_ground: [agnd[0], agnd[1], agnd[2], world.environment.exposure],
            sky_zenith: [szen[0], szen[1], szen[2], world.environment.fog_density],
            sky_horizon: [shor[0], shor[1], shor[2], 1.0 / c0_res_f],
            fog_color: [fogc[0], fogc[1], fogc[2], pl_count as f32],
            env_box_min: env_box_min_u,
            env_box_max: env_box_max_u,
            env_probe_pos: self.env_probe_pos,
            irrad_min: self.irrad_min,
            irrad_max: irrad_max_u,
            env_sh: self.env_sh,
            point_lights: pl_gpu,
        };
        queue.write_buffer(&self.global_buf, 0, bytemuck::bytes_of(&g));

        // Gather, frustum-cull, and classify instances into main + cascade 0 + cascade 1
        self.scratch_gltf_paths.clear();
        self.scratch_gltf_ids.clear();
        {
            let mut gq = world.ecs.query::<&MeshShape>();
            for shape in gq.iter(&world.ecs) {
                if let MeshShape::Gltf { path } = shape {
                    self.intern_gltf_slot(path);
                }
            }
        }
        self.ensure_gltf_loaded(device, queue, frame);
        self.scratch_main.clear();
        self.scratch_c0.clear();
        self.scratch_c1.clear();
        self.scratch_planar.clear();
        let mirror_cam = Vec3::new(cam_pos.x, -cam_pos.y, cam_pos.z);
        let mirror_tgt = Vec3::new(cam_target.x, -cam_target.y, cam_target.z);
        let mirror_dir = (mirror_tgt - mirror_cam).normalize_or(Vec3::NEG_Z);
        let mirror_up = if mirror_dir.y.abs() > 0.995 { Vec3::Z } else { Vec3::Y };
        let mirror_vp = proj * Mat4::look_at_rh(mirror_cam, mirror_tgt, mirror_up);
        let planar_frustum = extract_frustum_planes(mirror_vp);
        let capture_probe_now = self.env_probe_gpu_dirty;
        let mut probe_tagged: Vec<(u32, ObjectInstance)> = if capture_probe_now { Vec::with_capacity(128) } else { Vec::new() };
        let mut culled = 0usize;
        // Exact light-space orthographic frustum planes for BOTH cascades (zero visual loss!)
        let c0_frustum = extract_frustum_planes(csm.near);
        let c1_frustum = extract_frustum_planes(self.last_far_vp);
        let mut c0_hash: u64 = 0xcbf29ce484222325u64;
        let mix_f32 = |h: &mut u64, v: f32| {
            let bits = (v * 200.0).round() as i64 as u64;
            *h = (*h ^ bits).wrapping_mul(0x100000001b3u64);
        };

        {
            let mut q = world.ecs.query::<(&Transform, &MeshShape, Option<&Material>, Option<&PointLight>)>();
            for (tf, shape, mat_opt, light_opt) in q.iter(&world.ecs) {
                let s = shape_scale(shape);
                let bound_r = match shape {
                    MeshShape::Gltf { path } => self
                        .mesh_cache
                        .get(path)
                        .map(|a| a.bound_radius * tf.scale.abs().max_element())
                        .unwrap_or(25.0),
                    _ => (tf.scale * s).abs().max_element() * 1.15 + 1.0,
                };
                let mat_casts_shadow = match mat_opt {
                    Some(m) => {
                        let is_em = (light_opt.is_some() && m.emissive_strength >= 0.5) || m.emissive_strength >= 2.0;
                        m.cast_shadow.unwrap_or(!is_em)
                    }
                    None => true,
                };
                let shape_skip_shadow = match shape {
                    MeshShape::Box { size } => is_flat_floor_box(*size, tf.scale),
                    MeshShape::Plane { .. } => true,
                    _ => false,
                };
                let skip_shadow = shape_skip_shadow || !mat_casts_shadow;
                let skip_planar = shape_skip_shadow && tf.position.y <= 0.15;
                let in_camera = bound_r >= 25.0 || sphere_in_frustum(&frustum, tf.position, bound_r);
                let in_planar = planar_active && !skip_planar && (bound_r >= 25.0 || sphere_in_frustum(&planar_frustum, tf.position, bound_r));
                let in_c0 = !skip_shadow && sphere_in_frustum(&c0_frustum, tf.position, bound_r);
                let in_c1 = update_c1 && !skip_shadow && sphere_in_frustum(&c1_frustum, tf.position, bound_r);

                if !in_camera {
                    culled += 1;
                    if !in_c0 && !in_c1 && !in_planar && !capture_probe_now {
                        continue;
                    }
                }

                let cam_dist = tf.position.distance(cam_pos);
                let fov_rad = world.camera.fov_deg.to_radians();
                let lod = if self.lod_enabled { select_mesh_lod(cam_dist, bound_r, fov_rad) } else { 0 };
                let (main_mesh_id, c0_mesh_id, c1_mesh_id) = match shape {
                    MeshShape::Box { .. } => (MESH_BOX, MESH_BOX, MESH_BOX),
                    MeshShape::Sphere { .. } => {
                        let m = match lod {
                            0 => MESH_SPHERE_LOD0,
                            1 => MESH_SPHERE_LOD1,
                            _ => MESH_SPHERE_LOD2,
                        };
                        if self.lod_enabled { (m, MESH_SPHERE_LOD1, MESH_SPHERE_LOD2) } else { (MESH_SPHERE_LOD0, MESH_SPHERE_LOD0, MESH_SPHERE_LOD0) }
                    }
                    MeshShape::Cylinder { .. } => {
                        let m = match lod {
                            0 => MESH_CYL_LOD0,
                            1 => MESH_CYL_LOD1,
                            _ => MESH_CYL_LOD2,
                        };
                        if self.lod_enabled { (m, MESH_CYL_LOD1, MESH_CYL_LOD2) } else { (MESH_CYL_LOD0, MESH_CYL_LOD0, MESH_CYL_LOD0) }
                    }
                    MeshShape::Plane { .. } => (MESH_PLANE, MESH_PLANE, MESH_PLANE),
                    MeshShape::Gltf { path } => {
                        let slot = self.intern_gltf_slot(path);
                        let base = FIRST_GLTF_MESH_ID + slot * 3;
                        if self.lod_enabled { (base + lod as u32, base + 1, base + 2) } else { (base, base, base) }
                    }
                };

                let model = tf.matrix() * Mat4::from_scale(s);
                let normal_mat = fast_normal_matrix(tf, s);
                let default_mat = Material::default();
                let mat = mat_opt.unwrap_or(&default_mat);
                let bc = srgb3_to_linear(mat.color);
                let em = srgb3_to_linear(mat.emissive);
                let cc = srgb3_to_linear(mat.checker_color);
                let gltf_tex_mat = if let MeshShape::Gltf { path } = shape {
                    self.mesh_cache.get(path).filter(|a| a.has_textures).map(|a| {
                        (a.base_color_factor, a.metallic_factor, a.roughness_factor, a.emissive_factor)
                    })
                } else {
                    None
                };
                let inst = if let Some((bf, mf, rf, ef)) = gltf_tex_mat {
                    ObjectInstance {
                        model: model.to_cols_array_2d(),
                        normal_c0: normal_mat.x_axis.to_array(),
                        normal_c1: normal_mat.y_axis.to_array(),
                        normal_c2: normal_mat.z_axis.to_array(),
                        base_color: [bf[0], bf[1], bf[2], mf],
                        emissive: [ef[0], ef[1], ef[2], rf],
                        checker: [0.0, 0.0, 0.0, -1.0],
                    }
                } else {
                    ObjectInstance {
                        model: model.to_cols_array_2d(),
                        normal_c0: normal_mat.x_axis.to_array(),
                        normal_c1: normal_mat.y_axis.to_array(),
                        normal_c2: normal_mat.z_axis.to_array(),
                        base_color: [bc[0], bc[1], bc[2], mat.metallic],
                        emissive: [em[0] * mat.emissive_strength, em[1] * mat.emissive_strength, em[2] * mat.emissive_strength, mat.roughness],
                        checker: [cc[0], cc[1], cc[2], if mat.checker { mat.checker_scale } else { 0.0 }],
                    }
                };

                if capture_probe_now {
                    probe_tagged.push((main_mesh_id, inst));
                }
                if in_planar {
                    self.scratch_planar.push((main_mesh_id, inst));
                }
                if in_camera {
                    self.scratch_main.push((main_mesh_id, inst));
                }
                if in_c0 {
                    mix_f32(&mut c0_hash, tf.position.x);
                    mix_f32(&mut c0_hash, tf.position.y);
                    mix_f32(&mut c0_hash, tf.position.z);
                    mix_f32(&mut c0_hash, tf.rotation.x);
                    mix_f32(&mut c0_hash, tf.rotation.y);
                    mix_f32(&mut c0_hash, tf.rotation.z);
                    mix_f32(&mut c0_hash, tf.scale.x);
                    mix_f32(&mut c0_hash, tf.scale.y);
                    mix_f32(&mut c0_hash, tf.scale.z);
                    c0_hash = (c0_hash ^ (c0_mesh_id as u64)).wrapping_mul(0x100000001b3u64);
                    self.scratch_c0.push((c0_mesh_id, inst));
                }
                if in_c1 {
                    self.scratch_c1.push((c1_mesh_id, inst));
                }
            }
        }


        // Pack all 3 passes into ONE contiguous GPU instance buffer write (O(unique meshes) draws!)
        self.scratch_upload.clear();
        pack_instanced_batches(&mut self.scratch_main, &mut self.scratch_upload, &mut self.scratch_main_batches);
        pack_instanced_batches(&mut self.scratch_c0, &mut self.scratch_upload, &mut self.scratch_c0_batches);
        pack_instanced_batches(&mut self.scratch_c1, &mut self.scratch_upload, &mut self.scratch_c1_batches);
        pack_instanced_batches(&mut self.scratch_planar, &mut self.scratch_upload, &mut self.scratch_planar_batches);

        let total_instances = self.scratch_upload.len();
        self.ensure_instance_buf(device, total_instances);
        if total_instances > 0 {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&self.scratch_upload));
        }

        // Upload active particle instances (reusing scratch buffer)
        let particle_count = world.particles.particles.len().min(self.particle_cap);
        self.scratch_particles.clear();
        if particle_count > 0 {
            for p in world.particles.particles.iter().take(particle_count) {
                let c = srgb3_to_linear([p.color[0], p.color[1], p.color[2]]);
                self.scratch_particles.push(ParticleInstance {
                    pos_size: [p.position[0], p.position[1], p.position[2], p.size],
                    color: [c[0], c[1], c[2], p.color[3]],
                });
            }
            queue.write_buffer(&self.particle_inst_buf, 0, bytemuck::cast_slice(&self.scratch_particles));
        }

        let inst_stride = std::mem::size_of::<ObjectInstance>() as u64;
        let mut draw_calls = 0usize;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("esr_frame_enc") });

        // 1. 2-Cascade CSM Shadows: room-locked static Cascade 0 caching + temporal Cascade 1 skipping!
        let near_focus = csm.near_focus;
        let update_c0 = !self.last_near_valid
            || capture_probe_now
            || near_focus.distance(self.last_near_focus) > 0.35
            || to_light.dot(self.last_near_light_dir) < 0.9999
            || c0_hash != self.last_near_hash
            || !(csm.near - self.last_near_vp).abs_diff_eq(Mat4::ZERO, 1e-4);
        if update_c0 {
            self.last_near_focus = near_focus;
            self.last_near_light_dir = to_light;
            self.last_near_vp = csm.near;
            self.last_near_hash = c0_hash;
            self.last_near_valid = true;
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("esr_csm_shadow_0"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view_0,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_bind_group(0, &self.shadow_global_bg, &[]);
            rp.set_pipeline(&self.shadow_pipeline_0);
            for batch in &self.scratch_c0_batches {
                if let Some(mesh) = self.resolve_mesh_by_id(batch.mesh_id) {
                    let off = (batch.start as u64) * inst_stride;
                    let len = (batch.count as u64) * inst_stride;
                    rp.set_vertex_buffer(0, mesh.vb.slice(..));
                    rp.set_vertex_buffer(1, self.instance_buf.slice(off..off + len));
                    rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..mesh.index_count, 0, 0..batch.count);
                    draw_calls += 1;
                }
            }
        }
        if update_c1 {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("esr_csm_shadow_1"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view_1,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_bind_group(0, &self.shadow_global_bg, &[]);
            rp.set_pipeline(&self.shadow_pipeline_1);
            for batch in &self.scratch_c1_batches {
                if let Some(mesh) = self.resolve_mesh_by_id(batch.mesh_id) {
                    let off = (batch.start as u64) * inst_stride;
                    let len = (batch.count as u64) * inst_stride;
                    rp.set_vertex_buffer(0, mesh.vb.slice(..));
                    rp.set_vertex_buffer(1, self.instance_buf.slice(off..off + len));
                    rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..mesh.index_count, 0, 0..batch.count);
                    draw_calls += 1;
                }
            }
        }

        if capture_probe_now {
            let mut probe_upload = Vec::with_capacity(probe_tagged.len());
            let mut probe_batches = Vec::with_capacity(16);
            pack_instanced_batches(&mut probe_tagged, &mut probe_upload, &mut probe_batches);
            let probe_inst_buf = if !probe_upload.is_empty() {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("esr_probe_inst"),
                    contents: bytemuck::cast_slice(&probe_upload),
                    usage: wgpu::BufferUsages::VERTEX,
                })
            } else {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("esr_probe_inst_empty"),
                    size: inst_stride,
                    usage: wgpu::BufferUsages::VERTEX,
                    mapped_at_creation: false,
                })
            };
            let probe_origin = if self.env_probe_pos[3] > 0.5 {
                Vec3::new(self.env_probe_pos[0], self.env_probe_pos[1], self.env_probe_pos[2])
            } else {
                Vec3::new(cam_pos.x, cam_pos.y.max(1.2), cam_pos.z)
            };
            self.capture_env_cube_gpu(device, &mut enc, &g, probe_origin, &probe_batches, &probe_inst_buf, inst_stride);
            self.env_probe_gpu_dirty = false;
        }

        // 1.2 Half-Res Planar Floor Reflection + 3-mip Gaussian Roughness Chain (crisp, zero-streak tile reflections!)
        if planar_active && !self.scratch_planar_batches.is_empty() {
            let mut pg = g;
            pg.view_proj = mirror_vp.to_cols_array_2d();
            pg.inv_view_proj = mirror_vp.inverse().to_cols_array_2d();
            pg.camera_pos = [mirror_cam.x, mirror_cam.y, mirror_cam.z, -1.0];
            queue.write_buffer(&self.planar_global_buf, 0, bytemuck::bytes_of(&pg));
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("esr_planar_reflect"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.planar_mip_views[0],
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.planar_depth_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.probe_planar_pipeline);
                rp.set_bind_group(0, &self.planar_global_bg, &[]);
                rp.set_bind_group(1, &self.default_mat_bg, &[]);
                let mut bound_gltf_slot: Option<u32> = None;
                for batch in &self.scratch_planar_batches {
                    if let Some((mesh, mat_bg)) = self.resolve_mesh_and_bg(batch.mesh_id) {
                        let want_slot = if batch.mesh_id >= FIRST_GLTF_MESH_ID {
                            Some((batch.mesh_id - FIRST_GLTF_MESH_ID) / 3)
                        } else {
                            None
                        };
                        if want_slot != bound_gltf_slot {
                            rp.set_bind_group(1, mat_bg, &[]);
                            bound_gltf_slot = want_slot;
                        }
                        let off = (batch.start as u64) * inst_stride;
                        let len = (batch.count as u64) * inst_stride;
                        rp.set_vertex_buffer(0, mesh.vb.slice(..));
                        rp.set_vertex_buffer(1, self.instance_buf.slice(off..off + len));
                        rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                        rp.draw_indexed(0..mesh.index_count, 0, 0..batch.count);
                    }
                }
                rp.set_pipeline(&self.probe_sky_pipeline);
                rp.set_bind_group(0, &self.planar_global_bg, &[]);
                rp.draw(0..3, 0..1);
            }
            for k in 0..3 {
                run_post_pass(&mut enc, "esr_planar_blur_h", &self.planar_tmp_mip_views[k + 1], &self.planar_blur_h_pipeline, &self.planar_blur_h_bgs[k]);
                run_post_pass(&mut enc, "esr_planar_blur_v", &self.planar_mip_views[k + 1], &self.planar_blur_v_pipeline, &self.planar_blur_v_bgs[k]);
            }
            draw_calls += 7;
        }

        // 1.5 Early-Z Depth Pre-Pass: zeroes occluded PBR fragment shading across native 4K!
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("esr_depth_prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_bind_group(0, &self.shadow_global_bg, &[]);
            rp.set_pipeline(&self.depth_prepass_pipeline);
            for batch in &self.scratch_main_batches {
                if let Some(mesh) = self.resolve_mesh_by_id(batch.mesh_id) {
                    let off = (batch.start as u64) * inst_stride;
                    let len = (batch.count as u64) * inst_stride;
                    rp.set_vertex_buffer(0, mesh.vb.slice(..));
                    rp.set_vertex_buffer(1, self.instance_buf.slice(off..off + len));
                    rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..mesh.index_count, 0, 0..batch.count);
                }
            }
        }

        // 2. Main Instanced HDR PBR Pass (Zero Overdraw via Early-Z!) + Sky Dome + Additive Particles
        let mut triangles = 0u64;
        let mut drawn_instances = 0usize;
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
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.main_pipeline);
            rp.set_bind_group(0, &self.global_bg, &[]);
            rp.set_bind_group(1, &self.default_mat_bg, &[]);
            let mut bound_gltf_slot: Option<u32> = None;
            for batch in &self.scratch_main_batches {
                if let Some((mesh, mat_bg)) = self.resolve_mesh_and_bg(batch.mesh_id) {
                    let want_slot = if batch.mesh_id >= FIRST_GLTF_MESH_ID {
                        Some((batch.mesh_id - FIRST_GLTF_MESH_ID) / 3)
                    } else {
                        None
                    };
                    if want_slot != bound_gltf_slot {
                        rp.set_bind_group(1, mat_bg, &[]);
                        bound_gltf_slot = want_slot;
                    }
                    let off = (batch.start as u64) * inst_stride;
                    let len = (batch.count as u64) * inst_stride;
                    rp.set_vertex_buffer(0, mesh.vb.slice(..));
                    rp.set_vertex_buffer(1, self.instance_buf.slice(off..off + len));
                    rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..mesh.index_count, 0, 0..batch.count);
                    drawn_instances += batch.count as usize;
                    triangles += ((mesh.index_count / 3) as u64) * (batch.count as u64);
                    draw_calls += 1;
                }
            }

            rp.set_pipeline(&self.sky_pipeline);
            rp.set_bind_group(0, &self.global_bg, &[]);
            rp.draw(0..3, 0..1);
            draw_calls += 1;

            if particle_count > 0 {
                rp.set_pipeline(&self.particle_pipeline);
                rp.set_bind_group(0, &self.global_bg, &[]);
                rp.set_vertex_buffer(0, self.particle_quad_vb.slice(..));
                rp.set_vertex_buffer(1, self.particle_inst_buf.slice(..));
                rp.draw(0..6, 0..particle_count as u32);
                triangles += (particle_count * 2) as u64;
                draw_calls += 1;
            }
        }

        // 2.5 Adaptive Half/Quarter-Res Crevice GTAO + Crisp Contact Shadows + Clean Forward-Mie Sun Shafts
        let rw_f = self.internal_w as f32;
        let rh_f = self.internal_h as f32;
        let (bw_u, bh_u) = self.profile.bloom_size(self.internal_w, self.internal_h);
        let (aw_u, ah_u) = self.profile.ao_size(self.internal_w, self.internal_h);
        let (vw_u, vh_u) = self.profile.vol_size(self.internal_w, self.internal_h);
        let bw = bw_u as f32;
        let bh = bh_u as f32;
        let aw = aw_u as f32;
        let ah = ah_u as f32;
        let vw = vw_u as f32;
        let vh = vh_u as f32;
        let ao_enabled = !matches!(self.quality, QualityPreset::Low);
        let enclosed_room = self.env_probe_pos[3] > 0.5;
        let run_vol = ao_enabled && enclosed_room && self.profile.vol_steps > 0;
        let sun_norm = (world.light.intensity.max(0.0) / 13.5).clamp(0.0, 4.0);
        let vol_comp_strength = if run_vol && sun_norm > 0.001 {
            match self.quality {
                QualityPreset::High => 0.44 * sun_norm,
                QualityPreset::Medium => 0.30 * sun_norm,
                QualityPreset::Low => 0.0,
            }
        } else {
            0.0
        };
        if ao_enabled {
            let (ao_strength, contact_len, vol_str) = match self.quality {
                QualityPreset::High => (0.98, 0.28, if run_vol { 1.0 } else { 0.0 }),
                QualityPreset::Medium => (0.82, 0.20, if run_vol { 0.72 } else { 0.0 }),
                QualityPreset::Low => (0.0, 0.0, 0.0),
            };
            let room_steps = if run_vol {
                self.profile.vol_steps.clamp(8, 20) as f32
            } else {
                0.0
            };
            let ao_u = AoUniform {
                inv_view_proj: inv_view_proj.to_cols_array_2d(),
                view_proj: view_proj.to_cols_array_2d(),
                light_view_proj_0: csm.near.to_cols_array_2d(),
                camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, rw_f],
                light_dir: [to_light.x, to_light.y, to_light.z, rh_f],
                ao_params: [ao_strength, contact_len, 1.0 / aw, 1.0 / ah],
                vol_params: [vol_str, 1.0 / vw, room_steps, 1.0 / vh],
                room_min: [self.env_box_min[0], self.env_box_min[1], self.env_box_min[2], 0.0],
                room_max: [self.env_box_max[0], self.env_box_max[1], self.env_box_max[2], if enclosed_room { 1.0 } else { 0.0 }],
            };
            queue.write_buffer(&self.ao_buf, 0, bytemuck::bytes_of(&ao_u));
            if run_vol {
                run_post_pass(&mut enc, "esr_vol_raw", &self.vol_a_view, &self.vol_raw_pipeline, &self.ao_bg);
                run_post_pass(&mut enc, "esr_vol_blur_h", &self.vol_b_view, &self.vol_blur_h_pipeline, &self.vol_blur_h_bg);
                run_post_pass(&mut enc, "esr_vol_blur_v", &self.vol_a_view, &self.vol_blur_v_pipeline, &self.vol_blur_v_bg);
                draw_calls += 3;
            }
            run_post_pass(&mut enc, "esr_ao_raw", &self.ao_a_view, &self.ao_pipeline, &self.ao_bg);
            run_post_pass(&mut enc, "esr_ao_blur_h", &self.ao_b_view, &self.ao_blur_pipeline, &self.ao_blur_bg);
            run_post_pass(&mut enc, "esr_ao_blur_v", &self.ao_a_view, &self.ao_blur_v_pipeline, &self.ao_blur_v_bg);
            draw_calls += 3;
        }

        // 3. Fast Half-Res Bloom Pass (Medium / High)
        let bloom_enabled = self.quality.bloom_enabled() && world.environment.bloom_strength > 0.001;
        let cas_strength = if self.render_scale < 0.99 {
            ((1.0 - self.render_scale) * 1.65).clamp(0.28, 0.75)
        } else if self.quality.fxaa_enabled() {
            0.42
        } else {
            0.0
        };
        let bright_u = PostUniform {
            params: [world.environment.exposure, world.environment.bloom_strength, world.environment.bloom_threshold, 0.0],
            texel: [1.0 / rw_f, 1.0 / rh_f, 0.0, 0.0],
            vol_color: [0.0; 4],
        };
        let blur_h_u = PostUniform {
            params: [world.environment.exposure, world.environment.bloom_strength, world.environment.bloom_threshold, 1.0],
            texel: [1.35 / bw, 1.35 / bh, 0.0, 0.0],
            vol_color: [0.0; 4],
        };
        let blur_v_u = PostUniform {
            params: [world.environment.exposure, world.environment.bloom_strength, world.environment.bloom_threshold, 0.0],
            texel: [1.35 / bw, 1.35 / bh, 0.0, 0.0],
            vol_color: [0.0; 4],
        };
        let comp_u = PostUniform {
            params: [
                world.environment.exposure,
                if bloom_enabled { world.environment.bloom_strength } else { 0.0 },
                world.environment.bloom_threshold,
                0.0,
            ],
            texel: [1.0 / rw_f, 1.0 / rh_f, cas_strength, if ao_enabled { 1.0 } else { 0.0 }],
            vol_color: [lc[0], lc[1], lc[2], vol_comp_strength],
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

        // 4. AgX Tonemap + Bloom + Volumetric God Rays + AA (fused 1-pass at >1080p!) + HUD Overlay
        let fxaa_enabled = self.quality.fxaa_enabled();
        let use_fused_4k_aa = fxaa_enabled && (self.internal_w > 1920 || self.internal_h > 1080);
        if fxaa_enabled && !use_fused_4k_aa {
            run_post_pass(&mut enc, "esr_tonemap_luma", &self.aa_view, &self.tonemap_luma_pipeline, &self.post_comp_bg);
        }

        build_hud_vertices_into(&world.hud, self.width as f32, self.height as f32, &mut self.scratch_hud);
        let hud_count = self.scratch_hud.len().min(self.hud_cap);
        if hud_count > 0 {
            queue.write_buffer(&self.hud_vb, 0, bytemuck::cast_slice(&self.scratch_hud[..hud_count]));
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
            if use_fused_4k_aa {
                rp.set_pipeline(&self.composite_aa_pipeline);
                rp.set_bind_group(0, &self.post_comp_bg, &[]);
            } else if fxaa_enabled {
                rp.set_pipeline(&self.fxaa_pipeline);
                rp.set_bind_group(0, &self.post_fxaa_bg, &[]);
            } else {
                rp.set_pipeline(&self.composite_pipeline);
                rp.set_bind_group(0, &self.post_comp_bg, &[]);
            }
            rp.draw(0..3, 0..1);
            draw_calls += 1;

            if hud_count > 0 {
                rp.set_pipeline(&self.hud_pipeline);
                rp.set_bind_group(0, &self.hud_bg, &[]);
                rp.set_vertex_buffer(0, self.hud_vb.slice(..));
                rp.draw(0..hud_count as u32, 0..1);
                draw_calls += 1;
            }
        }

        queue.submit(std::iter::once(enc.finish()));
        RenderStats {
            draws: drawn_instances,
            draw_calls,
            culled,
            triangles,
            point_lights: pl_count,
            particles: particle_count,
            bloom_enabled,
            aa_mode: if use_fused_4k_aa { "fused_aa".to_string() } else if fxaa_enabled { "fxaa".to_string() } else { "none".to_string() },
            csm_cascades: 2,
            csm_far_skipped: !update_c1,
            render_scale: self.render_scale,
            mesh_cache_bytes: self.mesh_cache.used_bytes(),
        }
    }
}

fn create_main_pipeline(
    device: &wgpu::Device,
    main_layout: &wgpu::PipelineLayout,
    hdr_format: wgpu::TextureFormat,
    shadow_filter_mode: u32,
) -> wgpu::RenderPipeline {
    let specialized = include_str!("shader.wgsl").replace(
        "const SHADOW_FILTER_MODE: u32 = 2u;",
        &format!("const SHADOW_FILTER_MODE: u32 = {}u;", shadow_filter_mode.min(3)),
    );
    let main_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("esr_pbr_csm_inst_shader_spec"),
        source: wgpu::ShaderSource::Wgsl(specialized.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("esr_main_inst_pipeline"),
        layout: Some(main_layout),
        vertex: wgpu::VertexState {
            module: &main_shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Vertex::desc(), ObjectInstance::desc()],
        },
        fragment: Some(wgpu::FragmentState {
            module: &main_shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: hdr_format,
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
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn make_shadow_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("esr_csm_shadow_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Vertex::desc(), ObjectInstance::shadow_desc()],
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
                constant: 1,
                slope_scale: 1.0,
                clamp: 0.00035,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

#[allow(dead_code)]
fn make_mrt_post_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
    formats: &[wgpu::TextureFormat],
) -> wgpu::RenderPipeline {
    let targets: Vec<Option<wgpu::ColorTargetState>> = formats
        .iter()
        .map(|&format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })
        })
        .collect();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_post"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn make_post_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    make_mrt_post_pipeline(device, layout, shader, entry, &[format])
}

#[allow(dead_code)]
fn run_mrt_post_pass(
    enc: &mut wgpu::CommandEncoder,
    label: &str,
    targets: &[&wgpu::TextureView],
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
) {
    let attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = targets
        .iter()
        .map(|&view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })
        })
        .collect();
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    rp.set_pipeline(pipeline);
    rp.set_bind_group(0, bg, &[]);
    rp.draw(0..3, 0..1);
}

fn run_post_pass(
    enc: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
) {
    run_mrt_post_pass(enc, label, &[target], pipeline, bg);
}

fn create_instance_buf(device: &wgpu::Device, cap: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("esr_instance_buf"),
        size: (cap * std::mem::size_of::<ObjectInstance>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_shadow_tex(device: &wgpu::Device, label: &str, cascade_res: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: cascade_res,
            height: cascade_res,
            depth_or_array_layers: 1,
        },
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
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_hdr_tex(device: &wgpu::Device, label: &str, format: wgpu::TextureFormat, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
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

fn make_mat_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    albedo_view: &wgpu::TextureView,
    mr_view: &wgpu::TextureView,
    normal_view: &wgpu::TextureView,
    emissive_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("esr_mat_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(albedo_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(mr_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(normal_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(emissive_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn make_global_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    shadow_view_0: &wgpu::TextureView,
    shadow_view_1: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    env_cube_view: &wgpu::TextureView,
    brdf_lut_view: &wgpu::TextureView,
    env_sampler: &wgpu::Sampler,
    irrad_vol_view: &wgpu::TextureView,
    planar_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("esr_global_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(shadow_view_0) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(shadow_view_1) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(shadow_sampler) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(env_cube_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(brdf_lut_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(env_sampler) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(irrad_vol_view) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(planar_view) },
        ],
    })
}

fn planar_size(rw: u32, rh: u32) -> (u32, u32) {
    let div = if rw > 1920 || rh > 1080 { 3 } else { 2 };
    ((rw / div).max(16), (rh / div).max(16))
}

fn create_planar_tex(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    w: u32,
    h: u32,
) -> (wgpu::Texture, wgpu::TextureView, [wgpu::TextureView; 4]) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w.max(8), height: h.max(8), depth_or_array_layers: 1 },
        mip_level_count: 4,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let full = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mips = std::array::from_fn(|m| {
        tex.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: m as u32,
            mip_level_count: Some(1),
            ..Default::default()
        })
    });
    (tex, full, mips)
}

fn make_planar_blur_bgs(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    src_mips: &[wgpu::TextureView; 4],
    sampler: &wgpu::Sampler,
) -> [wgpu::BindGroup; 3] {
    std::array::from_fn(|k| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("esr_planar_blur_h_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src_mips[k]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    })
}

fn make_planar_blur_v_bgs(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    tmp_mips: &[wgpu::TextureView; 4],
    sampler: &wgpu::Sampler,
) -> [wgpu::BindGroup; 3] {
    std::array::from_fn(|k| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("esr_planar_blur_v_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&tmp_mips[k + 1]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    })
}

fn make_probe_global_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    shadow_view_0: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    irrad_vol_view: &wgpu::TextureView,
    env_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("esr_probe_global_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(shadow_view_0) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(shadow_sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(irrad_vol_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(env_sampler) },
        ],
    })
}

fn make_probe_quad_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
    hdr_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_quad"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: hdr_format,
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

fn create_irrad_vol_tex(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_irrad_vol"),
        size: wgpu::Extent3d {
            width: ibl::IRRAD_X,
            height: ibl::IRRAD_Y,
            depth_or_array_layers: ibl::IRRAD_TEX_DEPTH,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    });
    (tex, view)
}

fn upload_irrad_vol(queue: &wgpu::Queue, tex: &wgpu::Texture, probe: &ibl::EnvProbeData) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice::<[u16; 4], u8>(&probe.irrad_vol),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(ibl::IRRAD_X * 8),
            rows_per_image: Some(ibl::IRRAD_Y),
        },
        wgpu::Extent3d {
            width: ibl::IRRAD_X,
            height: ibl::IRRAD_Y,
            depth_or_array_layers: ibl::IRRAD_TEX_DEPTH,
        },
    );
}

fn create_env_cube_tex(device: &wgpu::Device, format: wgpu::TextureFormat, size: u32, mip_count: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_env_cube"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    (tex, view)
}

#[allow(dead_code)]
fn upload_env_cube(queue: &wgpu::Queue, tex: &wgpu::Texture, base_size: u32, probe: &ibl::EnvProbeData) {
    for (mip, data) in probe.mips.iter().enumerate() {
        let ms = (base_size >> mip).max(1);
        let bytes = bytemuck::cast_slice::<[u16; 4], u8>(data);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: mip as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ms * 8),
                rows_per_image: Some(ms),
            },
            wgpu::Extent3d { width: ms, height: ms, depth_or_array_layers: 6 },
        );
    }
}

fn create_brdf_lut_tex(device: &wgpu::Device, queue: &wgpu::Queue, data: &[[u16; 4]]) -> (wgpu::Texture, wgpu::TextureView) {
    let sz = ibl::BRDF_LUT_SIZE;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_brdf_lut"),
        size: wgpu::Extent3d { width: sz, height: sz, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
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
        bytemuck::cast_slice::<[u16; 4], u8>(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(sz * 8),
            rows_per_image: Some(sz),
        },
        wgpu::Extent3d { width: sz, height: sz, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_ao_tex(device: &wgpu::Device, label: &str, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_ao_solid_tex(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, rgba: [u8; 4]) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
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
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_ao_white_tex(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::Texture, wgpu::TextureView) {
    create_ao_solid_tex(device, queue, "esr_ao_white", [255, 255, 255, 255])
}

fn create_vol_tex(device: &wgpu::Device, label: &str, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_vol_zero_tex(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_vol_zero"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let zeros = [0u8; 4];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &zeros,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

#[allow(clippy::too_many_arguments)]
fn make_ao_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    depth_view: &wgpu::TextureView,
    ao_src: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    shadow_view_0: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    vol_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("esr_ao_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ao_src) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(shadow_view_0) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(shadow_sampler) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(vol_view) },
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
    ao_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("esr_post_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(tex1) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(tex2) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ao_view) },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_normal_matrix_guards_singular_scale() {
        let singular = Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0));
        let n = safe_normal_matrix(singular);
        assert!(n.is_finite());
        assert_eq!(n, Mat4::IDENTITY);
    }

    #[test]
    fn instanced_batching_merges_thousand_identical_meshes_into_one_batch() {
        let mut tagged: Vec<(u32, u32)> = (0..1000).map(|i| (MESH_BOX, i)).collect();
        let mut upload = Vec::new();
        let mut batches = Vec::new();
        pack_instanced_batches(&mut tagged, &mut upload, &mut batches);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].count, 1000);
        assert_eq!(upload.len(), 1000);
    }

    #[test]
    fn instanced_batching_groups_mixed_meshes_contiguously() {
        let mut tagged = vec![(2u32, 10), (0u32, 20), (2u32, 30), (1u32, 40), (0u32, 50)];
        let mut upload = Vec::new();
        let mut batches = Vec::new();
        pack_instanced_batches(&mut tagged, &mut upload, &mut batches);
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].mesh_id, 0);
        assert_eq!(batches[0].count, 2);
        assert_eq!(batches[1].mesh_id, 1);
        assert_eq!(batches[1].count, 1);
        assert_eq!(batches[2].mesh_id, 2);
        assert_eq!(batches[2].count, 2);
        assert_eq!(upload.len(), 5);
    }

    #[test]
    fn object_instance_is_compact_and_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<ObjectInstance>(), 160);
        assert_eq!(std::mem::size_of::<ObjectInstance>() % 16, 0);
    }

    #[test]
    fn screen_space_lod_selects_expected_tiers() {
        let fov = 54.0_f32.to_radians();
        assert_eq!(select_mesh_lod(4.0, 1.0, fov), 0);
        assert_eq!(select_mesh_lod(25.0, 1.0, fov), 1);
        assert_eq!(select_mesh_lod(90.0, 1.0, fov), 2);
    }

    #[test]
    fn fast_normal_matrix_matches_inverse_transpose() {
        let tf = Transform {
            position: Vec3::new(3.0, -2.0, 5.0),
            rotation: glam::Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.4, 0.25),
            scale: Vec3::new(1.5, 0.4, 2.8),
        };
        let shape_s = Vec3::new(0.8, 1.2, 0.6);
        let model = tf.matrix() * Mat4::from_scale(shape_s);
        let a = fast_normal_matrix(&tf, shape_s);
        let b = safe_normal_matrix(model);
        for c in 0..3 {
            let diff = (a.col(c).truncate() - b.col(c).truncate()).length();
            assert!(diff < 1e-4, "col {c} mismatch: {diff}");
        }
    }
}