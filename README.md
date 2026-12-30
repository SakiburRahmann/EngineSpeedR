# EngineSpeedR v0.2

A lightweight, low-end-first, **AI-native 3D game engine** written in Rust — built so AI agents and humans can create fast, responsive 3D games with **zero recompiles** during gameplay authoring.

## What's Inside v0.2
- **`esr_core`** — `bevy_ecs` world, deterministic fixed-timestep clock & FNV-1a state hashing, unified input state, collision/sensor events, dynamic point lights, particle system, GPU HUD state, game variables, and v2 TOML scene schema (with `follow_entity`, `patrol`, `spin`, `bob`, `gltf`).
- **`esr_physics`** — `rapier3d` deterministic rigid-body & kinematic physics, sensors, collision event queue, grounding probe, impulses, velocity control, and raycasts.
- **`esr_script`** — Hot-reloadable embedded **Rhai** scripting (`on_init`, `on_tick`) with safe operation limits and full game API (input, physics, spawn/destroy, particles, point lights, HUD, procedural SFX, shared variables).
- **`esr_audio`** — Pure-Rust procedural SFX synthesizer (`rodio`) with `jump`, `collect`, `impact`, `blast`, `explosion`, and `victory` sounds (auto-silent in headless mode).
- **`esr_render`** — Lean `wgpu` HDR PBR pipeline (DX12 default on Windows, Vulkan/Metal elsewhere):
  - Cook-Torrance GGX shading + **up to 16 dynamic point lights**
  - **PCF directional shadows** (1024 / 2048 / 4096 quality presets)
  - **Half-res HDR Bloom** + ACES Filmic tone mapping + vignette + distance fog
  - **Additive glowing particle billboards**
  - **`.glb` / `.gltf` 3D mesh loader** with GPU caching
  - **Built-in GPU HUD overlay** (crisp bitmap text, progress/energy bars, crosshair)
  - **Frustum sphere culling** + per-frame draw/triangle/cull stats
  - Exact pixel parity between Live Window and Headless PNG screenshots!
- **`esr_cli` (`speedr`)** — Single self-contained binary with live 3D window, CLI tools, automated headless playtesting, and built-in **JSON-RPC 2.0 server over stdio** (17 native methods, zero external middleware).

## Quick Commands
```bash
# Play the showcase 3D game (Orb Runner)
target\release\speedr.exe run scenes/orb_runner.scene.toml

# Run an automated headless playtest + capture screenshot with HUD, bloom & particles
target\release\speedr.exe playtest scenes/orb_runner.scene.toml --inputs tests/orb_playtest.json -s orb_playtest.png

# Inspect / validate / step / raycast / screenshot
target\release\speedr.exe validate scenes/orb_runner.scene.toml
target\release\speedr.exe step scenes/arena.scene.toml --ticks 600
target\release\speedr.exe screenshot scenes/arena.scene.toml -o arena_shot.png --ticks 120 --quality medium

# Built-in native JSON-RPC 2.0 agent server over stdio
target\release\speedr.exe serve scenes/orb_runner.scene.toml
```
