# EngineSpeedR

A lightweight, low-end-first, AI-native 3D game engine written in Rust.

## Design Goals
- **Small & Fast:** Lean `wgpu` PBR renderer, quality presets (`low` / `medium` / `high`), tiny stripped release binary.
- **Deterministic Simulation:** `bevy_ecs` + `rapier3d` fixed-timestep physics with FNV-1a state hashing for competitive multiplayer and automated agent testing.
- **AI-Native Inside the Binary:** Plain-text TOML scenes with live hot-reload, headless simulation stepping, raycasts, offscreen PNG screenshots, and a built-in JSON-RPC 2.0 server over stdio — zero external middleware required.

## Quick Commands
```bash
# Validate a scene
cargo run -- validate scenes/arena.scene.toml

# Inspect world state (JSON)
cargo run -- inspect scenes/arena.scene.toml --ticks 60

# Deterministic headless physics step
cargo run -- step scenes/arena.scene.toml --ticks 180

# Physics raycast
cargo run -- raycast scenes/arena.scene.toml --origin 0,10,0 --dir 0,-1,0

# Headless offscreen PNG screenshot (no window needed)
cargo run -- screenshot scenes/arena.scene.toml -o shot.png --ticks 90 --quality medium

# Launch live 3D window (WASD+Drag, F5/R reload, 1/2/3 quality)
cargo run -- run scenes/arena.scene.toml

# Start built-in native JSON-RPC 2.0 agent server over stdio
cargo run -- serve scenes/arena.scene.toml
```

## Workspace
- `crates/esr_core` — ECS components, TOML scene schema, validator, deterministic state hashing
- `crates/esr_physics` — Rapier3D deterministic fixed-timestep simulation, impulses, raycasts
- `crates/esr_render` — Lean `wgpu` forward PBR renderer, PCF directional shadows, procedural sky, headless PNG capture
- `crates/esr_cli` — Single `speedr` binary (live window + CLI + built-in JSON-RPC stdio server)
