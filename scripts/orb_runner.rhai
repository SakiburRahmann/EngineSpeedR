// EngineSpeedR v0.2 — Hot-reloadable gameplay script for Orb Runner!
// Edit this file and save while `speedr run` is open: changes reload live with zero Rust recompile.

fn on_init() {
    set_num("score", 0.0);
    set_num("total_orbs", 5.0);
    set_num("energy", 1.0);
    set_num("won", 0.0);
    hud_crosshair(false);
    spawn_burst(0.0, 2.2, 0.0, 36, 0.2, 0.85, 1.0, 5.5);
}

fn on_tick() {
    let dt = dt();
    let t = time_sec();
    let score = get_num("score");
    let total = get_num("total_orbs");
    let energy = get_num("energy");
    let won = get_num("won");

    // --- Player Movement (WASD / Arrows + Space Jump + E Energy Pulse) ---
    let px = pos_x("player");
    let py = pos_y("player");
    let pz = pos_z("player");
    let vx = vel_x("player");
    let vy = vel_y("player");
    let vz = vel_z("player");

    let move_x = 0.0;
    let move_z = 0.0;
    if input_down("a") || input_down("left") { move_x -= 1.0; }
    if input_down("d") || input_down("right") { move_x += 1.0; }
    if input_down("w") || input_down("up") { move_z -= 1.0; }
    if input_down("s") || input_down("down") { move_z += 1.0; }

    let fwd_x = cam_fwd_x();
    let fwd_z = cam_fwd_z();
    let right_x = cam_right_x();
    let right_z = cam_right_z();
    // Map input W/S to forward/back (-move_z) and A/D to left/right (move_x) relative to camera look
    let inp_fwd = -move_z;
    let inp_right = move_x;
    let wish_x = fwd_x * inp_fwd + right_x * inp_right;
    let wish_z = fwd_z * inp_fwd + right_z * inp_right;

    let speed = 9.5;
    if wish_x != 0.0 || wish_z != 0.0 {
        let len = sqrt(wish_x * wish_x + wish_z * wish_z);
        let tx = (wish_x / len) * speed;
        let tz = (wish_z / len) * speed;
        set_vel("player", vx * 0.72 + tx * 0.28, vy, vz * 0.72 + tz * 0.28);
    }

    // Jump when grounded
    if (input_pressed("space")) && is_grounded("player") {
        apply_impulse("player", 0.0, 11.5, 0.0);
        play_sfx("jump");
        spawn_burst(px, py - 0.5, pz, 18, 0.3, 0.9, 1.0, 4.0);
    }

    // Energy Dash / Shockwave Burst (E key)
    if energy < 1.0 {
        energy = energy + dt * 0.32;
        if energy > 1.0 { energy = 1.0; }
        set_num("energy", energy);
    }
    if input_pressed("e") && energy >= 0.5 {
        set_num("energy", energy - 0.5);
        play_sfx("blast");
        spawn_burst(px, py + 0.2, pz, 55, 0.15, 0.85, 1.0, 9.0);
        if wish_x != 0.0 || wish_z != 0.0 {
            let len = sqrt(wish_x * wish_x + wish_z * wish_z);
            apply_impulse("player", (wish_x / len) * 14.0, 2.5, (wish_z / len) * 14.0);
        } else {
            apply_impulse("player", fwd_x * 14.0, 2.5, fwd_z * 14.0);
        }
    }

    // Keep player inside arena bounds gently
    if py < -4.0 {
        set_pos("player", 0.0, 2.2, 6.0);
        spawn_burst(0.0, 2.2, 6.0, 24, 1.0, 0.3, 0.3, 5.0);
    }

    // --- Collectible Energy Orbs ---
    let orbs = entities_with_tag("orb");
    for orb_name in orbs {
        let d = distance("player", orb_name);
        if d < 1.75 {
            let ox = pos_x(orb_name);
            let oy = pos_y(orb_name);
            let oz = pos_z(orb_name);
            destroy(orb_name);
            score += 1.0;
            set_num("score", score);
            set_num("energy", 1.0);
            spawn_burst(ox, oy, oz, 65, 1.0, 0.78, 0.18, 8.5);
            spawn_burst(ox, oy, oz, 35, 0.25, 0.92, 1.0, 6.5);
            play_sfx("collect");
        }
    }

    // --- Win Condition ---
    if won < 0.5 && score >= total {
        set_num("won", 1.0);
        play_sfx("victory");
        spawn_burst(px, py + 1.5, pz, 110, 1.0, 0.85, 0.2, 10.0);
    }

    // --- Ambient beacon sparks around center core ---
    if tick() % 8 == 0 {
        spawn_burst(0.0, 2.8, 0.0, 3, 0.12, 0.85, 1.0, 2.8);
    }

    // --- Crisp GPU HUD ---
    let sc_i = to_int(score);
    let tot_i = to_int(total);
    hud_text_color("title", "ENGINESPEEDR V0.2  |  ORB RUNNER", 0.025, 0.03, 1.0, 0.45, 0.90, 1.0);
    hud_text("score", "ORBS: " + to_string(sc_i) + " / " + to_string(tot_i), 0.025, 0.085, 1.25);
    let secs = round(t * 10.0) / 10.0;
    hud_text("timer", "TIME: " + to_string(secs) + "S", 0.80, 0.03, 1.0);
    hud_text("energy_lbl", "ENERGY", 0.025, 0.885, 0.85);
    hud_bar("energy_bar", 0.025, 0.925, 0.22, 0.026, get_num("energy"), 0.16, 0.85, 1.0);
    hud_text_color("controls", "WASD MOVE  MOUSE LOOK  SPACE JUMP  E PULSE  TAB UNLOCK", 0.36, 0.925, 0.68, 0.84, 0.90, 0.98);

    if get_num("won") > 0.5 {
        hud_text_color("win", "ARENA CLEARED! ALL ORBS COLLECTED", 0.26, 0.17, 1.35, 1.0, 0.84, 0.22);
    }
}
