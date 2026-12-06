# ============================================================================
# sensitivity_study.jl - Ablation & Sensitivity Experiments for Conference Paper
# ============================================================================

using LinearAlgebra
using Random
using Statistics

include("CoreLogic.jl")

function is_enemy_active_custom(step::Int, t_on::Int, t_cycle::Int, t_delay::Int=20)
    if t_on <= 0 || step < t_delay
        return false
    end
    return ((step - t_delay) % t_cycle) < t_on
end

function perceived_intensity_custom(pos::Vec2, env::SimulationEnv, step::Int, t_on::Int, t_cycle::Int, alpha_e::Float64)
    target_signal = intensity(pos, env.tower)
    if is_enemy_active_custom(step, t_on, t_cycle)
        return target_signal + intensity(pos, env.enemy_tower) * alpha_e
    end
    return target_signal
end

function gradient_angle_custom(pos::Vec2, env::SimulationEnv, step::Int, t_on::Int, t_cycle::Int, alpha_e::Float64; eps::Float64=1e-5)::Float64
    gx = (perceived_intensity_custom(Vec2(pos.x + eps, pos.y), env, step, t_on, t_cycle, alpha_e) -
          perceived_intensity_custom(Vec2(pos.x - eps, pos.y), env, step, t_on, t_cycle, alpha_e)) / (2.0 * eps)
    gy = (perceived_intensity_custom(Vec2(pos.x, pos.y + eps), env, step, t_on, t_cycle, alpha_e) -
          perceived_intensity_custom(Vec2(pos.x, pos.y - eps), env, step, t_on, t_cycle, alpha_e)) / (2.0 * eps)
    return normalize_angle(atan(gy, gx))
end

function do_normal_step_custom!(rs::RobotState, env::SimulationEnv, step::Int, t_on::Int, t_cycle::Int, alpha_e::Float64)
    robot = rs.robot
    if robot.state == :MoveToTower
        robot.angle = gradient_angle_custom(robot.pos, env, step, t_on, t_cycle, alpha_e)
        rs.needs_orientation = false
        if u_fwd!(robot, env)
            rs.last_action = :u_fwd
        else
            measured_hit_i = perceived_intensity_custom(robot.pos, env, step, t_on, t_cycle, alpha_e)
            new_i_H = max(measured_hit_i, robot.hit_intensity)
            robot.hit_intensity = new_i_H
            robot.state = :FollowObstacle
            robot.angle = normalize_angle(robot.angle - π / 2)
            rs.follow = FollowState(new_i_H, new_i_H, measured_hit_i, 0, false, true)
            rs.last_action = :u_fol_turn
        end
    elseif robot.state == :FollowObstacle
        follow_result = u_fol!(robot, env)
        if follow_result == :Turned
            rs.last_action = :u_fol_turn
            return
        end
        rs.last_action = :u_fol
        cur_i = perceived_intensity_custom(robot.pos, env, step, t_on, t_cycle, alpha_e)
        rs.high_intensity_memory = max(rs.high_intensity_memory, cur_i)
        if update_follow_peak!(rs, cur_i)
            robot.hit_intensity = rs.follow.local_max_i
            robot.state = :MoveToTower
            rs.follow.active = false
            rs.high_intensity_memory = max(rs.high_intensity_memory, rs.follow.local_max_i)
            robot.angle = gradient_angle_custom(robot.pos, env, step, t_on, t_cycle, alpha_e)
            rs.needs_orientation = false
            rs.last_action = :u_ori
        end
    end
end

function update_robot_step_custom!(rs::RobotState, env::SimulationEnv, step::Int, t_on::Int, t_cycle::Int, alpha_e::Float64)
    rs.reached && return
    if distance(rs.robot.pos, env.tower) < TOWER_REACH_DIST
        rs.reached = true
        rs.reached_step = step
        rs.last_action = :Arrived
        return
    end
    cur_perceived = perceived_intensity_custom(rs.robot.pos, env, step, t_on, t_cycle, alpha_e)

    if rs.strategy == :Naive
        if cur_perceived > rs.high_intensity_memory
            rs.high_intensity_memory = cur_perceived
        end
        do_normal_step_custom!(rs, env, step, t_on, t_cycle, alpha_e)
    elseif rs.strategy == :Cautious
        if rs.anti_enemy == :Normal
            if is_spike_anomaly(cur_perceived, rs.prev_perceived)
                rs.anti_enemy = :Paused
                rs.frozen_angle = rs.robot.angle
                rs.frozen_state = rs.robot.state
                rs.confirm_counter = 0
                rs.last_action = :Stopped
            else
                if is_drop_anomaly(cur_perceived, rs.prev_perceived)
                    rs.high_intensity_memory = max(rs.high_intensity_memory, cur_perceived)
                end
                do_normal_step_custom!(rs, env, step, t_on, t_cycle, alpha_e)
            end
        elseif rs.anti_enemy == :Paused
            rs.last_action = :Stopped
            if is_drop_anomaly(cur_perceived, rs.prev_perceived)
                rs.confirm_counter = 1
            elseif is_spike_anomaly(cur_perceived, rs.prev_perceived)
                rs.confirm_counter = 0
            elseif rs.confirm_counter > 0
                rs.confirm_counter += 1
                if rs.confirm_counter >= ENEMY_CONFIRM_STEPS
                    rs.anti_enemy = :Normal
                    rs.confirm_counter = 0
                    rs.robot.state = rs.frozen_state
                    rs.robot.angle = rs.frozen_angle
                    rs.last_action = :Resumed
                end
            end
        end
    elseif rs.strategy == :Inertial
        if rs.anti_enemy == :Normal
            if is_spike_anomaly(cur_perceived, rs.prev_perceived)
                rs.anti_enemy = :InertialMode
                rs.frozen_angle = rs.robot.angle
                rs.frozen_state = rs.robot.state
                perform_inertial_motion!(rs, env, step)
            else
                if is_drop_anomaly(cur_perceived, rs.prev_perceived)
                    rs.high_intensity_memory = max(rs.high_intensity_memory, cur_perceived)
                end
                do_normal_step_custom!(rs, env, step, t_on, t_cycle, alpha_e)
            end
        elseif rs.anti_enemy == :InertialMode
            if is_drop_anomaly(cur_perceived, rs.prev_perceived)
                rs.anti_enemy = :Normal
                rs.high_intensity_memory = max(rs.high_intensity_memory, cur_perceived)
                rs.last_action = :Resumed
            else
                perform_inertial_motion!(rs, env, step)
            end
        end
    end

    post_perceived = perceived_intensity_custom(rs.robot.pos, env, step, t_on, t_cycle, alpha_e)
    if rs.strategy == :Naive || rs.anti_enemy == :Normal
        if post_perceived > rs.high_intensity_memory
            rs.high_intensity_memory = post_perceived
        end
    end
    rs.prev_perceived = post_perceived
end

function generate_env_density(obs_range::UnitRange{Int})
    tower = Vec2(18.0, 18.0)
    robot_start = Vec2(2.0, 1.0)
    obstacles = Obstacle[]
    target_obstacles = rand(obs_range)
    attempts = 0
    MARGIN = 1.0
    while length(obstacles) < target_obstacles && attempts < 2000
        attempts += 1
        if rand() < 0.5
            w = rand() * 4.0 + 3.0
            h = rand() * 0.8 + 0.8
        else
            w = rand() * 0.8 + 0.8
            h = rand() * 4.0 + 3.0
        end
        x = rand() * (GRID_WIDTH - w - 2 * MARGIN) + MARGIN
        y = rand() * (GRID_HEIGHT - h - 2 * MARGIN) + MARGIN
        cand = Obstacle(x, y, x + w, y + h)
        if cand.xmin < MARGIN || cand.xmax > (GRID_WIDTH - MARGIN) ||
           cand.ymin < MARGIN || cand.ymax > (GRID_HEIGHT - MARGIN)
            continue
        end
        if cand.xmax >= tower.x - 2.0 && cand.xmin <= tower.x + 2.0 &&
           cand.ymax >= tower.y - 2.0 && cand.ymin <= tower.y + 2.0
            continue
        end
        if cand.xmax >= robot_start.x - 2.0 && cand.xmin <= robot_start.x + 2.0 &&
           cand.ymax >= robot_start.y - 2.0 && cand.ymin <= robot_start.y + 2.0
            continue
        end
        if any(obs -> creates_narrow_gap(cand, obs, 0.8), obstacles)
            continue
        end
        push!(obstacles, cand)
    end
    temp_env = SimulationEnv(GRID_WIDTH, GRID_HEIGHT, tower, Vec2(0.0, 0.0), obstacles)
    enemy_pos = Vec2(0.0, 0.0)
    while true
        cand = Vec2(rand() * (GRID_WIDTH - 2 * COLLISION_RADIUS) + COLLISION_RADIUS,
                    rand() * (GRID_HEIGHT - 2 * COLLISION_RADIUS) + COLLISION_RADIUS)
        if is_valid_pos(cand, temp_env) && distance(cand, robot_start) > 6.0 && distance(cand, tower) > 8.0
            enemy_pos = cand
            break
        end
    end
    return SimulationEnv(GRID_WIDTH, GRID_HEIGHT, tower, enemy_pos, obstacles)
end

function eval_setting(envs::Vector{SimulationEnv}, t_on::Int, t_cycle::Int, alpha_e::Float64; max_steps::Int=2000)
    strategies = [:Naive, :Cautious, :Inertial]
    succ_counts = Dict(s => 0 for s in strategies)
    succ_steps = Dict(s => Int[] for s in strategies)
    capped_steps = Dict(s => Int[] for s in strategies)

    for env in envs
        states = RobotState[]
        for strat in strategies
            robot = Robot(Vec2(2.0, 1.0), 0.0, :MoveToTower, 0.0)
            robot.angle = gradient_angle_custom(robot.pos, env, 0, t_on, t_cycle, alpha_e)
            init_i = perceived_intensity_custom(robot.pos, env, 0, t_on, t_cycle, alpha_e)
            push!(states, RobotState(
                robot, strat, FollowState(init_i, init_i, init_i, 0, false, false),
                init_i, init_i, :Normal, 0.0, :MoveToTower, 0, false, 0, false, :u_ori
            ))
        end
        step = 0
        while step < max_steps && !all(rs -> rs.reached, states)
            step += 1
            for rs in states
                update_robot_step_custom!(rs, env, step, t_on, t_cycle, alpha_e)
            end
        end
        for rs in states
            s = rs.strategy
            if rs.reached
                succ_counts[s] += 1
                push!(succ_steps[s], rs.reached_step)
                push!(capped_steps[s], rs.reached_step)
            else
                push!(capped_steps[s], max_steps)
            end
        end
    end

    N = length(envs)
    for s in strategies
        sr = 100.0 * succ_counts[s] / N
        ms = isempty(succ_steps[s]) ? NaN : mean(succ_steps[s])
        med = isempty(succ_steps[s]) ? NaN : median(succ_steps[s])
        cap = mean(capped_steps[s])
        println("  $s: Succ=$(round(sr, digits=2))%, MeanSucc=$(round(ms, digits=1)), MedSucc=$(round(med, digits=1)), Capped=$(round(cap, digits=1))")
    end
end

Random.seed!(42)
N_ENVS = 2000
println("Generating $N_ENVS baseline mazes (10..16 obstacles)...")
base_envs = [generate_env_density(10:16) for _ in 1:N_ENVS]

println("\n=== EXPERIMENT 1: Duty Cycle Sweep (T_cycle=40, alpha_e=1.0) ===")
for t_on in [0, 4, 10, 20, 30]
    duty = round(Int, 100 * t_on / 40)
    println("Duty Cycle = $(duty)% (T_on=$t_on, T_off=$(40-t_on)):")
    eval_setting(base_envs, t_on, 40, 1.0)
end

println("\n=== EXPERIMENT 2: Adversary Power Sweep (T_on=10, T_cycle=40) ===")
for alpha_e in [0.5, 1.0, 2.5, 5.0]
    println("Alpha_e = $alpha_e:")
    eval_setting(base_envs, 10, 40, alpha_e)
end

println("\n=== EXPERIMENT 3: Obstacle Density Sweep (T_on=10, T_cycle=40, alpha_e=1.0) ===")
for (label, r) in [("Sparse (5..8)", 5:8), ("Moderate (10..16)", 10:16), ("Dense (18..24)", 18:24)]
    Random.seed!(100)
    envs_d = [generate_env_density(r) for _ in 1:N_ENVS]
    println("Density = $label:")
    eval_setting(envs_d, 10, 40, 1.0)
end

