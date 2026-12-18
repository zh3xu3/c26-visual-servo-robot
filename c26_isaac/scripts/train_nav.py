#!/usr/bin/env python3
"""SAC training for C26 LiDAR navigation in Isaac Sim (skrl 2.1.0)."""
import os
import sys
import argparse
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_env(headless=True, num_rays=180, difficulty=0.0):
    from env.isaac_nav_env import IsaacNavEnv
    return IsaacNavEnv(headless=headless, num_lidar_rays=num_rays, difficulty=difficulty)


def load_auto_tune(path):
    """Load auto-tune overrides from JSON. Returns dict or empty dict on error."""
    import json
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception:
        return {}


def train(args):
    from models.lidar_nav_models import LidarNavActor, LidarNavCritic
    from skrl.agents.torch.sac import SAC, SAC_CFG
    from skrl.memories.torch import RandomMemory
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    # Auto-tune config path
    auto_tune_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  'config', 'auto_tune.json')

    # Curriculum learning parameters
    difficulty = args.initial_difficulty
    difficulty_step = 0.1  # Increase by 10% each stage
    success_threshold = 0.55  # Increase difficulty when success rate > 55%
    recent_episodes = []  # Track recent episode outcomes (True=success, False=fail)
    window_size = 100  # Evaluate over last 100 episodes (more stable)

    env = make_env(headless=not args.gui, num_rays=args.num_rays, difficulty=difficulty)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Initial difficulty: {difficulty}')

    num_rays = args.num_rays
    proprio_dim = 6 + 3  # 6 proprio + 3 goal-relative

    obs_space = env.observation_space
    act_space = env.action_space

    actor = LidarNavActor(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)
    critic_1 = LidarNavCritic(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)
    critic_2 = LidarNavCritic(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)
    target_critic_1 = LidarNavCritic(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)
    target_critic_2 = LidarNavCritic(obs_space, act_space, device=device, num_rays=num_rays, proprio_dim=proprio_dim)

    memory_size = 200000  # Smaller buffer for faster save/load
    memory = RandomMemory(memory_size=memory_size, num_envs=1, device=device)

    cfg = SAC_CFG(
        gradient_steps=1,
        batch_size=1024,
        discount_factor=0.99,
        polyak=0.005,
        learning_rate=(3e-4, 3e-4, 1e-3),
        random_timesteps=200,
        learning_starts=1000,
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={'size': num_rays + proprio_dim, 'device': device},
        experiment={'directory': args.log_dir, 'experiment_name': 'c26_isaac_nav'},
    )

    agent = SAC(
        models={'policy': actor, 'critic_1': critic_1, 'critic_2': critic_2,
                'target_critic_1': target_critic_1, 'target_critic_2': target_critic_2},
        memory=memory, cfg=cfg,
        observation_space=obs_space, action_space=act_space, device=device,
    )

    checkpoint_path = os.path.join(args.checkpoint_dir, 'c26_isaac_nav.pt')
    state_path = os.path.join(args.checkpoint_dir, 'curriculum_state.json')
    if os.path.exists(checkpoint_path):
        try:
            agent.load(checkpoint_path)
            print(f'Loaded checkpoint: {checkpoint_path}')
        except Exception as e:
            print(f'Checkpoint corrupted, starting fresh: {e}')
            os.remove(checkpoint_path)
    # Resume curriculum state
    if os.path.exists(state_path):
        import json
        try:
            with open(state_path, 'r') as f:
                state = json.load(f)
            difficulty = state.get('difficulty', difficulty)
            episode_count_offset = state.get('episode_count', 0)
            recent_episodes = state.get('recent_episodes', [])
            print(f'Resumed curriculum: difficulty={difficulty}, episodes={episode_count_offset}')
        except Exception as e:
            print(f'Curriculum state corrupted, using defaults: {e}')
            episode_count_offset = 0
    else:
        episode_count_offset = 0

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    agent.init()

    # Apply initial auto-tune overrides
    at = load_auto_tune(auto_tune_path)
    if at:
        difficulty = at.get('difficulty', difficulty)
        success_threshold = at.get('success_threshold', success_threshold)
        window_size = at.get('window_size', window_size)
        print(f'Auto-tune loaded: diff={difficulty}, threshold={success_threshold}', flush=True)

    # Load replay buffer if exists
    memory_dir = os.path.join(args.checkpoint_dir, 'memories')
    if os.path.isdir(memory_dir):
        memory_files = sorted(
            [os.path.join(memory_dir, f) for f in os.listdir(memory_dir) if f.endswith('.pt')],
            key=os.path.getmtime, reverse=True
        )
        if memory_files:
            try:
                memory.load(memory_files[0])
                print(f'Loaded replay buffer: {len(memory)} samples', flush=True)
            except Exception as e:
                print(f'Replay buffer corrupted, starting fresh: {e}', flush=True)
    total_timesteps = args.timesteps
    # Write PID file for monitor to track
    pid_path = os.path.join(args.checkpoint_dir, 'training.pid')
    with open(pid_path, 'w') as f:
        f.write(str(os.getpid()))
    print(f'Training for {total_timesteps} timesteps (PID {os.getpid()})...', flush=True)

    obs, _ = env.reset()
    episode_reward = 0.0
    episode_count = episode_count_offset
    if difficulty > 0:
        env.set_difficulty(difficulty)

    # Pre-allocate tensor buffers to avoid per-step allocation overhead
    obs_buf = torch.zeros(1, num_rays + proprio_dim, device=device)
    next_obs_buf = torch.zeros(1, num_rays + proprio_dim, device=device)
    reward_buf = torch.zeros(1, 1, device=device)
    term_buf = torch.zeros(1, 1, device=device)
    trunc_buf = torch.zeros(1, 1, device=device)

    for step in range(total_timesteps):
        try:
            obs_buf.copy_(torch.from_numpy(obs))
            with torch.no_grad():
                action = agent.act(obs_buf, None, timestep=step, timesteps=total_timesteps)[0]

            action_np = action.cpu().numpy().flatten()
            next_obs, reward, done, truncated, info = env.step(action_np)
            episode_reward += reward
        except Exception as e:
            print(f'Error at step {step}: {e}', flush=True)
            import traceback
            traceback.print_exc()
            obs, _ = env.reset()  # Reset env and continue
            episode_reward = 0.0
            continue

        next_obs_buf.copy_(torch.from_numpy(next_obs))
        reward_buf[0, 0] = reward
        term_buf[0, 0] = float(done)
        trunc_buf[0, 0] = float(truncated)

        agent.record_transition(
            observations=obs_buf,
            states=obs_buf,
            actions=action,
            rewards=reward_buf,
            next_observations=next_obs_buf,
            next_states=next_obs_buf,
            terminated=term_buf,
            truncated=trunc_buf,
            infos=info,
            timestep=step, timesteps=total_timesteps,
        )

        if step >= cfg.learning_starts:
            agent.pre_interaction(timestep=step, timesteps=total_timesteps)
            agent.post_interaction(timestep=step, timesteps=total_timesteps)

        if done or truncated:
            # Track success using next_obs (the observation that triggered done)
            pos = next_obs[-6:-4]
            goal = env.goal
            dist_to_goal = np.linalg.norm(pos - goal)
            success = bool(dist_to_goal < 0.3)
            recent_episodes.append(success)
            if len(recent_episodes) > window_size:
                recent_episodes.pop(0)

            obs, _ = env.reset()
            episode_count += 1
            if episode_count % 10 == 0:
                success_rate = sum(recent_episodes) / len(recent_episodes) if recent_episodes else 0
                print(f'Episode {episode_count}, Step {step}, Reward: {episode_reward:.2f}, '
                      f'Success: {success_rate:.1%}, Difficulty: {difficulty:.1f}, '
                      f'Final dist: {dist_to_goal:.3f}, Goal: ({goal[0]:.2f},{goal[1]:.2f}), '
                      f'Pos: ({pos[0]:.2f},{pos[1]:.2f})', flush=True)
            episode_reward = 0.0

            # Curriculum: increase difficulty when success rate > threshold
            if len(recent_episodes) >= window_size:
                success_rate = sum(recent_episodes) / len(recent_episodes)
                if success_rate >= success_threshold and difficulty < 1.0:
                    difficulty = min(1.0, difficulty + difficulty_step)
                    print(f'\n=== CURRICULUM: Difficulty increased to {difficulty:.1f} ===\n')
                    env.set_difficulty(difficulty)
                    recent_episodes.clear()  # Reset tracking for new difficulty
        else:
            obs = next_obs

        if step > 0 and step % 10000 == 0:
            import json
            os.makedirs(args.checkpoint_dir, exist_ok=True)
            try:
                agent.save(checkpoint_path)
            except Exception as e:
                print(f'Checkpoint save failed: {e}', flush=True)

            # Hot-reload auto_tune parameters (only override difficulty if monitor changed it)
            at = load_auto_tune(auto_tune_path)
            if at:
                # Only override difficulty if auto_tune explicitly set it lower (monitor intervention)
                at_diff = at.get('difficulty', difficulty)
                if at_diff < difficulty:
                    difficulty = at_diff
                    env.set_difficulty(difficulty)
                if 'success_threshold' in at:
                    success_threshold = at['success_threshold']
                if 'window_size' in at:
                    new_ws = at['window_size']
                    if new_ws != window_size:
                        window_size = new_ws
                        recent_episodes = recent_episodes[-window_size:]
                # Update reward coefficients
                reward_keys = ['progress_reward', 'vel_reward', 'heading_reward',
                               'collision_penalty', 'arrival_bonus', 'proximity_bonus',
                               'smoothness_penalty', 'time_penalty']
                reward_update = {k: at[k] for k in reward_keys if k in at}
                if reward_update:
                    env.update_reward_coeff(reward_update)
                # Update learning rates (skrl SAC has separate optimizers)
                try:
                    if 'policy_lr' in at:
                        for pg in agent.policy_optimizer.param_groups:
                            pg['lr'] = at['policy_lr']
                    if 'critic_lr' in at:
                        for pg in agent.critic_optimizer.param_groups:
                            pg['lr'] = at['critic_lr']
                    if 'entropy_lr' in at:
                        for pg in agent.log_entropy_optimizer.param_groups:
                            pg['lr'] = at['entropy_lr']
                except AttributeError:
                    pass  # Optimizer names may vary by skrl version
            # Save replay buffer (clean old files first)
            try:
                mem_dir = os.path.join(args.checkpoint_dir, 'memories')
                if os.path.isdir(mem_dir):
                    for f in os.listdir(mem_dir):
                        if f.endswith('.pt'):
                            os.remove(os.path.join(mem_dir, f))
                memory.save(args.checkpoint_dir, format='pt')
            except Exception as e:
                print(f'Memory save failed: {e}', flush=True)
            # Save curriculum state (atomic write)
            tmp_path = state_path + '.tmp'
            with open(tmp_path, 'w') as f:
                json.dump({
                    'difficulty': difficulty,
                    'episode_count': episode_count,
                    'recent_episodes': recent_episodes[-window_size:],
                }, f)
            os.replace(tmp_path, state_path)
            print(f'Checkpoint at step {step}')

    print(f'Training loop ended at step {step}, episode {episode_count}', flush=True)
    import json
    agent.save(checkpoint_path)
    try:
        memory.save(args.checkpoint_dir, format='pt')
    except Exception as e:
        print(f'Memory save failed: {e}', flush=True)
    tmp_path = state_path + '.tmp'
    with open(tmp_path, 'w') as f:
        json.dump({
            'difficulty': difficulty,
            'episode_count': episode_count,
            'recent_episodes': recent_episodes[-window_size:],
        }, f)
    os.replace(tmp_path, state_path)
    print('Training complete!')
    env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=100000)
    parser.add_argument('--num-rays', type=int, default=180)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--log-dir', default='./logs_isaac')
    parser.add_argument('--checkpoint-dir', default='./checkpoints_isaac')
    parser.add_argument('--initial-difficulty', type=float, default=0.0,
                        help='Starting difficulty (0.0=easiest, 1.0=full)')
    args = parser.parse_args()
    train(args)
