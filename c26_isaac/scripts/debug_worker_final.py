#!/usr/bin/env python3
"""Final Worker debug: use proper WorkerWrapper."""
import os, sys, math, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def debug():
    from models.lidar_nav_models import LidarNavActor
    from env.parallel_nav_env import ParallelNavEnv
    from env.hierarchical_nav_env import WorkerWrapper
    from gymnasium import spaces

    num_envs = 8
    num_rays = 60
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    raw_env = ParallelNavEnv(
        num_envs=num_envs, num_rays=num_rays, max_range=10.0,
        dt=0.05, max_steps=100, goal_range=0.5,
        difficulty=0.0, env_spacing=15.0, headless=True,
    )

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker_ckpt = os.path.join(base_dir, 'checkpoints_isaac', 'c26_ppo_curriculum.pt')

    obs_space = raw_env.single_observation_space
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
    worker_model = LidarNavActor(obs_space, act_space, device=device,
                                 num_rays=num_rays, proprio_dim=9)
    ckpt = torch.load(worker_ckpt, map_location=device)
    if isinstance(ckpt, dict) and 'policy' in ckpt:
        worker_model.load_state_dict(ckpt['policy'])
    else:
        worker_model.load_state_dict(ckpt)
    worker_model.to(device)
    worker_model.eval()

    # Use WorkerWrapper like HierarchicalNavEnv does
    wrapper = WorkerWrapper(worker_model).to(device)
    wrapper.eval()

    # JIT trace
    dummy_obs = torch.zeros(1, 69, device=device)
    jit_worker = torch.jit.trace(wrapper, dummy_obs)
    jit_worker = torch.jit.optimize_for_inference(jit_worker)

    original_reset = raw_env._reset_env

    print(f'\n{"="*80}', flush=True)
    print(f'Worker Debug with Proper Wrapper', flush=True)
    print(f'{"="*80}', flush=True)

    for target_dist in [0.10, 0.15, 0.20, 0.25, 0.30]:
        def make_reset(dist):
            def patched_reset(env_idx):
                original_reset(env_idx)
                ox, oy = raw_env.env_origins[env_idx]
                angle = raw_env._rng.uniform(0, 2 * math.pi)
                raw_env.goals[env_idx] = torch.tensor([
                    ox + dist * math.cos(angle),
                    oy + dist * math.sin(angle)
                ])
                goal_rel = raw_env.goals[env_idx] - raw_env._env_origins_t[env_idx]
                raw_env.prev_dists[env_idx] = torch.norm(torch.tensor([0.0, 0.0]) - goal_rel)
            return patched_reset

        raw_env._reset_env = make_reset(target_dist)
        obs, _ = raw_env.reset()

        # Run 20 steps
        actions_list = []
        dists_list = []

        for step in range(20):
            obs_tensor = obs.to(device)

            # Use JIT worker (like HierarchicalNavEnv)
            with torch.no_grad():
                action = jit_worker(obs_tensor)

            actions_list.append(action.cpu().numpy())
            dists_list.append(np.linalg.norm(
                obs[:, num_rays:num_rays+2].numpy() -
                (raw_env.goals.numpy() - raw_env._env_origins_t.numpy()),
                axis=1
            ).mean())

            # Step
            obs, reward, term, trunc, info = raw_env.step(action.cpu().numpy())

        actions_arr = np.array(actions_list)
        print(f'\nTarget: {target_dist:.2f}m', flush=True)
        print(f'  Action mean: [{actions_arr[:, :, 0].mean():.4f}, {actions_arr[:, :, 1].mean():.4f}, {actions_arr[:, :, 2].mean():.4f}]', flush=True)
        print(f'  Action std:  [{actions_arr[:, :, 0].std():.4f}, {actions_arr[:, :, 1].std():.4f}, {actions_arr[:, :, 2].std():.4f}]', flush=True)
        print(f'  Init dist: {dists_list[0]:.3f}m, Final dist: {dists_list[-1]:.3f}m', flush=True)
        print(f'  Movement: {dists_list[0] - dists_list[-1]:.4f}m', flush=True)

    raw_env.close()
    print('\nDone.', flush=True)

if __name__ == '__main__':
    debug()
