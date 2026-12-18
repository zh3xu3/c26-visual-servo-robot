#!/usr/bin/env python3
"""Debug WorkerWrapper: check if JIT trace causes issues."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def debug():
    from models.lidar_nav_models import LidarNavActor
    from env.hierarchical_nav_env import WorkerWrapper
    from gymnasium import spaces

    num_rays = 60
    proprio_dim = 9
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    # Load Worker
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker_ckpt = os.path.join(base_dir, 'checkpoints_isaac', 'c26_ppo_curriculum.pt')

    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(69,), dtype=np.float32)
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
    worker_model = LidarNavActor(obs_space, act_space, device=device,
                                 num_rays=num_rays, proprio_dim=proprio_dim)

    ckpt = torch.load(worker_ckpt, map_location=device)
    if isinstance(ckpt, dict) and 'policy' in ckpt:
        worker_model.load_state_dict(ckpt['policy'])
    else:
        worker_model.load_state_dict(ckpt)
    worker_model.to(device)
    worker_model.eval()

    # Create WorkerWrapper
    wrapper = WorkerWrapper(worker_model).to(device)
    wrapper.eval()

    # Create JIT trace
    dummy_obs = torch.zeros(1, 69, device=device)
    jit_worker = torch.jit.trace(wrapper, dummy_obs)
    jit_worker = torch.jit.optimize_for_inference(jit_worker)

    # Test inputs
    batch_size = 8
    obs1 = torch.zeros(batch_size, 69, device=device)
    obs2 = torch.randn(batch_size, 69, device=device)
    obs3 = torch.ones(batch_size, 69, device=device) * 0.02  # typical goal signal

    print(f'\n{"="*60}', flush=True)
    print(f'Test 1: Direct model (eval mode)', flush=True)
    print(f'{"="*60}', flush=True)

    with torch.no_grad():
        action1, _ = worker_model({'observations': obs1, 'states': obs1})
        action2, _ = worker_model({'observations': obs2, 'states': obs2})
        action3, _ = worker_model({'observations': obs3, 'states': obs3})

    print(f'Input=zeros:  action_mean={action1.mean(dim=0).cpu().numpy()}', flush=True)
    print(f'Input=random: action_mean={action2.mean(dim=0).cpu().numpy()}', flush=True)
    print(f'Input=0.02:   action_mean={action3.mean(dim=0).cpu().numpy()}', flush=True)

    print(f'\n{"="*60}', flush=True)
    print(f'Test 2: WorkerWrapper (eval mode)', flush=True)
    print(f'{"="*60}', flush=True)

    with torch.no_grad():
        wrapper_action1 = wrapper(obs1)
        wrapper_action2 = wrapper(obs2)
        wrapper_action3 = wrapper(obs3)

    print(f'Input=zeros:  action_mean={wrapper_action1.mean(dim=0).cpu().numpy()}', flush=True)
    print(f'Input=random: action_mean={wrapper_action2.mean(dim=0).cpu().numpy()}', flush=True)
    print(f'Input=0.02:   action_mean={wrapper_action3.mean(dim=0).cpu().numpy()}', flush=True)

    print(f'\n{"="*60}', flush=True)
    print(f'Test 3: JIT Worker', flush=True)
    print(f'{"="*60}', flush=True)

    with torch.no_grad():
        jit_action1 = jit_worker(obs1)
        jit_action2 = jit_worker(obs2)
        jit_action3 = jit_worker(obs3)

    print(f'Input=zeros:  action_mean={jit_action1.mean(dim=0).cpu().numpy()}', flush=True)
    print(f'Input=random: action_mean={jit_action2.mean(dim=0).cpu().numpy()}', flush=True)
    print(f'Input=0.02:   action_mean={jit_action3.mean(dim=0).cpu().numpy()}', flush=True)

    # Check consistency
    print(f'\n{"="*60}', flush=True)
    print(f'Consistency Check', flush=True)
    print(f'{"="*60}', flush=True)

    diff1 = torch.abs(action1 - wrapper_action1).mean().item()
    diff2 = torch.abs(wrapper_action1 - jit_action1).mean().item()
    print(f'Model vs Wrapper diff: {diff1:.6f}', flush=True)
    print(f'Wrapper vs JIT diff:   {diff2:.6f}', flush=True)

    # Test with real observation-like input
    print(f'\n{"="*60}', flush=True)
    print(f'Test 4: Realistic observation', flush=True)
    print(f'{"="*60}', flush=True)

    # Simulate realistic observation
    obs_real = torch.zeros(batch_size, 69, device=device)
    obs_real[:, :60] = 1.0  # lidar at max range (10m)
    obs_real[:, 60:62] = 0.0  # position at origin
    obs_real[:, 62] = 0.0  # yaw
    obs_real[:, 63:65] = 0.0  # velocity
    obs_real[:, 65] = 0.0  # angular velocity
    obs_real[:, 66] = 0.02  # goal dx (0.2m / 10)
    obs_real[:, 67] = 0.0   # goal dy
    obs_real[:, 68] = 0.02  # goal dist (0.2m / 10)

    with torch.no_grad():
        real_action_model = worker_model({'observations': obs_real, 'states': obs_real})[0]
        real_action_wrapper = wrapper(obs_real)
        real_action_jit = jit_worker(obs_real)

    print(f'Model:   action_mean={real_action_model.mean(dim=0).cpu().numpy()}', flush=True)
    print(f'Wrapper: action_mean={real_action_wrapper.mean(dim=0).cpu().numpy()}', flush=True)
    print(f'JIT:     action_mean={real_action_jit.mean(dim=0).cpu().numpy()}', flush=True)

    print('\nDone.', flush=True)


if __name__ == '__main__':
    debug()
