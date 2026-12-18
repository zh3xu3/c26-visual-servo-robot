#!/usr/bin/env python3
"""C26 联合仿真: 导航 + 抓取

加载导航模型和抓取模型, 在 Isaac Sim 中执行端到端任务:
1. 导航到物体附近 (nav model)
2. 抓取并搬运物体 (grasp model)

用法:
    python sim_nav_grasp.py
    python sim_nav_grasp.py --obj-pos 2.0 1.0 0.05 --target-pos 2.5 1.5 0.05
    python sim_nav_grasp.py --episodes 10
"""
import os
import sys
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def load_nav_model(model_path, device):
    """加载导航模型 (skrl 格式)"""
    checkpoint = torch.load(model_path, map_location=device)

    from gymnasium import spaces
    from c26_isaac.models.lidar_nav_models import LidarNavActor

    # 创建与训练一致的 space 对象
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(70,), dtype=np.float32)
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    actor = LidarNavActor(
        obs_space, act_space, device=device,
        num_rays=60, proprio_dim=10
    ).to(device)

    if 'policy' in checkpoint:
        actor.load_state_dict(checkpoint['policy'])
    elif 'state_dict' in checkpoint:
        actor.load_state_dict(checkpoint['state_dict'])
    else:
        actor.load_state_dict(checkpoint)

    actor.eval()
    return actor


def load_grasp_model(model_path, device):
    """加载抓取模型 (JIT 格式)"""
    model = torch.jit.load(model_path, map_location=device)
    model.eval()
    return model


def run_episode(env, nav_actor, grasp_actor, device, verbose=True):
    """运行一个完整的导航+抓取episode"""
    import torch.nn.functional as F

    stats = {
        'nav_steps': 0,
        'grasp_steps': 0,
        'nav_success': False,
        'grasp_success': False,
        'total_steps': 0,
    }

    # ===== Phase 1: Navigation =====
    if verbose:
        print("\n" + "="*50)
        print("Phase 1: Navigation")
        print("="*50)

    obs = env.reset()
    nav_done = False

    while not nav_done:
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            # skrl GaussianMixin: compute() returns (mean, info_dict)
            mean, _ = nav_actor.compute({"observations": obs_tensor}, role="policy")
            action = torch.tanh(mean).cpu().numpy()[0]
            action = np.clip(action, -1.0, 1.0)

        obs, nav_done, info = env.step(action, mode='nav')
        stats['nav_steps'] += 1

        if verbose and stats['nav_steps'] % 20 == 0:
            print(f"  Step {stats['nav_steps']}: dist_to_obj={info.get('dist_to_obj', 0):.3f}m")

    stats['nav_success'] = info.get('switch_to_grasp', False)

    if not stats['nav_success']:
        if verbose:
            print(f"[FAIL] Navigation failed: {info}")
        stats['total_steps'] = stats['nav_steps']
        return stats

    # ===== Phase 2: Grasp =====
    if verbose:
        print("\n" + "="*50)
        print("Phase 2: Grasp")
        print("="*50)

    grasp_done = False

    while not grasp_done:
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            action = grasp_actor(obs_tensor).cpu().numpy()[0]
            action = np.clip(action, -1.0, 1.0)

        obs, grasp_done, info = env.step(action, mode='grasp')
        stats['grasp_steps'] += 1

        if verbose and stats['grasp_steps'] % 20 == 0:
            ee = info.get('ee_pos', np.zeros(3))
            print(f"  Step {stats['grasp_steps']}: EE={ee}, "
                  f"dist_obj={info.get('dist_to_obj', 0):.3f}, "
                  f"dist_target={info.get('dist_to_target', 0):.3f}, "
                  f"gripped={info.get('obj_gripped', False)}")

    stats['grasp_success'] = info.get('success', False)
    stats['total_steps'] = stats['nav_steps'] + stats['grasp_steps']

    if verbose:
        print(f"\n{'='*50}")
        print(f"Result: {'SUCCESS' if stats['grasp_success'] else 'FAILED'}")
        print(f"  Nav: {stats['nav_steps']} steps, {'OK' if stats['nav_success'] else 'FAIL'}")
        print(f"  Grasp: {stats['grasp_steps']} steps, {'OK' if stats['grasp_success'] else 'FAIL'}")
        print(f"  Total: {stats['total_steps']} steps")
        print(f"{'='*50}")

    return stats


def main():
    parser = argparse.ArgumentParser(description='C26 Nav+Grasp Simulation')
    parser.add_argument('--nav-model', default='./checkpoints_isaac/e2e_curriculum.pt')
    parser.add_argument('--grasp-model', default='./checkpoints_isaac/grasp_actor_best.pt')
    parser.add_argument('--obj-pos', type=float, nargs=3, default=[2.0, 0.0, 0.05])
    parser.add_argument('--target-pos', type=float, nargs=3, default=[2.2, 0.2, 0.05])
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--headless', action='store_true', default=True)
    parser.add_argument('--no-headless', dest='headless', action='store_false')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 加载模型
    print(f"Loading nav model: {args.nav_model}")
    nav_actor = load_nav_model(args.nav_model, device)
    print(f"Loading grasp model: {args.grasp_model}")
    grasp_actor = load_grasp_model(args.grasp_model, device)

    # 创建环境
    from c26_isaac.env.combined_nav_grasp_env import CombinedNavGraspEnv
    env = CombinedNavGraspEnv(headless=args.headless)
    env.set_scene(
        obj_pos=args.obj_pos,
        target_pos=args.target_pos,
    )

    # 运行
    all_stats = []
    for ep in range(args.episodes):
        print(f"\n{'#'*60}")
        print(f"Episode {ep+1}/{args.episodes}")
        print(f"{'#'*60}")

        # 随机化物体位置 (可选)
        if args.episodes > 1:
            angle = np.random.uniform(0, 2 * np.pi)
            r = np.random.uniform(1.5, 3.0)
            obj_pos = [r * np.cos(angle), r * np.sin(angle), 0.05]
            target_pos = [r * np.cos(angle) + 0.5, r * np.sin(angle) + 0.5, 0.05]
            env.set_scene(obj_pos=obj_pos, target_pos=target_pos)

        stats = run_episode(env, nav_actor, grasp_actor, device, verbose=True)
        all_stats.append(stats)

    # 汇总
    if args.episodes > 1:
        nav_ok = sum(1 for s in all_stats if s['nav_success'])
        grasp_ok = sum(1 for s in all_stats if s['grasp_success'])
        print(f"\n{'='*60}")
        print(f"Summary over {args.episodes} episodes:")
        print(f"  Nav success: {nav_ok}/{args.episodes} ({100*nav_ok/args.episodes:.1f}%)")
        print(f"  Grasp success: {grasp_ok}/{args.episodes} ({100*grasp_ok/args.episodes:.1f}%)")
        print(f"  Avg nav steps: {np.mean([s['nav_steps'] for s in all_stats]):.1f}")
        print(f"  Avg grasp steps: {np.mean([s['grasp_steps'] for s in all_stats]):.1f}")
        print(f"{'='*60}")

    env.close()


if __name__ == '__main__':
    main()
