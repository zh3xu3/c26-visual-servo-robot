#!/usr/bin/env python3
"""Export final Worker PPO actor to ONNX for RPi deployment.

归一化层嵌入 ONNX，与训练环境 parallel_nav_env._normalize_obs() 完全一致:
  lidar [0:60]      obs / 10.0 * 2.0 - 1.0    → [-1, 1]
  x, y [60:62]      obs / 7.5                  (env_spacing=15.0 → scale=7.5)
  yaw  [62]         obs / pi
  vx, vy [63:65]    obs / 1.5
  wz   [65]         obs / 3.0
  gdx,gdy,gdist [66:69] obs / 7.5
  heading_err [69]  NOT normalized (raw rad)

输入: observation (B, 70) 原始值
输出: action (B, 3) = (vx, vy, omega)，范围 [-1, 1]

用法:
  python export_worker_final.py                # 导出 c26_ppo_final.onnx
  python export_worker_final.py --checkpoint checkpoints_isaac/c26_ppo_curriculum.pt
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


NUM_RAYS = 60
PROPRIO_DIM = 10  # x, y, yaw, vx, vy, wz, gdx, gdy, gdist, heading_err
OBS_DIM = NUM_RAYS + PROPRIO_DIM  # 70

# 与训练 env 一致 (train_ppo.py: env_spacing=15.0, max_range=10.0)
MAX_RANGE = 10.0
POS_SCALE = 7.5   # env_spacing * 0.5 = 15.0 * 0.5
GOAL_SCALE = 7.5  # env_spacing * 0.5
YAW_SCALE = 3.141592653589793
VEL_SCALE = 1.5
ANG_VEL_SCALE = 3.0


class ActorWrapperWithNorm(torch.nn.Module):
    """ONNX wrapper: 归一化 (与训练 env 一致) + 推理一体化。

    输入原始值，内部做归一化后过网络。
    """

    def __init__(self, actor):
        super().__init__()
        self.lidar_enc = actor.lidar_enc
        self.proprio_enc = actor.proprio_enc
        self.shared = actor.shared
        self.mean_layer = actor.mean_layer

    def forward(self, obs):
        # obs: (B, 70) 原始值
        obs_norm = torch.zeros_like(obs)

        # lidar: [0, 10] → [-1, 1]  (env: /max_range * 2 - 1)
        obs_norm[:, :60] = obs[:, :60] / MAX_RANGE * 2.0 - 1.0
        # x, y: / pos_scale (7.5)
        obs_norm[:, 60:62] = obs[:, 60:62] / POS_SCALE
        # yaw: / π
        obs_norm[:, 62] = obs[:, 62] / YAW_SCALE
        # vx, vy: / 1.5
        obs_norm[:, 63:65] = obs[:, 63:65] / VEL_SCALE
        # wz: / 3.0
        obs_norm[:, 65] = obs[:, 65] / ANG_VEL_SCALE
        # gdx, gdy, gdist: / goal_scale (7.5)
        obs_norm[:, 66:69] = obs[:, 66:69] / GOAL_SCALE
        # heading_err: 不归一化 (与训练 env 一致)

        lidar = obs_norm[:, :60]
        proprio = obs_norm[:, 60:]
        l = self.lidar_enc(lidar)
        p = self.proprio_enc(proprio)
        x = torch.cat([l, p], dim=-1)
        x = self.shared(x)
        return torch.tanh(self.mean_layer(x))


def export(checkpoint_path=None, onnx_path=None):
    from models.lidar_nav_models import LidarNavActor
    from gymnasium import spaces

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if checkpoint_path is None:
        checkpoint_path = os.path.join(base_dir, 'checkpoints_isaac', 'c26_ppo_curriculum.pt')
    if onnx_path is None:
        onnx_path = os.path.join(base_dir, 'checkpoints_isaac', 'c26_ppo_final.onnx')

    device = torch.device('cpu')

    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    actor = LidarNavActor(obs_space, act_space, device=device,
                          num_rays=NUM_RAYS, proprio_dim=PROPRIO_DIM)
    actor.to(device)
    actor.eval()

    if not os.path.exists(checkpoint_path):
        print(f'ERROR: checkpoint not found: {checkpoint_path}')
        sys.exit(1)

    print(f'Loading: {checkpoint_path}')
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and 'policy' in ckpt:
        state_dict = ckpt['policy']
    else:
        state_dict = ckpt
    actor.load_state_dict(state_dict, strict=False)
    print('Policy loaded')

    # Wrap with normalization (训练 env 一致)
    wrapper = ActorWrapperWithNorm(actor)
    wrapper.eval()

    # Test
    dummy = torch.randn(1, OBS_DIM)
    with torch.no_grad():
        out = wrapper(dummy)
    print(f'Test: in={dummy.shape} → out={out.shape} = {out.numpy().round(3)}')

    # Export ONNX (dynamo=False → TorchScript 导出, 单文件无外部 .data, 便于 RPi 部署)
    torch.onnx.export(
        wrapper, dummy, onnx_path,
        input_names=['observation'], output_names=['action'],
        dynamic_axes={'observation': {0: 'batch'}, 'action': {0: 'batch'}},
        opset_version=17,
        dynamo=False,
    )
    print(f'\nExported: {onnx_path} ({os.path.getsize(onnx_path)/1024:.0f} KB)')
    print(f'   Input:  observation [{OBS_DIM}] = lidar [{NUM_RAYS}] + proprio [{PROPRIO_DIM}]')
    print(f'   Output: action [3] = (vx, vy, omega)')
    print(f'   Normalization: lidar /10*2-1, pos/goal /7.5, yaw /pi, vel /1.5, wz /3.0, heading raw')
    print(f'   (与 parallel_nav_env._normalize_obs 完全一致)')

    # Verify ONNX output matches PyTorch
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        ins = sess.get_inputs()
        print(f'   ONNX input: {[(i.name, i.shape) for i in ins]}, output: {[o.name for o in sess.get_outputs()]}')
        onnx_out = sess.run(None, {'observation': dummy.numpy()})[0]
        diff = abs(out.numpy() - onnx_out).max()
        ok = diff < 1e-4
        print(f'   ONNX verification: max_diff={diff:.6f} {"PASS" if ok else "FAIL"}')
        if not ok:
            sys.exit(1)
    except ImportError:
        print('   ONNX verification skipped (onnxruntime not installed)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--onnx-path', type=str, default=None)
    args = parser.parse_args()
    export(args.checkpoint, args.onnx_path)
