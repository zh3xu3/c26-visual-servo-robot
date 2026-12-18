#!/usr/bin/env python3
"""Export ManagerActorGRU to ONNX with baked-in normalization + external GRU state.

Input:  obs (78), hidden_in (1, 128)
Output: action (2), hidden_out (1, 128)

Manager obs layout:
  [0:60]  lidar — env normalized to [-1,1] (raw 0-10m / 10 * 2 - 1)
  [60:66] proprio (x,y,yaw,vx,vy,wz) — env normalized (pos /5.0, yaw /pi, vel /1.5, wz /3.0)
  [66:78] goal_info (12 dims): gdx,gdy,gdist (env norm /5.0), heading_err (raw),
          goal_dist_norm, goal_dir_x,goal_dir_y,
          subgoal_dist_norm, subgoal_dir_x,subgoal_dir_y, waypoint_x,waypoint_y

For RPi deployment, obs must be built with the same normalization.
"""
import os, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NUM_RAYS = 60
PROPRIO_DIM = 6
GOAL_DIM = 12
OBS_DIM = NUM_RAYS + PROPRIO_DIM + GOAL_DIM  # 78
GRU_HIDDEN = 128


class ManagerOnnxWrapper(nn.Module):
    """ONNX wrapper: env-level normalization + encoders + GRU + attention + policy head.

    Inputs expects RAW sensor values matching env normalization:
       [0:60]   lidar — raw 0-10m
       [60:62]  x, y — raw meters (relative to origin)
       [62]     yaw — raw radians
       [63:65]  vx, vy — raw m/s
       [65]     wz — raw rad/s
       [66:68]  gdx, gdy, gdist — raw goal relative meters
       [69]     heading_err — raw radians (NOT normalized, pass through)
       [70]     goal_dist_norm — raw / 10.0
       [71:73]  goal_dir — unit vector
       [73]     subgoal_dist_norm — raw / 10.0
       [74:76]  subgoal_dir — unit vector
       [76:78]  waypoint — raw dx,dy / 5.0

    Inputs:
        obs: (B, 78) raw observation values
        hidden_in: (1, B, 128) previous GRU hidden state (zeros for first call)

    Outputs:
        action: (B, 2) subgoal delta in [-1, 1]
        hidden_out: (1, B, 128) updated GRU hidden state
    """
    def __init__(self, actor):
        super().__init__()
        self.lidar_enc = actor.lidar_enc
        self.goal_enc = actor.goal_enc
        self.proprio_enc = actor.proprio_enc
        self.gru = actor.gru
        self.attention = actor.attention
        self.attention_norm = actor.attention_norm
        self.policy_head = actor.policy_head
        self.num_rays = actor.num_rays
        self.proprio_dim = actor.proprio_dim

    def forward(self, obs, hidden_in):
        # Env-level normalization (matches parallel_nav_env._normalize_obs)
        n = torch.zeros_like(obs)
        n[:, :60] = obs[:, :60] / 10.0 * 2.0 - 1.0  # lidar: [0,10] → [-1,1]
        n[:, 60:62] = obs[:, 60:62] / 5.0            # pos: meters / 5.0
        n[:, 62] = obs[:, 62] / 3.14159265           # yaw: rad / pi
        n[:, 63:65] = obs[:, 63:65] / 1.5            # vel: m/s / 1.5
        n[:, 65] = obs[:, 65] / 3.0                  # ang_vel: rad/s / 3.0
        n[:, 66:69] = obs[:, 66:69] / 5.0            # goal: meters / 5.0
        n[:, 69] = obs[:, 69]                        # heading_err: PASS THROUGH (not normalized by env)
        n[:, 70:] = obs[:, 70:]                      # appended fields: already normalized

        lidar = n[:, :self.num_rays]                                          # (B, 60) [-1,1]
        proprio = n[:, self.num_rays:self.num_rays + self.proprio_dim]        # (B, 6)
        goal_info = n[:, self.num_rays + self.proprio_dim:]                   # (B, 12)

        l = self.lidar_enc(lidar)       # (B, 128)
        g = self.goal_enc(goal_info)    # (B, 64)
        p = self.proprio_enc(proprio)   # (B, 64)

        x = torch.cat([l, g, p], dim=-1).unsqueeze(1)  # (B, 1, 256)

        gru_out, hidden_out = self.gru(x, hidden_in)   # (B, 1, 128), (1, B, 128)

        attn_out, _ = self.attention(gru_out, gru_out, gru_out)
        h = self.attention_norm(gru_out + attn_out)
        h = h.squeeze(1)  # (B, 128)

        mean = torch.tanh(self.policy_head(h))  # (B, 2)
        return mean, hidden_out


def export():
    from models.lidar_nav_models import ManagerActorGRU
    from gymnasium import spaces

    device = torch.device('cpu')

    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    actor = ManagerActorGRU(obs_space, act_space, device=device,
                            num_rays=NUM_RAYS, proprio_dim=PROPRIO_DIM,
                            goal_dim=GOAL_DIM, gru_hidden=GRU_HIDDEN)
    actor.to(device)
    actor.eval()

    ckpt_path = 'checkpoints_isaac/manager_ppo_curriculum.pt'
    print(f'Loading: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    actor.load_state_dict(ckpt['policy'], strict=False)
    print('Policy loaded')

    wrapper = ManagerOnnxWrapper(actor)
    wrapper.eval()

    dummy_obs = torch.randn(1, OBS_DIM)
    dummy_hidden = torch.zeros(1, 1, GRU_HIDDEN)

    with torch.no_grad():
        out_action, out_hidden = wrapper(dummy_obs, dummy_hidden)
    print(f'Test: obs={dummy_obs.shape} hidden_in={dummy_hidden.shape}')
    print(f'  → action={out_action.shape} = {out_action.numpy().round(4)}')
    print(f'  → hidden_out={out_hidden.shape}')

    onnx_path = 'checkpoints_isaac/manager_ppo_actor.onnx'
    torch.onnx.export(
        wrapper, (dummy_obs, dummy_hidden), onnx_path,
        input_names=['obs', 'hidden_in'],
        output_names=['action', 'hidden_out'],
        dynamic_axes={
            'obs': {0: 'batch'},
            'hidden_in': {1: 'batch'},
            'action': {0: 'batch'},
            'hidden_out': {1: 'batch'},
        },
        opset_version=17,
        dynamo=False,  # 单文件导出, 无外部 .data, 便于 RPi 部署
    )
    size_kb = os.path.getsize(onnx_path) / 1024
    print(f'\nExported: {onnx_path} ({size_kb:.0f} KB)')
    print(f'  Input:  obs [{OBS_DIM}], hidden_in [{1},batch,{GRU_HIDDEN}]')
    print(f'  Output: action [2], hidden_out [{1},batch,{GRU_HIDDEN}]')
    print(f'  GRU state must be managed externally by caller')

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path)
        onnx_out, onnx_hidden = sess.run(None, {
            'obs': dummy_obs.numpy(),
            'hidden_in': dummy_hidden.numpy(),
        })
        diff = abs(out_action.numpy() - onnx_out).max()
        print(f'  ONNX verification: action_diff={diff:.6f} {"PASS" if diff < 1e-4 else "FAIL"}')
    except ImportError:
        print('  ONNX verification skipped')


if __name__ == '__main__':
    export()
    print('\nDone.')
