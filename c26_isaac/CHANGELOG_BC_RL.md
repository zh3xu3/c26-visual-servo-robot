# BC + RL 方案改动记录

**日期**: 2026-05-31

## 问题诊断

Stage 4 (0.3-0.4m) 卡在 ~50% success，根本原因：
1. 速度缩放 0.0000000008 m/s — 机器人几乎不动
2. 奖励系数 10^17 量级，critic clamp [-500,500] — 信号被截断
3. 探索不足 — agent 学不到因果关系

## 改动文件

### 1. `env/parallel_nav_env.py`

**速度缩放** (line 379):
```python
# 原: vx, vy, omega = a[0] * 0.0000000008, a[1] * 0.0000000008, a[2] * 0.000000004
# 改: vx, vy, omega = a[0] * 0.3, a[1] * 0.3, a[2] * 1.5
```

**奖励系数** (line 112-122):
```python
# 原: progress_reward=2e17, vel_reward=5e15, ...
# 改: progress_reward=5.0, vel_reward=1.0, ...
```

**超时惩罚** (line 299):
```python
# 原: rewards[i] -= 10.0 * dist
# 改: rewards[i] -= 2.0 * dist
```

### 2. `models/lidar_nav_models.py`

**Critic clamp** (line 103):
```python
# 原: return torch.clamp(self.net(x), -500.0, 500.0), {}
# 改: return torch.clamp(self.net(x), -50.0, 50.0), {}
```

### 3. `scripts/train_bc_pretrain.py` (新建)

BC 预训练脚本：
- 合成 5000 条 demo (纯 CPU, 不需要 Isaac Sim)
- 规则控制器: 朝 goal 走 + 避障
- MSE loss 训练 actor
- 输出: `checkpoints_isaac/c26_bc_pretrain.pt`

### 4. `scripts/train_bc_sac.py` (新建)

BC→SAC 训练脚本：
- 加载 BC checkpoint 作为 actor 初始化
- actor lr: 1e-5 (原 1e-4, 保护 BC 知识)
- random_timesteps: 500 (原 2000, BC 已提供初始策略)
- 输出: `checkpoints_isaac/c26_bc_sac.pt`

## 运行流程

```bash
# Step 1: BC 预训练 (纯 CPU, ~1分钟)
python scripts/train_bc_pretrain.py

# Step 2: BC→SAC 训练 (需要 Isaac Sim)
python scripts/train_bc_sac.py
```

## 预期效果

- Stage 1-3: BC 预热后快速通过
- Stage 4: 突破 50% → 70%+
- Stage 5+: 有机会继续推进
