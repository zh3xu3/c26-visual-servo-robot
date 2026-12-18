# C26 层次化策略（Hierarchical Policy）详细方案

## 项目状态
- 当前模型：`D:/c26_isaac/checkpoints_isaac/c26_ppo_final.onnx` (保持不变)
- 训练脚本：`D:/c26_isaac/c26_isaac/scripts/train_ppo.py` (保持不变)
- 新增内容：独立的层次化策略模块，不影响现有代码

---

## 一、核心思路

将导航任务分解为两个独立的子问题：
- **高层策略（Manager）**：决定"去哪里"，输出子目标点
- **低层策略（Worker）**：决定"怎么去"，执行局部避障

### 优势
1. 高层只需要关注长期规划，不需要处理细节
2. 低层只需要关注局部避障，不需要理解全局目标
3. 两个策略可以独立训练，降低学习难度
4. 从根本上解决长距离导航问题

---

## 二、详细网络架构

### 文件位置
```
D:/c26_isaac/c26_isaac/models/hierarchical_models.py
```

### 网络结构

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class HierarchicalPolicy(nn.Module):
    def __init__(self, num_rays=60, proprio_dim=9, action_dim=3):
        super().__init__()
        
        # ===== 高层策略（Manager）=====
        # 输入：全局状态（LiDAR + 本体感知 + 最终目标）
        # 输出：子目标坐标（相对于当前位置的偏移）
        
        # LiDAR编码器（用于理解环境布局）
        self.high_lidar_enc = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 64)
        )
        
        # 本体感知编码器
        self.high_proprio_enc = nn.Sequential(
            nn.Linear(proprio_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        
        # 目标编码器（最终目标位置）
        self.high_goal_enc = nn.Sequential(
            nn.Linear(2, 32),  # 目标坐标 (x, y)
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        
        # 子目标生成网络
        self.high_policy = nn.Sequential(
            nn.Linear(64 + 32 + 32, 256),  # lidar + proprio + goal
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),  # 输出子目标 (dx, dy)
            nn.Tanh()  # 限制范围在 [-1, 1]
        )
        
        # 子目标范围缩放因子（米）
        self.subgoal_scale = 0.4  # 子目标最大距离 0.4m
        
        # ===== 低层策略（Worker）=====
        # 输入：局部状态（LiDAR + 本体感知 + 子目标）
        # 输出：动作（速度指令）
        
        # LiDAR编码器（用于局部避障）
        self.low_lidar_enc = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 128)
        )
        
        # 本体感知编码器
        self.low_proprio_enc = nn.Sequential(
            nn.Linear(proprio_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )
        
        # 子目标编码器
        self.low_goal_enc = nn.Sequential(
            nn.Linear(2, 32),  # 子目标坐标
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        
        # 动作生成网络
        self.low_policy = nn.Sequential(
            nn.Linear(128 + 64 + 32, 512),  # lidar + proprio + subgoal
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Tanh()  # 动作范围 [-1, 1]
        )
        
    def forward(self, obs, goal, mode='full'):
        """
        Args:
            obs: 观测向量 [batch, num_rays + proprio_dim]
            goal: 最终目标坐标 [batch, 2]
            mode: 'high' 只输出子目标, 'low' 只输出动作, 'full' 输出两者
        """
        # 分离观测
        lidar = obs[:, :60]  # LiDAR数据
        proprio = obs[:, 60:]  # 本体感知
        
        if mode in ['high', 'full']:
            # 高层生成子目标
            high_lidar = self.high_lidar_enc(lidar.unsqueeze(1))
            high_proprio = self.high_proprio_enc(proprio)
            high_goal = self.high_goal_enc(goal)
            
            high_feat = torch.cat([high_lidar, high_proprio, high_goal], dim=-1)
            subgoal_delta = self.high_policy(high_feat)
            
            # 缩放子目标范围
            subgoal = subgoal_delta * self.subgoal_scale
            
            # 子目标是相对于当前位置的偏移，转换为绝对坐标
            # 需要从 proprio 中提取当前位置
            current_pos = proprio[:, :2]  # 假设前两维是 x, y
            subgoal_abs = current_pos + subgoal
        
        if mode in ['low', 'full']:
            # 低层执行动作
            if mode == 'low':
                # 如果只调用低层，需要外部提供子目标
                subgoal_abs = goal  # 此时 goal 参数作为子目标
            
            low_lidar = self.low_lidar_enc(lidar.unsqueeze(1))
            low_proprio = self.low_proprio_enc(proprio)
            low_goal = self.low_goal_enc(subgoal_abs - current_pos)  # 相对坐标
            
            low_feat = torch.cat([low_lidar, low_proprio, low_goal], dim=-1)
            action = self.low_policy(low_feat)
        
        if mode == 'high':
            return subgoal_abs
        elif mode == 'low':
            return action
        else:
            return action, subgoal_abs
```

---

## 三、训练流程

### 阶段1：训练低层策略（Worker）

**目标**：学会到达给定的子目标，同时避障

**训练时间**：约 2-3 小时

```python
def train_low_level_policy():
    """
    训练低层策略：给定子目标，学会到达并避障
    """
    # 配置
    num_envs = 8
    num_episodes = 50000
    max_steps = 100  # 低层只需要短期执行
    
    # 随机生成子目标
    def sample_subgoal(current_pos):
        """在当前位置附近随机生成子目标"""
        angle = np.random.uniform(0, 2 * np.pi)
        dist = np.random.uniform(0.1, 0.4)  # 0.1-0.4m
        dx = dist * np.cos(angle)
        dy = dist * np.sin(angle)
        return current_pos + np.array([dx, dy])
    
    # 奖励函数
    def compute_low_reward(state, action, next_state, subgoal):
        # 1. 距离奖励（主要）
        dist_to_subgoal = distance(next_state[:2], subgoal)
        dist_reward = -dist_to_subgoal * 10  # 距离越近奖励越高
        
        # 2. 到达奖励
        if dist_to_subgoal < 0.1:  # 10cm 内算到达
            arrive_reward = 50
        else:
            arrive_reward = 0
        
        # 3. 碰撞惩罚
        if check_collision(next_state):
            collision_penalty = -100
        else:
            collision_penalty = 0
        
        # 4. 动作平滑性
        smooth_penalty = -0.1 * np.sum(action ** 2)
        
        # 5. 朝向奖励
        direction_to_goal = normalize(subgoal - state[:2])
        heading = state[2]  # 当前朝向
        heading_reward = np.cos(angle_diff(heading, direction_to_goal)) * 2
        
        total_reward = (
            dist_reward +
            arrive_reward +
            collision_penalty +
            smooth_penalty +
            heading_reward
        )
        
        return total_reward
    
    # 训练循环
    for episode in range(num_episodes):
        # 重置环境
        state = env.reset()
        
        # 随机生成子目标
        subgoal = sample_subgoal(state[:2])
        
        for step in range(max_steps):
            # 低层策略生成动作
            action = low_policy(state, subgoal)
            
            # 执行动作
            next_state, reward, done = env.step(action)
            
            # 计算奖励
            reward = compute_low_reward(state, action, next_state, subgoal)
            
            # 存储经验
            memory.store(state, action, reward, next_state, done)
            
            # 更新策略
            if len(memory) > batch_size:
                low_policy.update(memory.sample(batch_size))
            
            state = next_state
            
            if done or distance(state[:2], subgoal) < 0.1:
                break
        
        # 日志
        if episode % 1000 == 0:
            success_rate = evaluate_low_policy()
            print(f"Episode {episode}, Success Rate: {success_rate:.2%}")
```

### 阶段2：训练高层策略（Manager）

**目标**：学会生成有效的子目标序列，引导机器人到达最终目标

**训练时间**：约 3-4 小时

```python
def train_high_level_policy():
    """
    训练高层策略：学会生成子目标序列
    """
    # 配置
    num_envs = 8
    num_episodes = 30000
    max_steps = 300  # 高层需要长期规划
    max_subgoals = 10  # 最多生成 10 个子目标
    
    # 奖励函数
    def compute_high_reward(subgoals, reached_final_goal, total_steps):
        """
        高层奖励：稀疏奖励，主要看是否到达最终目标
        """
        # 1. 到达最终目标（主要奖励）
        if reached_final_goal:
            goal_reward = 100
        else:
            goal_reward = 0
        
        # 2. 距离奖励（辅助）
        final_dist = distance(current_pos, final_goal)
        dist_reward = -final_dist * 5
        
        # 3. 子目标数量惩罚（鼓励高效路径）
        num_subgoals = len(subgoals)
        efficiency_penalty = -num_subgoals * 2
        
        # 4. 时间惩罚
        time_penalty = -total_steps * 0.1
        
        total_reward = (
            goal_reward +
            dist_reward +
            efficiency_penalty +
            time_penalty
        )
        
        return total_reward
    
    # 训练循环
    for episode in range(num_episodes):
        # 重置环境
        state = env.reset()
        final_goal = env.goal  # 最终目标
        
        subgoals = []
        total_reward = 0
        
        for step in range(max_steps):
            # 高层生成子目标
            subgoal = high_policy(state, final_goal)
            subgoals.append(subgoal)
            
            # 执行低层策略到达子目标
            for low_step in range(50):  # 每个子目标最多 50 步
                action = low_policy(state, subgoal)
                state, reward, done = env.step(action)
                
                # 检查是否到达子目标
                if distance(state[:2], subgoal) < 0.1:
                    break
                
                # 检查是否到达最终目标
                if distance(state[:2], final_goal) < 0.3:
                    break
                
                if done:
                    break
            
            # 检查是否到达最终目标
            if distance(state[:2], final_goal) < 0.3:
                reached_final_goal = True
                break
            
            if done:
                reached_final_goal = False
                break
        
        # 计算高层奖励
        reward = compute_high_reward(subgoals, reached_final_goal, step)
        
        # 存储经验
        high_memory.store(state, subgoal, reward, next_state, done)
        
        # 更新高层策略
        if len(high_memory) > batch_size:
            high_policy.update(high_memory.sample(batch_size))
        
        # 日志
        if episode % 1000 == 0:
            success_rate = evaluate_high_policy()
            print(f"Episode {episode}, Success Rate: {success_rate:.2%}")
```

---

## 四、时间成本估算

| 阶段 | 任务 | 预计时间 | 说明 |
|------|------|----------|------|
| **1. 环境改造** | 修改环境支持层次化 | 2-3 小时 | 添加子目标接口 |
| **2. 网络实现** | 实现层次化网络 | 2-3 小时 | 编码器 + 策略网络 |
| **3. 低层训练** | 训练 Worker | 2-3 小时 | 50k episodes |
| **4. 高层训练** | 训练 Manager | 3-4 小时 | 30k episodes |
| **5. 联合调优** | 微调两个策略 | 2-3 小时 | 参数调整 |
| **6. 测试验证** | 评估效果 | 1-2 小时 | 各距离测试 |
| **总计** | | **12-18 小时** | 1.5-2 个工作日 |

---

## 五、实现步骤

### 步骤1：环境改造（2-3小时）

创建新文件：`D:/c26_isaac/c26_isaac/env/hierarchical_nav_env.py`

```python
class HierarchicalNavEnv:
    """支持层次化策略的环境"""
    
    def __init__(self, ...):
        # 原有配置
        ...
        
        # 新增：子目标相关
        self.subgoal = None
        self.subgoal_tolerance = 0.1  # 到达子目标的容差
        
    def reset(self):
        # 原有重置逻辑
        state = super().reset()
        
        # 新增：初始化子目标
        self.subgoal = None
        
        return state
    
    def step(self, action, subgoal=None):
        """
        执行一步
        Args:
            action: 低层动作
            subgoal: 子目标（可选，用于高层策略）
        """
        # 更新子目标
        if subgoal is not None:
            self.subgoal = subgoal
        
        # 执行动作
        next_state, reward, done, info = super().step(action)
        
        # 计算到子目标的距离
        if self.subgoal is not None:
            dist_to_subgoal = np.linalg.norm(next_state[:2] - self.subgoal)
            info['dist_to_subgoal'] = dist_to_subgoal
            info['reached_subgoal'] = dist_to_subgoal < self.subgoal_tolerance
        
        return next_state, reward, done, info
```

### 步骤2：网络实现（2-3小时）

创建新文件：`D:/c26_isaac/c26_isaac/models/hierarchical_models.py`

（网络结构见上文）

### 步骤3：训练脚本（2-3小时）

创建新文件：`D:/c26_isaac/c26_isaac/scripts/train_hierarchical.py`

（训练脚本见上文）

### 步骤4：测试脚本（1-2小时）

创建新文件：`D:/c26_isaac/c26_isaac/scripts/test_hierarchical.py`

```python
def test_hierarchical_policy():
    """测试层次化策略"""
    
    # 加载训练好的模型
    actor = HierarchicalActor(...)
    actor.load_state_dict(torch.load('checkpoints_isaac/hierarchical_actor.pt'))
    actor.eval()
    
    # 测试不同距离
    distances = [0.3, 0.5, 0.7, 0.8, 1.0]
    
    for dist in distances:
        success_count = 0
        total_count = 100
        
        for i in range(total_count):
            # 设置目标距离
            env.set_goal_distance(dist)
            state = env.reset()
            final_goal = env.goal
            
            for step in range(300):
                # 高层生成子目标
                subgoal = actor(state, final_goal, mode='high')
                
                # 低层执行动作
                action = actor(state, subgoal, mode='low')
                state, reward, done = env.step(action)
                
                # 检查是否到达最终目标
                if distance(state[:2], final_goal) < 0.3:
                    success_count += 1
                    break
                
                if done:
                    break
        
        success_rate = success_count / total_count
        print(f"Distance {dist}m: Success Rate {success_rate:.2%}")
```

---

## 六、风险评估

| 风险 | 可能性 | 影响 | 应对措施 |
|------|--------|------|----------|
| 训练不收敛 | 中 | 高 | 调整奖励函数、增加训练时间 |
| 子目标不合理 | 中 | 中 | 添加子目标范围约束 |
| 低层策略不稳定 | 低 | 中 | 增加低层训练数据 |
| 计算资源不足 | 低 | 低 | 减少并行环境数量 |

---

## 七、与现有方案对比

| 方案 | 时间成本 | 风险 | 预期效果 | 侵入性 |
|------|----------|------|----------|--------|
| Waypoint 分解 | 1-2 天 | 低 | 中等（0.5-0.7m） | 低 |
| 训练优化 | 2-3 天 | 中 | 中等（0.5-0.8m） | 中 |
| **层次化策略** | 1.5-2 天 | 中高 | 高（0.8-1.0m+） | 低（独立模块） |
| 动态调整 | 1 天 | 低 | 中等（0.5-0.7m） | 低 |

---

## 八、关键文件位置

### 现有文件（保持不变）
- 训练脚本: `D:/c26_isaac/c26_isaac/scripts/train_ppo.py`
- 模型: `D:/c26_isaac/checkpoints_isaac/c26_ppo_final.onnx`
- 环境: `D:/c26_isaac/c26_isaac/env/parallel_nav_env.py`
- 网络: `D:/c26_isaac/c26_isaac/models/lidar_nav_models.py`

### 新增文件（独立模块）
- 层次化网络: `D:/c26_isaac/c26_isaac/models/hierarchical_models.py`
- 层次化环境: `D:/c26_isaac/c26_isaac/env/hierarchical_nav_env.py`
- 训练脚本: `D:/c26_isaac/c26_isaac/scripts/train_hierarchical.py`
- 测试脚本: `D:/c26_isaac/c26_isaac/scripts/test_hierarchical.py`
- 训练好的模型: `D:/c26_isaac/checkpoints_isaac/hierarchical_actor.pt`

---

## 九、实施建议

1. **先实现低层策略**：验证避障效果，如果效果好再继续高层训练
2. **独立模块**：所有新代码都是独立模块，不影响现有模型和训练
3. **逐步验证**：每完成一个阶段都进行测试，确保效果符合预期
4. **保留回退**：如果效果不理想，可以随时回退到现有方案

---

## 十、下一步行动

1. 创建层次化网络文件
2. 创建层次化环境文件
3. 实现低层策略训练
4. 测试低层策略效果
5. 如果效果好，继续高层训练
6. 联合测试和调优

**预计开始时间**：明天
**预计完成时间**：后天（1.5-2个工作日）
