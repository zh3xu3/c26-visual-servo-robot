# C26 长距离导航稳定性解决方案

## 当前问题
- 0.3-0.4m 距离成功率 100%
- 0.5m 以上成功率急剧下降
- 0.8m 时成功率仅 24%

---

## 方案一：Waypoint 分解（推荐，最快落地）

### 原理
将长距离路径分解为多个 0.3-0.4m 的短距离目标点，利用现有高成功率策略。

### 实现代码

```python
def plan_waypoints(start, goal, obstacles, step=0.35):
    waypoints = []
    current = start
    while distance(current, goal) > step:
        direction = normalize(goal - current)
        next_point = current + direction * step
        if not collision_check(next_point, obstacles):
            waypoints.append(next_point)
            current = next_point
        else:
            next_point = try_avoid_obstacle(current, direction, obstacles)
            if next_point:
                waypoints.append(next_point)
                current = next_point
            else:
                return None
    waypoints.append(goal)
    return waypoints

class WaypointNavigator:
    def __init__(self):
        self.current_waypoint_idx = 0
        self.waypoints = []
        self.tolerance = 0.1
        
    def update(self, current_pose):
        if not self.waypoints:
            return None
        target = self.waypoints[self.current_waypoint_idx]
        if distance(current_pose, target) < self.tolerance:
            self.current_waypoint_idx += 1
            if self.current_waypoint_idx >= len(self.waypoints):
                return None
            target = self.waypoints[self.current_waypoint_idx]
        return target
```

### 优缺点
- ✅ 利用现有模型，无需重新训练
- ✅ 实现简单，快速验证
- ❌ 需要额外的全局路径规划
- ❌ 路径可能不是最优

---

## 方案二：训练优化

### 2.1 调整 Reward 函数

```python
def compute_reward(state, action, next_state, goal):
    dist_to_goal = distance(next_state, goal)
    
    # 朝向目标奖励
    direction_to_goal = normalize(goal - state[:2])
    heading = state[2]
    heading_reward = cos(angle_diff(heading, direction_to_goal))
    
    # 距离变化奖励
    prev_dist = distance(state, goal)
    curr_dist = distance(next_state, goal)
    progress_reward = (prev_dist - curr_dist) * 10
    
    # 到达奖励
    arrival_reward = 100 if curr_dist < 0.1 else 0
    
    # 时间惩罚
    time_penalty = -0.01 * step_count
    
    reward = heading_reward * 0.3 + progress_reward * 0.5 + arrival_reward + time_penalty
    return reward
```

### 2.2 课程学习

```python
curriculum = [
    {"distance": (0.3, 0.4), "obstacles": 0, "episodes": 10000},
    {"distance": (0.3, 0.5), "obstacles": 1, "episodes": 15000},
    {"distance": (0.3, 0.6), "obstacles": 1, "episodes": 15000},
    {"distance": (0.3, 0.7), "obstacles": 2, "episodes": 20000},
    {"distance": (0.3, 0.8), "obstacles": 2, "episodes": 20000},
    {"distance": (0.3, 1.0), "obstacles": 3, "episodes": 25000},
]

for stage in curriculum:
    env.set_distance_range(stage["distance"])
    env.set_obstacle_count(stage["obstacles"])
    for episode in range(stage["episodes"]):
        train_episode()
        if success_rate > 0.8:
            break
```

### 2.3 增加长距离样本比例

```python
def sample_episode():
    if random() < 0.3:  # 30%概率采样长距离
        distance = uniform(0.6, 1.0)
    else:
        distance = uniform(0.3, 0.6)
    return distance
```

### 优缺点
- ✅ 从根本上解决问题
- ✅ 对所有距离都有效
- ❌ 需要重新训练，耗时较长
- ❌ 需要调试超参数

---

## 方案三：层次化策略

### 网络结构

```python
class HierarchicalPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.high_level = nn.Sequential(
            nn.Linear(global_state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Tanh()
        )
        self.low_level = nn.Sequential(
            nn.Linear(local_state_dim + 2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
    
    def forward(self, global_state, local_state):
        subgoal = self.high_level(global_state)
        low_input = torch.cat([local_state, subgoal], dim=-1)
        action = self.low_level(low_input)
        return action, subgoal
```

### 训练方法

```python
# 阶段1：训练高层策略
def train_high_level():
    for episode in range(high_level_episodes):
        global_state = env.get_global_state()
        subgoals = []
        for step in range(max_steps):
            subgoal = high_level_policy(global_state)
            subgoals.append(subgoal)
            if reached_final_goal:
                reward = 100
                break
        update_policy(subgoals, reward)

# 阶段2：训练低层策略
def train_low_level():
    for episode in range(low_level_episodes):
        subgoal = random_subgoal()
        for step in range(max_steps):
            local_state = env.get_local_state()
            action = low_level_policy(local_state, subgoal)
            dist_to_subgoal = distance(state, subgoal)
            reward = -dist_to_subgoal
            update_policy(action, reward)
```

### 优缺点
- ✅ 分解复杂任务，降低学习难度
- ✅ 高层可以学习长期规划
- ❌ 需要重新设计网络结构
- ❌ 训练更复杂，需要两阶段

---

## 方案四：部署时动态调整

### 4.1 超时重试机制

```python
class AdaptiveNavigator:
    def __init__(self):
        self.timeout = 30
        self.start_time = None
        self.last_progress_time = None
        self.last_distance = float('inf')
        self.retry_count = 0
        self.max_retries = 3
        
    def update(self, current_pose, goal):
        current_time = time.time()
        current_dist = distance(current_pose, goal)
        
        if current_time - self.start_time > self.timeout:
            return self.handle_timeout()
        
        if current_dist < self.last_distance - 0.05:
            self.last_progress_time = current_time
            self.last_distance = current_dist
        elif current_time - self.last_progress_time > 10:
            return self.handle_stuck()
        
        return None
    
    def handle_timeout(self):
        self.retry_count += 1
        if self.retry_count > self.max_retries:
            return "ABORT"
        return "REPLAN"
    
    def handle_stuck(self):
        return "BACKUP_AND_REPLAN"
```

### 4.2 动态目标调整

```python
class DynamicGoalAdjuster:
    def __init__(self):
        self.path_history = []
        
    def adjust_goal(self, current_pose, original_goal, obstacles):
        if is_goal_blocked(original_goal, obstacles):
            temp_goal = find_temporary_goal(current_pose, original_goal, obstacles)
            return temp_goal
        
        if len(self.path_history) > 100:
            direction = normalize(original_goal - current_pose)
            adjusted_goal = current_pose + direction * 0.3
            return adjusted_goal
        
        return original_goal
```

### 优缺点
- ✅ 不需要重新训练
- ✅ 可以处理未知情况
- ❌ 增加系统复杂度
- ❌ 可能影响效率

---

## 实施建议

**短期（1-2天）**：
- 先实现 Waypoint 分解
- 添加超时重试机制

**中期（1-2周）**：
- 如果 Waypoint 效果不理想，尝试训练优化
- 调整 reward 函数和课程学习

**长期（如果需要）**：
- 考虑层次化策略

---

## 关键文件位置
- 训练脚本: `D:/c26_isaac/c26_isaac/scripts/train_ppo.py`
- 模型: `D:/c26_isaac/checkpoints_isaac/c26_ppo_final.onnx`
- 树莓派部署: `~/c26_deploy/`
