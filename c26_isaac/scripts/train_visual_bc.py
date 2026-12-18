#!/usr/bin/env python3
"""视觉机械臂 BC 训练脚本

用法:
    python train_visual_bc.py --data-dir ./demos/
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DemoDataset(Dataset):
    """专家演示数据集

    数据格式: .npz 文件，包含:
    - images: (N, 3, 128, 128) float32
    - proprio: (N, 21) float32
    - actions: (N, 6) float32  # 5 关节 + 夹爪
    """

    def __init__(self, data_dir):
        self.data = []

        for fname in sorted(os.listdir(data_dir)):
            if fname.endswith('.npz'):
                path = os.path.join(data_dir, fname)
                demo = np.load(path)

                images = demo['images']  # (N, 3, H, W)
                proprio = demo['proprio']  # (N, 21)
                actions = demo['actions']  # (N, 6)

                # 展平图像
                N = images.shape[0]
                img_flat = images.reshape(N, -1)  # (N, 3*H*W)
                obs = np.concatenate([img_flat, proprio], axis=1)

                self.data.append((
                    torch.from_numpy(obs).float(),
                    torch.from_numpy(actions).float(),
                ))

        self.total_len = sum(o.shape[0] for o, _ in self.data)
        print(f'Loaded {len(self.data)} demos, {self.total_len} samples')

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        # 简单索引 (可优化)
        cumsum = 0
        for obs, actions in self.data:
            if idx < cumsum + obs.shape[0]:
                return obs[idx - cumsum], actions[idx - cumsum]
            cumsum += obs.shape[0]
        raise IndexError


def train_bc(data_dir, image_size=128, epochs=100, batch_size=64, lr=1e-3):
    from models.visual_arm_models import VisualArmBC

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 数据集
    dataset = DemoDataset(data_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            num_workers=4, pin_memory=True)

    # 模型
    model = VisualArmBC(
        image_shape=(3, image_size, image_size),
        proprio_dim=21,
        action_dim=6,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.MSELoss()

    # 训练
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for obs, actions in dataloader:
            obs = obs.to(device)
            actions = actions.to(device)

            pred = model(obs)
            loss = loss_fn(pred, actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(dataloader)

        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}')

        # 保存
        if (epoch + 1) % 20 == 0:
            torch.save(model.state_dict(),
                       './checkpoints_isaac/visual_bc_policy.pt')

    # 最终保存
    torch.save(model.state_dict(), './checkpoints_isaac/visual_bc_policy.pt')

    # TorchScript 导出
    model.eval()
    example_obs = torch.randn(1, 3 * image_size * image_size + 21).to(device)
    scripted = torch.jit.trace(model, example_obs)
    scripted.save('./checkpoints_isaac/visual_bc_policy_ts.pt')
    print('Saved TorchScript model')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True, help='Demo data directory')
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    train_bc(args.data_dir, args.image_size, args.epochs, args.batch_size, args.lr)
