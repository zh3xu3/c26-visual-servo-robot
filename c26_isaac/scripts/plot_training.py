#!/usr/bin/env python3
"""绘制训练进度曲线

从训练日志中提取指标并绘制曲线。

用法:
  python3 plot_training.py --log train_grasp_v6.log
  python3 plot_training.py --log train_grasp_v6.log --save progress.png
"""
import re
import sys

import matplotlib.pyplot as plt
import numpy as np


def parse_log(log_path):
    """解析训练日志"""
    epochs = []
    reach_rates = []
    grip_rates = []
    deliver_rates = []
    dist_objs = []
    dist_targets = []

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            # 匹配 Epoch 行
            m = re.search(
                r'Epoch (\d+)/\d+.*'
                r'Reach: ([\d.]+)%.*'
                r'Grip: ([\d.]+)%.*'
                r'Deliver: ([\d.]+)%.*'
                r'DistObj: ([\d.]+).*'
                r'DistTarget: ([\d.]+)',
                line
            )
            if m:
                epochs.append(int(m.group(1)))
                reach_rates.append(float(m.group(2)))
                grip_rates.append(float(m.group(3)))
                deliver_rates.append(float(m.group(4)))
                dist_objs.append(float(m.group(5)))
                dist_targets.append(float(m.group(6)))

    return {
        'epochs': np.array(epochs),
        'reach': np.array(reach_rates),
        'grip': np.array(grip_rates),
        'deliver': np.array(deliver_rates),
        'dist_obj': np.array(dist_objs),
        'dist_target': np.array(dist_targets),
    }


def plot_training(data, save_path=None):
    """绘制训练进度"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('C26 Grasp Training Progress', fontsize=14)

    # 成功率
    ax = axes[0, 0]
    ax.plot(data['epochs'], data['reach'], label='Reach', alpha=0.7)
    ax.plot(data['epochs'], data['grip'], label='Grip', alpha=0.7)
    ax.plot(data['epochs'], data['deliver'], label='Deliver', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Rate (%)')
    ax.set_title('Success Rates')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    # 距离
    ax = axes[0, 1]
    ax.plot(data['epochs'], data['dist_obj'], label='EE→Object', alpha=0.7)
    ax.plot(data['epochs'], data['dist_target'], label='Object→Target', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Distance (m)')
    ax.set_title('Average Distances')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Deliver 放大
    ax = axes[1, 0]
    ax.plot(data['epochs'], data['deliver'], color='green', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Deliver Rate (%)')
    ax.set_title('Deliver Rate (Detail)')
    ax.grid(True, alpha=0.3)
    if len(data['deliver']) > 0:
        best_idx = np.argmax(data['deliver'])
        best_epoch = data['epochs'][best_idx]
        best_val = data['deliver'][best_idx]
        ax.axhline(y=best_val, color='red', linestyle='--', alpha=0.5)
        ax.annotate(f'Best: {best_val:.1f}% @ epoch {best_epoch}',
                    xy=(best_epoch, best_val), fontsize=10, color='red')

    # 滑动平均
    ax = axes[1, 1]
    window = min(50, len(data['deliver']) // 5)
    if window > 1:
        deliver_smooth = np.convolve(data['deliver'], np.ones(window)/window, mode='valid')
        epochs_smooth = data['epochs'][window-1:]
        ax.plot(epochs_smooth, deliver_smooth, color='blue', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Deliver Rate (%)')
        ax.set_title(f'Deliver Rate (Moving Avg, window={window})')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', default='train_grasp_v6.log')
    parser.add_argument('--save', default=None)
    args = parser.parse_args()

    data = parse_log(args.log)
    if len(data['epochs']) == 0:
        print(f"No training data found in {args.log}")
        sys.exit(1)

    print(f"Found {len(data['epochs'])} epochs")
    print(f"Best deliver: {data['deliver'].max():.1f}% @ epoch {data['epochs'][np.argmax(data['deliver'])]}")
    print(f"Latest: reach={data['reach'][-1]:.1f}%, grip={data['grip'][-1]:.1f}%, deliver={data['deliver'][-1]:.1f}%")

    plot_training(data, args.save)


if __name__ == '__main__':
    main()
