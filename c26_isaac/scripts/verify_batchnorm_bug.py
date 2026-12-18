#!/usr/bin/env python3
"""Verify BatchNorm bug: check if Worker outputs constant actions."""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def verify():
    from models.lidar_nav_models import LidarNavActor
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

    # Check BatchNorm state
    print(f'\n{"="*60}', flush=True)
    print(f'BatchNorm State Check', flush=True)
    print(f'{"="*60}', flush=True)

    # Check if model is in eval mode
    print(f'\n1. Model mode: {"eval" if not worker_model.training else "train"}', flush=True)

    # Check BatchNorm layers
    for name, module in worker_model.named_modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            print(f'\n2. Layer: {name}', flush=True)
            print(f'   training: {module.training}', flush=True)
            print(f'   num_batches_tracked: {module.num_batches_tracked}', flush=True)
            print(f'   running_mean: {module.running_mean[:5]}...', flush=True)
            print(f'   running_var: {module.running_var[:5]}...', flush=True)

    # Test with different inputs
    print(f'\n{"="*60}', flush=True)
    print(f'Action Output Test (eval mode)', flush=True)
    print(f'{"="*60}', flush=True)

    worker_model.eval()

    # Test with batch size > 1 (BatchNorm requires batch_size > 1)
    batch_size = 8

    # Test with zeros
    obs1 = torch.zeros(batch_size, 69, device=device)
    with torch.no_grad():
        action1, _ = worker_model({'observations': obs1, 'states': obs1})
    print(f'\n3. Input=zeros:  action_mean={action1.mean(dim=0).cpu().numpy()}', flush=True)

    # Test with random
    obs2 = torch.randn(batch_size, 69, device=device)
    with torch.no_grad():
        action2, _ = worker_model({'observations': obs2, 'states': obs2})
    print(f'4. Input=random: action_mean={action2.mean(dim=0).cpu().numpy()}', flush=True)

    # Test with large values
    obs3 = torch.ones(batch_size, 69, device=device) * 10.0
    with torch.no_grad():
        action3, _ = worker_model({'observations': obs3, 'states': obs3})
    print(f'5. Input=10.0:   action_mean={action3.mean(dim=0).cpu().numpy()}', flush=True)

    # Check if actions are constant
    actions = [action1.mean(dim=0).cpu().numpy(), action2.mean(dim=0).cpu().numpy(), action3.mean(dim=0).cpu().numpy()]
    actions_array = np.array(actions)
    print(f'\n6. Action std across inputs: {actions_array.std(axis=0)}', flush=True)
    print(f'   If near zero -> Bug confirmed!', flush=True)

    # Now test in train mode
    print(f'\n{"="*60}', flush=True)
    print(f'Action Output Test (train mode)', flush=True)
    print(f'{"="*60}', flush=True)

    worker_model.train()

    # Test with zeros
    with torch.no_grad():
        action1_train, _ = worker_model({'observations': obs1, 'states': obs1})
    print(f'\n7. Input=zeros:  action_mean={action1_train.mean(dim=0).cpu().numpy()}', flush=True)

    # Test with random
    with torch.no_grad():
        action2_train, _ = worker_model({'observations': obs2, 'states': obs2})
    print(f'8. Input=random: action_mean={action2_train.mean(dim=0).cpu().numpy()}', flush=True)

    # Test with large values
    with torch.no_grad():
        action3_train, _ = worker_model({'observations': obs3, 'states': obs3})
    print(f'9. Input=10.0:   action_mean={action3_train.mean(dim=0).cpu().numpy()}', flush=True)

    # Check if actions vary in train mode
    actions_train = [action1_train.mean(dim=0).cpu().numpy(), action2_train.mean(dim=0).cpu().numpy(), action3_train.mean(dim=0).cpu().numpy()]
    actions_train_array = np.array(actions_train)
    print(f'\n10. Action std across inputs: {actions_train_array.std(axis=0)}', flush=True)
    print(f'    If non-zero -> Bug fixed by train()!', flush=True)

    print(f'\n{"="*60}', flush=True)
    print(f'Conclusion', flush=True)
    print(f'{"="*60}', flush=True)
    if actions_array.std() < 0.01:
        print(f'\n❌ BUG CONFIRMED: Worker outputs constant actions in eval mode!', flush=True)
        print(f'   Fix: Call worker_model.train() after loading checkpoint', flush=True)
    else:
        print(f'\n✅ No bug: Worker outputs vary with input in eval mode', flush=True)

    print('\nDone.', flush=True)


if __name__ == '__main__':
    verify()
