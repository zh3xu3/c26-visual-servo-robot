"""Offline behavior tests; never initialize a simulator or a serial port."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch


class ArmV7Tests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.find_spec('scripts.train_grasp_v7')
        self.assertIsNotNone(spec, 'v7 robustness training module must exist')
        from scripts import train_grasp_v7
        self.m = train_grasp_v7

    def env(self, **kw):
        return self.m.GraspEnv(num_envs=2, noise=0, seed=7, **kw)

    def near(self, e):
        e.obj.copy_(self.m.fk(e.q))
        e.gripper.fill_(0.9)
        e.target.copy_(e.obj + torch.tensor([0.1, 0., 0.]))

    def test_single_frame_does_not_grip(self):
        e = self.env()
        self.near(e)
        e.step(torch.zeros(2, 7))
        self.assertFalse(e.held.any())

    def test_grip_requires_three_frames_and_bonus_is_once(self):
        e = self.env()
        self.near(e)
        events = []
        for _ in range(5):
            _, _, _, _, info = e.step(torch.zeros(2, 7))
            events.append(info['new_grip'].clone())
        self.assertTrue(e.held.all())
        self.assertTrue((torch.stack(events).sum(0) == 1).all())

    def test_opening_releases_and_does_not_teleport_object(self):
        e = self.env()
        self.near(e)
        e.held.fill_(True)
        e.attachment.copy_(e.obj - self.m.fk(e.q))
        e.gripper.fill_(-0.5)
        before = e.obj.clone()
        e.step(torch.zeros(2, 7))
        self.assertFalse(e.held.any())
        torch.testing.assert_close(before, e.obj)

    def test_holding_at_target_is_not_released_delivery(self):
        e = self.env()
        self.near(e)
        e.held.fill_(True)
        e.attachment.zero_()
        e.target.copy_(e.obj)
        for _ in range(5):
            _, _, terminated, _, info = e.step(torch.zeros(2, 7))
            self.assertFalse(terminated.any())
            self.assertFalse(info['released_delivery'].any())

    def test_release_at_target_requires_stable_frames(self):
        e = self.env()
        self.near(e)
        e.held.fill_(True)
        e.ever_gripped.fill_(True)
        e.attachment.zero_()
        e.target.copy_(e.obj)
        e.gripper.fill_(-0.5)
        for i in range(3):
            _, _, terminated, _, _ = e.step(torch.zeros(2, 7))
            self.assertEqual(bool(terminated.all()), i == 2)

    def test_never_gripped_object_cannot_be_delivered(self):
        e = self.env()
        e.target.copy_(e.obj)
        for _ in range(4):
            _, _, terminated, _, _ = e.step(torch.zeros(2, 7))
            self.assertFalse(terminated.any())

    def test_actions_bounded_and_invalid_action_is_rejected_before_mutation(self):
        e = self.env()
        before = e.q.clone()
        with self.assertRaises(ValueError):
            e.step(torch.full((2, 7), float('nan')))
        torch.testing.assert_close(before, e.q)
        e.step(torch.full((2, 7), 100.))
        self.assertLessEqual(float((e.q-before).abs().max()), .100001)

    def test_seeded_scenes_and_noise_are_reproducible(self):
        a = self.m.GraspEnv(4, seed=8, noise=1)
        b = self.m.GraspEnv(4, seed=8, noise=1)
        for _ in range(4):
            torch.testing.assert_close(a.obs(), b.obs())
            a.step(torch.ones(4, 7)*.1)
            b.step(torch.ones(4, 7)*.1)

    def test_env_does_not_change_global_random_generator(self):
        torch.manual_seed(13)
        before = torch.get_rng_state().clone()
        self.m.GraspEnv(4, seed=19, noise=1).obs()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_gae_timeout_bootstraps_but_stops_recursion(self):
        r = torch.tensor([[1.], [100.]])
        v = torch.zeros_like(r)
        nxt = torch.tensor([[2.], [0.]])
        term = torch.tensor([[False], [True]])
        trunc = torch.tensor([[True], [False]])
        adv, ret = self.m.gae(r, v, nxt, term, trunc, gamma=.9, lam=.95)
        self.assertAlmostEqual(adv[0].item(), 2.8, places=5)
        self.assertAlmostEqual(ret[1].item(), 100., places=5)

    def test_gae_terminal_does_not_bootstrap(self):
        r = torch.ones(1, 1)
        adv, _ = self.m.gae(r, r*0, r*999, r.bool(), (r*0).bool())
        self.assertEqual(adv.item(), 1.)

    def test_save_load_preserves_optimizer_environment_and_rng(self):
        torch.manual_seed(1)
        actor, critic = self.m.Actor(), self.m.Critic()
        opt = torch.optim.Adam(list(actor.parameters())+list(critic.parameters()))
        e = self.env()
        e.step(torch.ones(2, 7)*.1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'last.pt'
            self.m.save_checkpoint(p, actor, critic, opt, e, 3, .4, {'seed':7})
            expected = torch.rand(3)
            other = self.env()
            update, score, _ = self.m.load_checkpoint(p, actor, critic, opt, other)
            self.assertEqual(update, 3)
            self.assertEqual(score, .4)
            torch.testing.assert_close(other.q, e.q)
            torch.testing.assert_close(other.obs(), e.obs())
            torch.testing.assert_close(torch.rand(3), expected)

    def test_fk_zero_pose_matches_existing_geometry(self):
        torch.testing.assert_close(self.m.fk(torch.zeros(2,6)),
                                   torch.tensor([[0.,0.,-.46],[0.,0.,-.46]]))

    def test_delivery_score_cannot_hide_reach_regression(self):
        base = {name:{'reach':.8,'held_transport':.5,'released_delivery':0.}
                for name in ('clean','noisy')}
        worse = {name:{'reach':.5,'held_transport':.5,'released_delivery':.2}
                 for name in ('clean','noisy')}
        self.assertTrue(hasattr(self.m,'eligible_for_selection'),
                         'Selection must check regression against baseline')
        self.assertFalse(self.m.eligible_for_selection(worse,base))
        better = {name:{'reach':.8,'held_transport':.5,'released_delivery':.1}
                  for name in ('clean','noisy')}
        self.assertTrue(self.m.eligible_for_selection(better,base))

    def test_evaluation_does_not_change_training_rng(self):
        actor = self.m.Actor()
        before = torch.get_rng_state().clone()
        result = self.m.evaluate(actor,[13],episodes=2)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(set(result),{'clean','noisy'})

    def test_release_guidance_only_for_held_object_at_target(self):
        self.assertTrue(hasattr(self.m,'release_guidance_loss'), 'Release guidance missing')
        obs = torch.zeros(3,24)
        obs[:,16] = torch.tensor([1.,0.,1.])
        obs[2,13] = .2
        action = torch.zeros(3,7,requires_grad=True)
        self.m.release_guidance_loss(obs,action).backward()
        self.assertGreater(action.grad[0,6].item(),0)
        self.assertEqual(action.grad[1].abs().sum().item(),0)
        self.assertEqual(action.grad[2].abs().sum().item(),0)

    def test_release_guidance_empty_mask_has_finite_zero_loss(self):
        self.assertTrue(hasattr(self.m,'release_guidance_loss'), 'Release guidance missing')
        action = torch.zeros(2,7,requires_grad=True)
        loss = self.m.release_guidance_loss(torch.zeros(2,24),action)
        self.assertEqual(loss.item(),0.)
        loss.backward()
        self.assertTrue(torch.isfinite(action.grad).all())


if __name__ == '__main__':
    unittest.main()
