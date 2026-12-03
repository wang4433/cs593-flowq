"""Dual RL invariants: the corrected flow starts at BC and stays bounded, the
prior-candidate critic-weighted update tilts its default distribution, and the
runner pairs BC / reshaped / steered arms and round-trips the correction."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

import copy
import math

from flowq.dsrl_runner import evaluate_pair, load_checkpoint, train, validate_config
from flowq.dual import DualLearner, ResidualFlow, capped_weights
from flowq.flow import DTYPE, Flow, fingerprint, freeze
from test_dsrl import TinyTask, TwoModeFlow, settings


def dual_settings(**dual):
    d = dict(residual_bound=4., flow_every=1, flow_lr=.003, flow_tau=.3, flow_samples=16,
             demo_weight=0., demo_batch=8)
    d.update(dual)
    return dict(settings(), dual=d)


class SignCritic(nn.Module):
    """Rewards the arm mode whose sign matches the (normalized) state."""
    def forward(self, x, a):
        q = 3*a[:, 0]*torch.sign(x[:, 0])
        return torch.stack([q, q])


class DualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.flow = freeze(Flow(3, hidden=16, max_velocity=6.))

    def test_residual_flow_starts_at_bc_and_is_bounded(self):
        flow = ResidualFlow(self.flow, .5)
        s = torch.randn(8, 4, dtype=DTYPE)
        z = torch.randn(8, 6, dtype=DTYPE)
        self.assertTrue(torch.equal(flow.decode(s, z, steps=8), self.flow.decode(s, z, steps=8)))
        self.assertTrue(all(not p.requires_grad for p in flow.frozen_parameters()))
        self.assertTrue(all(p.requires_grad for p in flow.correction.parameters()))
        with torch.no_grad():
            flow.correction[-1].bias.fill_(100.)
            x = torch.randn(8, 6, dtype=DTYPE)
            diff = flow.velocity(.3, x, s)-self.flow.velocity(.3, x, s)
        self.assertLessEqual(diff.abs().max().item(), .5+1e-12)
        self.assertGreater(diff.min().item(), .49)
        with self.assertRaises(ValueError):
            ResidualFlow(Flow(3, hidden=16), .5)  # base must be frozen
        with self.assertRaises(ValueError):
            ResidualFlow(self.flow, 0.)

    def test_correction_is_sized_independently_and_starts_at_bc(self):
        flow = ResidualFlow(self.flow, .5, hidden=24, layers=3, layer_norm=True)
        linears = [m for m in flow.correction if isinstance(m, nn.Linear)]
        self.assertEqual(len(linears), 4)                       # 3 hidden + output
        self.assertEqual(linears[0].out_features, 24)           # not the base flow's 16
        self.assertEqual(sum(isinstance(m, nn.LayerNorm) for m in flow.correction), 3)
        s = torch.randn(8, 4, dtype=DTYPE)
        z = torch.randn(8, 6, dtype=DTYPE)
        self.assertTrue(torch.equal(flow.decode(s, z, steps=8), self.flow.decode(s, z, steps=8)))
        learner = DualLearner(self.flow, dual_settings(correction_hidden=24, correction_layers=3,
                                                       correction_layer_norm=True))
        self.assertEqual(sum(isinstance(m, nn.LayerNorm) for m in learner.flow.correction), 3)

    def test_flow_update_tilts_prior_toward_rewarded_mode(self):
        base = freeze(TwoModeFlow())
        before_base = fingerprint(base)
        learner = DualLearner(base, dual_settings())
        learner.action_critic = SignCritic()
        states = torch.ones(256, 2, dtype=DTYPE)
        states[:128, 0] = -1

        def rewarded_fraction():
            z = torch.randn(len(states), 6, dtype=DTYPE, generator=torch.Generator().manual_seed(5))
            arm = learner.flow.decode(states, z, steps=8)
            return (arm[:, 0]*states[:, 0] > 0).double().mean().item()

        start = rewarded_fraction()
        for _ in range(300):
            metrics = learner.update_flow(states)
        end = rewarded_fraction()
        print(f'\nPrior-noise rewarded-mode fraction: BC={start:.3f}, corrected flow={end:.3f}')
        self.assertGreater(end, .7)
        self.assertGreater(end-start, .15)
        self.assertEqual(before_base, fingerprint(base))
        self.assertTrue(1 <= metrics['flow_weight_ess'] <= 16)
        self.assertEqual(metrics['flow_updates'], 300)
        self.assertGreater(metrics['flow_displacement_mean'], 0)

    def test_adaptive_tau_holds_displacement_target(self):
        cfg = dual_settings(flow_tau=1., displacement_target=.05, tau_lr=.1, tau_min=.1, tau_max=10.)
        learner = DualLearner(self.flow, cfg)
        learner.adapt_tau(.01)                       # moved less than the target -> sharper tilt
        self.assertLess(learner.flow_tau, 1.)
        for _ in range(200):
            learner.adapt_tau(0.)
        self.assertEqual(learner.flow_tau, .1)      # floored at tau_min
        for _ in range(400):
            learner.adapt_tau(1.)                    # moved more than the target -> back toward BC
        self.assertEqual(learner.flow_tau, 10.)     # capped at tau_max
        restored = DualLearner(self.flow, cfg)
        restored.load_state_dict(learner.state_dict())
        self.assertEqual((restored.flow_tau, restored.displacement_ema), (learner.flow_tau, learner.displacement_ema))
        fixed = DualLearner(self.flow, dual_settings(flow_tau=.3))   # no target: tau never changes
        fixed.adapt_tau(0.)
        self.assertEqual(fixed.flow_tau, .3)
        self.assertEqual(fixed.update_flow(torch.zeros(4, 4, dtype=DTYPE))['flow_tau'], .3)

    def test_kl_cap_bounds_each_state_tilt(self):
        gen = torch.Generator().manual_seed(3)
        q = torch.randn(64, 32, dtype=DTYPE, generator=gen)*torch.logspace(-2, 1, 64, dtype=DTYPE)[:, None]
        q[0] = 1.                                         # constant row: uniform at any temperature
        for cap in (.05, .5, 1., 2.):
            w, tau = capped_weights(q, cap, .01, 100.)
            kl = math.log(32)+(w*w.clamp_min(1e-300).log()).sum(-1)
            self.assertTrue(torch.allclose(w.sum(-1), torch.ones(64, dtype=DTYPE)))
            self.assertLessEqual(kl.max().item(), cap+1e-9)
            binding = tau > .01*(1+1e-9)                  # rows where the cap, not tau_min, decides
            self.assertTrue(binding.any())
            self.assertTrue(torch.allclose(kl[binding], torch.full_like(kl[binding], cap), atol=1e-6))
            self.assertEqual(tau[0].item(), .01)
        loose, tau = capped_weights(q, 10., .01, 100.)    # above log 32: the cap never binds
        self.assertTrue(torch.equal(tau, torch.full_like(tau, .01)))
        self.assertTrue(torch.allclose(loose, torch.softmax(q/.01, -1)))
        uniform, tau = capped_weights(q, 0., .01, 100.)   # zero cap: the target is BC itself
        self.assertIsNone(tau)
        self.assertTrue(torch.equal(uniform, torch.full_like(q, 1/32)))

    def test_kl_cap_ramps_from_bc_and_replaces_tau_controller(self):
        base = freeze(TwoModeFlow())
        cfg = dual_settings(kl_cap=1., kl_cap_start=0., kl_ramp_updates=4)
        learner = DualLearner(base, cfg)
        learner.action_critic = SignCritic()
        states = torch.ones(8, 2, dtype=DTYPE)
        states[:4, 0] = -1
        caps, metrics = [], []
        for _ in range(6):
            caps.append(learner.current_kl_cap())
            metrics.append(learner.update_flow(states))
        self.assertEqual(caps, [0., .25, .5, .75, 1., 1.])
        self.assertEqual(metrics[0]['flow_weight_ess'], 16)   # zero cap: uniform weights
        self.assertIsNone(metrics[0]['flow_tau'])
        for cap, m in zip(caps, metrics):
            self.assertEqual(m['flow_kl_cap'], cap)
            self.assertLessEqual(m['flow_weight_kl'], cap+1e-9)
        self.assertGreater(metrics[-1]['flow_weight_kl'], .5)  # the cap binds once loose enough
        self.assertIsNone(learner.displacement_ema)            # displacement controller unused
        restored = DualLearner(base, cfg)
        restored.action_critic = SignCritic()                  # same weightless stub as the saved learner
        restored.load_state_dict(learner.state_dict())
        self.assertEqual(restored.current_kl_cap(), 1.)
        self.assertIsNone(DualLearner(base, dual_settings()).current_kl_cap())

    def test_kl_cap_config_validation(self):
        d = dict(dual_settings(kl_cap=1., kl_cap_start=0., kl_ramp_updates=10), seed=0, eval_seed=0,
                 batch_size=8, replay_capacity=10, warmup_episodes=1, critic_warmup_updates=1,
                 pretrain_updates=0, online_steps=0, utd=1, eval_episodes=1, eval_interval=1, log_stride=1)
        d.pop('gamma')
        cfg = dict(task='lift', gamma=.99, horizon=3, reward_scale=5., reward_bias=-1., dsrl=d)
        validate_config(cfg)
        for key, value in (('kl_cap', -.1), ('kl_cap', float('nan')), ('kl_cap_start', -1.),
                           ('kl_ramp_updates', 2.5), ('kl_ramp_updates', -1), ('displacement_target', .05)):
            bad = copy.deepcopy(cfg)
            bad['dsrl']['dual'][key] = value
            with self.assertRaises(ValueError):
                validate_config(bad)
        orphan = copy.deepcopy(cfg)
        del orphan['dsrl']['dual']['kl_cap']
        with self.assertRaises(ValueError):
            validate_config(orphan)

    def test_flow_update_uses_a_subset_of_states(self):
        learner = DualLearner(self.flow, dual_settings(flow_samples=4, flow_states=2))
        seen, decode = [], learner.flow.base_latent
        learner.flow.base_latent = lambda s, z, steps=16: seen.append(len(s)) or decode(s, z, steps)
        metrics = learner.update_flow(torch.randn(6, 4, dtype=DTYPE))
        self.assertEqual(seen, [8])                  # 2 states x 4 candidates, not 6 x 4
        self.assertTrue(1 <= metrics['flow_weight_ess'] <= 4)
        everything = DualLearner(self.flow, dual_settings(flow_samples=4))
        seen.clear()
        everything.flow.base_latent = lambda s, z, steps=16: seen.append(len(s)) or decode(s, z, steps)
        everything.update_flow(torch.randn(6, 4, dtype=DTYPE))
        self.assertEqual(seen, [24])                 # without the key: every state in the batch

    def test_actor_candidates_come_from_the_noise_actor(self):
        # candidates='actor': the correction trains on the noise DSRL actually feeds the flow.
        learner = DualLearner(self.flow, dual_settings(flow_samples=4, candidates='actor'))
        marker = torch.full((8, learner.flow.continuous_dim), .25, dtype=DTYPE)
        learner.actor.sample = lambda x, generator=None, deterministic=False: marker[:len(x)]
        seen, decode = [], learner.flow.base_latent
        learner.flow.base_latent = lambda s, z, steps=16: seen.append(z.clone()) or decode(s, z, steps)
        learner.update_flow(torch.randn(2, 4, dtype=DTYPE))
        self.assertTrue(torch.equal(seen[0], marker))   # 2 states x 4 candidates, all from the actor
        with self.assertRaises(ValueError):
            DualLearner(self.flow, dual_settings(candidates='other'))

    def test_demo_anchor_requires_demonstrations(self):
        learner = DualLearner(self.flow, dual_settings(demo_weight=1.))
        with self.assertRaises(ValueError):
            learner.update_flow(torch.zeros(4, 4, dtype=DTYPE))
        anchored = DualLearner(self.flow, dual_settings(demo_weight=1.),
                               demos=(torch.zeros(16, 3), torch.full((16, 7), .5)))
        metrics = anchored.update_flow(torch.zeros(4, 4, dtype=DTYPE))
        self.assertIsNotNone(metrics['flow_demo_loss'])

    def test_runner_three_arm_evaluation_and_checkpoint_roundtrip(self):
        d = dict(dual_settings(flow_samples=4), seed=0, eval_seed=40000, batch_size=8,
                 replay_capacity=100, warmup_episodes=1, critic_warmup_updates=1,
                 pretrain_updates=2, online_steps=4, utd=2, eval_episodes=2, eval_interval=3,
                 log_stride=1, actor_mean_bound=1.5, train_flow_steps=4)
        d.pop('gamma')
        cfg = dict(task='lift', gamma=.99, horizon=3, versions={}, reward_scale=5., reward_bias=-1.,
                   train_mask='train', valid_mask='valid', debug_demos=None, boundary_epsilon=.001,
                   flow_max_velocity=6., dsrl=d)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flow_path = root/'flow.pt'
            torch.save(dict(trained_on_original_demonstrations=True, task='lift', config=cfg,
                            obs_dim=3, hidden=16, flow=self.flow.state_dict(), manifest={'env': {}}), flow_path)
            report = train(cfg, flow_path, root/'online', env_factory=TinyTask)
            # Flow updates follow the actor schedule only: 2 pretrain + 4 online * utd 2.
            self.assertEqual(report['flow_updates'], 10)
            self.assertEqual(report['updates'], 11)
            self.assertEqual(set(report['evaluations'][-1]) & {'bc', 'reshaped', 'dsrl'},
                             {'bc', 'reshaped', 'dsrl'})
            cfg2, flow, bc, learner = load_checkpoint(root/'online/dsrl.pt', flow_path)
            self.assertIsInstance(learner, DualLearner)
            self.assertEqual(learner.flow_updates, 10)
            self.assertEqual(fingerprint(flow), fingerprint(self.flow))  # BC untouched
            ck = torch.load(root/'online/dsrl.pt', weights_only=False)
            self.assertEqual(ck['schema'], 'flowq.dsrl.v3')
            for k, v in ck['learner']['correction'].items():
                self.assertTrue(torch.equal(learner.flow.correction.state_dict()[k], v))
            # Zero correction + prior actor: all three arms are exactly BC on paired seeds.
            fresh = DualLearner(flow, dict(cfg2['dsrl'], gamma=cfg2['gamma']))
            paired = evaluate_pair(cfg2, flow, fresh, {}, TinyTask)
            self.assertEqual(paired['bc'], paired['reshaped'])
            self.assertEqual(paired['bc'], paired['dsrl'])


if __name__ == '__main__':
    unittest.main()
