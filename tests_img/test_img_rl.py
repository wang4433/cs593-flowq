"""Image RL (flowq/img_rl.py) invariants on the real ReinFlow checkpoints and robomimic image envs.
Needs the cs593-img env, a GPU (EGL rendering) and models/reinflow/; run by scripts/submit_img_rl.sh
before training: python -m unittest discover -s tests_img -v
"""
import copy
import gc
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from flowq.flow import DTYPE, fingerprint, tensor
from flowq.img_rl import (ImageReplay, ImageResidualFlow, ImageTask, act, deterministic_gpu, evaluate, load_bc,
                          make_learner, validate_config)

REPO = Path(__file__).resolve().parents[1]
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def config(task, method):
    return json.loads((REPO/f'configs/img_{task}_{method}.json').read_text())


def raw_cond(env, seed):
    """ReinFlow's own policy input for one reset: (1, To=1, ...) tensors."""
    env.activate()
    obs = env.env.reset(options={'seed': seed})
    env.t = 0
    rgb = torch.as_tensor(np.asarray(obs['rgb'], dtype=np.float32), device=DEVICE)[None, None]
    state = torch.as_tensor(np.asarray(obs['state'], dtype=np.float32), device=DEVICE)[None, None]
    return dict(rgb=rgb, state=state), env.observation(obs)


class ImageRL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        deterministic_gpu()
        torch.manual_seed(0)
        cls.bc, cls.env, cls.info = {}, {}, {}
        for task in ('can', 'square'):
            cfg = config(task, 'dual')
            validate_config(cfg)
            cls.bc[task], cls.info[task] = load_bc(cfg, DEVICE)
            cls.env[task] = ImageTask(cfg, cls.bc[task])

    def test_checkpoints_load_completely(self):
        for task in ('can', 'square'):
            bc = self.bc[task]
            self.assertEqual((bc.chunk, bc.action_dim, bc.dim, bc.obs_dim), (4, 7, 28, 137))
            self.assertTrue(all(not p.requires_grad for p in bc.parameters()) and not bc.training)
            print(task, 'unexpected checkpoint keys:', self.info[task]['unexpected_keys'])

    def test_features_and_decoding_match_reinflow(self):
        """Cached features == VisionFlowMLP's cond_encoded; our Euler decode == ReFlow.sample
        (clip_intermediate_actions=True) on the same noise, for 1 (ReinFlow's) and 8 (ours) steps."""
        for task in ('can', 'square'):
            bc, env = self.bc[task], self.env[task]
            for seed in (3, 60000):
                cond, s = raw_cond(env, seed)
                x = torch.zeros(1, 4, 7, device=DEVICE)
                _, _, cond_encoded = bc.policy.network(x, torch.zeros(1, device=DEVICE), cond, output_embedding=True)
                feat = torch.as_tensor(s[:-1], device=DEVICE)
                self.assertTrue(torch.equal(cond_encoded[0].double(), feat), f'{task} features')
                self.assertEqual(s[-1], 1.)
                g = torch.Generator(device='cpu').manual_seed(seed)
                for steps in (1, 8):
                    z = torch.randn(1, 4, 7, generator=g).to(DEVICE)
                    ref = bc.policy.sample(cond, steps, clip_intermediate_actions=True, z=z.clone()).trajectories
                    ours = bc.decode(tensor(s)[None].to(DEVICE), z.reshape(1, 28).double(), steps)
                    self.assertTrue(torch.equal(ref.reshape(1, 28).double(), ours), f'{task} decode K={steps}')
                    self.assertLessEqual(ours.abs().max().item(), 1.)

    def test_noise_moves_actions_with_eight_steps(self):
        """With 8 steps the executed chunk depends on the noise (something to steer)."""
        bc, env = self.bc['can'], self.env['can']
        _, s = raw_cond(env, 11)
        s = tensor(s)[None].to(DEVICE).repeat(64, 1)
        z = torch.randn(64, 28, dtype=DTYPE, device=DEVICE)
        spread8 = bc.decode(s, z, 8).std(0).mean().item()
        spread1 = bc.decode(s, z, 1).std(0).mean().item()
        print(f'can action spread across noise: 1 step {spread1:.4f}, 8 steps {spread8:.4f}')
        self.assertGreater(spread8, 0.)

    def test_residual_flow_starts_at_bc(self):
        bc, env = self.bc['can'], self.env['can']
        _, s = raw_cond(env, 5)
        s = tensor(s)[None].to(DEVICE).repeat(16, 1)
        z = torch.randn(16, 28, dtype=DTYPE, device=DEVICE)
        flow = ImageResidualFlow(bc, .5, 64, 2, True)
        self.assertTrue(torch.equal(flow.decode(s, z, 8), bc.decode(s, z, 8)))
        self.assertTrue(torch.equal(flow.base_latent(s, z, 8), bc.decode(s, z, 8)))

    def test_task_reward_and_termination(self):
        cfg, env = config('can', 'dsrl'), self.env['can']
        s = env.reset(7)
        self.assertEqual(s.shape, (138,))
        ns, r, done, info = env.step(np.zeros(7))
        self.assertEqual((r, done, info['success'], info['timeout']), (cfg['reward_bias'], False, False, False))
        self.assertAlmostEqual(ns[-1], 1-1/cfg['horizon'])
        with self.assertRaises(ValueError):
            env.step(np.full(7, 1.5))
        env.t = cfg['horizon']-1
        _, _, done, info = env.step(np.zeros(7))
        self.assertTrue(done and info['timeout'])

    def test_bc_arm_is_reproducible(self):
        """Same reset seed and noise generator -> identical images, features and BC chunk, even with
        another env rendering in between (training + evaluation envs share a process; the paired
        evaluation relies on it)."""
        cfg = config('can', 'dsrl')
        for task, other in (('can', 'square'), ('square', 'can')):
            bc, env = self.bc[task], self.env[task]
            images, states, plans = [], [], []
            for _ in range(2):
                s = env.reset(60001)
                images.append(np.array(env.env.env.get_observation()[env.modalities['rgb'][0]]))
                self.env[other].reset(5)      # the other env renders in between
                self.env[other].step(np.zeros(7))
                g = torch.Generator().manual_seed(160001)
                states.append(s)
                plans.append(act(bc, None, s, g, cfg['dsrl']['flow_steps'], baseline=True)[0])
            self.assertGreater(images[0].std(), 0.01, f'{task}: blank camera image')
            self.assertTrue(np.array_equal(*images), f'{task}: camera images differ for the same seed')
            self.assertTrue(np.array_equal(*states), f'{task}: features differ for the same seed')
            self.assertTrue(np.array_equal(*plans), f'{task}: BC chunks differ for the same seed')

    def test_reset_after_an_episode_is_identical(self):
        """Run BC for 80 steps, twice, from the same seed and noise; the second reset follows the first
        rollout in the same env (as every evaluation start after the first does). The reset scene must be
        identical; whether the camera image and features are bitwise identical, at the start and after the
        80 steps, is printed (the evaluation records the same three levels per start)."""
        cfg = config('can', 'dsrl')
        for task in ('can', 'square'):
            bc, env = self.bc[task], self.env[task]
            runs = []
            for _ in range(2):
                s = env.reset(60002)
                start = env.fingerprints(s)
                g = torch.Generator().manual_seed(160002)
                done, n = False, 0
                while not done and n < 80:
                    plan, _ = act(bc, None, s, g, cfg['dsrl']['flow_steps'], baseline=True)
                    for command in plan:
                        s, _, done, _ = env.step(command)
                        n += 1
                        if done:
                            break
                runs.append((start, env.fingerprints(s), n))
            (a0, a1, na), (b0, b1, nb) = runs
            print(f"{task} reset after an episode: start " + ' '.join(f"{k}={'same' if a0[k] == b0[k] else 'DIFFERENT'}"
                  for k in a0) + f" | after {na}/{nb} steps " + ' '.join(f"{k}={'same' if a1[k] == b1[k] else 'DIFFERENT'}"
                  for k in a1))
            self.assertEqual(a0['scene'], b0['scene'], f'{task}: simulator scene differs after reset to the same seed')

    def test_evaluations_leave_the_training_env_intact(self):
        """As in training: repeated evaluate() calls next to a long-lived training env, with the garbage
        collector running while the training env's GL context is current (robosuite frees a discarded env's
        GL objects in whatever context is current). The training env must render exactly as before."""
        cfg = copy.deepcopy(config('can', 'dsrl'))
        cfg['dsrl'].update(eval_episodes=1, batch_size=16, hidden=32)
        bc, train_env = self.bc['can'], self.env['can']
        before = train_env.fingerprints(train_env.reset(60003))
        learner = make_learner(bc, cfg)
        eval_env = ImageTask(cfg, bc)
        for _ in range(2):
            evaluate(cfg, bc, learner, eval_env)
            train_env.reset(5)
            gc.collect()
        after = train_env.fingerprints(train_env.reset(60003))
        self.assertEqual(before, after, 'training env renders differently after evaluations')

    def test_dsrl_and_dual_updates(self):
        for method in ('dsrl', 'dual', 'dual_aware'):
            cfg = config('can', method)
            d = cfg['dsrl']
            d.update(batch_size=16, hidden=32)
            if 'dual' in d:
                d['dual'].update(flow_samples=4, flow_states=4, flow_every=1, kl_ramp_updates=2,
                                 correction_hidden=32)
            bc, env = self.bc['can'], self.env['can']
            before = fingerprint(bc)
            learner = make_learner(bc, cfg)
            replay = ImageReplay(bc.obs_dim+1, 4, 7, 100, 0)
            s, g = env.reset(9), torch.Generator().manual_seed(1)
            for _ in range(6):
                plan, _ = act(learner.flow, learner, s, g, d['flow_steps'], baseline=False)
                ns, r, done, _ = env.step(plan[0])
                replay.add(s, plan, r, ns, done, cfg['gamma'])
                s = ns
            for train_actor in (False, True, True):
                metrics = learner.update(replay.batch(d['batch_size']), train_actor=train_actor)
                self.assertTrue(all(np.isfinite(v) for v in metrics.values() if isinstance(v, float)), metrics)
            if 'dual' in method:
                self.assertEqual(learner.flow_updates, 2)
                self.assertTrue(np.isfinite(metrics['flow_weight_kl']))
            self.assertEqual(fingerprint(bc), before)
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in bc.parameters()))
            state = copy.deepcopy(learner.state_dict())
            restored = make_learner(bc, cfg)
            restored.load_state_dict(state)


if __name__ == '__main__':
    unittest.main()
