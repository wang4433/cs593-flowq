"""Continuous benchmark contracts, real simulator smoke, and checkpoint evaluation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from flowq.flow import DTYPE, Flow, fingerprint, freeze
from flowq.light_data import DATA, ROOT, features, sha
from flowq.light_rl import (ContinuousLearner, Task, evaluate, load_bc, make_learner,
                           run_chunk, train, train_bc)


class LightTests(unittest.TestCase):
    def assert_evaluations_close(self, actual, expected):
        # Separate simulator instances can differ at floating-point roundoff.
        # Only returns get an absolute tolerance; all discrete results, seeds,
        # initial observations and report structure must remain exactly equal.
        actual, expected = copy.deepcopy(actual), copy.deepcopy(expected)
        self.assertEqual(actual.keys(), expected.keys())
        for arm in actual:
            self.assertAlmostEqual(actual[arm].pop('mean_return'),
                                   expected[arm].pop('mean_return'), delta=1e-9)
            self.assertEqual(len(actual[arm]['episodes']), len(expected[arm]['episodes']))
            for a, b in zip(actual[arm]['episodes'], expected[arm]['episodes']):
                self.assertAlmostEqual(a.pop('return_sum'), b.pop('return_sum'), delta=1e-9)
        self.assertEqual(actual, expected)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        self.cfg = json.loads((ROOT/'configs/pusht_light.json').read_text())

    def test_features_and_action_coordinates(self):
        s = np.array([256,128,100,300,2*np.pi])
        np.testing.assert_allclose(features('pusht',s),[256,128,100,300,0,1],atol=1e-12)
        # Plain vector observations (Adroit, locomotion) pass through as float64.
        v = features('pen_human',np.arange(3,dtype=np.float32))
        self.assertEqual(v.dtype,np.float64); np.testing.assert_array_equal(v,[0,1,2])
        class Fake:
            def step(self, a):
                np.testing.assert_allclose(a,[0,512])
                return s, .5, False, False, {'is_success':False}
        env = Task.__new__(Task)
        env.cfg,env.t,env.env = self.cfg,0,Fake()
        env.low,env.high = np.zeros(2),np.full(2,512)
        ns,r,done,hit = env.step(np.array([-1,1]))
        self.assertEqual(r,.5); self.assertFalse(done); self.assertFalse(hit)
        self.assertAlmostEqual(ns[-1],1-1/300)

    def test_chunk_discount_and_terminal_mask(self):
        class Fake:
            n = 0
            def step(self,a):
                self.n += 1
                return np.ones(7), 2., self.n==2, self.n==2
        _,r,done,discount,n,raw,hit = run_chunk(Fake(),np.zeros(7),np.zeros((4,2)),.9)
        self.assertAlmostEqual(r,3.8); self.assertAlmostEqual(discount,.81)
        self.assertEqual(n,2); self.assertEqual(raw,4.); self.assertTrue(done and hit)
        flow = freeze(Flow(6,8,hidden=8,hybrid=False,max_velocity=6.))
        learner = ContinuousLearner(flow,self.cfg['learner'])
        learner.decoded_value = lambda *args: torch.full((1,),10.,dtype=DTYPE)
        actual = learner.td_target(torch.tensor([3.8,3.8],dtype=DTYPE),torch.zeros(2,7,dtype=DTYPE),
                                  torch.tensor([1.,0.],dtype=DTYPE),torch.full((2,),.81,dtype=DTYPE))
        torch.testing.assert_close(actual,torch.tensor([3.8,11.9],dtype=DTYPE))

    def test_matched_initialization(self):
        f = freeze(Flow(6,8,hidden=8,hybrid=False,max_velocity=6.))
        torch.manual_seed(10); a = make_learner(f,self.cfg['learner'],'dsrl')
        torch.manual_seed(10); b = make_learner(f,self.cfg['learner'],'dual')
        torch.manual_seed(10); c = make_learner(f,self.cfg['learner'],'gated')
        torch.manual_seed(10); d = make_learner(f,self.cfg['learner'],'dual_aware')
        for name in ('actor','action_critic','noise_critic','target'):
            self.assertEqual(fingerprint(getattr(a,name)),fingerprint(getattr(b,name)))
            self.assertEqual(fingerprint(getattr(a,name)),fingerprint(getattr(c,name)))
            self.assertEqual(fingerprint(getattr(a,name)),fingerprint(getattr(d,name)))
        # dual_aware = dual with correction candidates from the noise actor; the config is not mutated.
        self.assertEqual(d.dual['candidates'],'actor'); self.assertNotIn('candidates',self.cfg['learner']['dual'])
        # Building the gated correction does not shift the global random stream.
        torch.manual_seed(10); make_learner(f,self.cfg['learner'],'dsrl'); r1 = torch.rand(1)
        torch.manual_seed(10); make_learner(f,self.cfg['learner'],'gated'); r2 = torch.rand(1)
        self.assertTrue(torch.equal(r1,r2))
        s,z = torch.zeros(4,7,dtype=DTYPE),torch.randn(4,8,dtype=DTYPE)
        torch.testing.assert_close(f.decode(s,z,8),b.flow.decode(s,z,8),rtol=0,atol=0)

    def test_gate_opens_only_when_both_critics_agree(self):
        f = freeze(Flow(6,2,hidden=8,hybrid=False,max_velocity=6.))
        learner = make_learner(f,self.cfg['learner'],'gated')
        s, a = torch.zeros(3,7,dtype=DTYPE), torch.zeros(3,2,dtype=DTYPE)
        # At initialization the correction is zero and the gate closed: exactly DSRL's action.
        out, opened = learner.gated_action(s,a)
        self.assertTrue(torch.equal(out,a)); self.assertFalse(opened.any())
        last = [m for m in learner.residual.modules() if isinstance(m,torch.nn.Linear)][-1]
        with torch.no_grad(): last.bias.fill_(1.)   # correction = bound*tanh(1) on every component
        class Stub(torch.nn.Module):
            # Two critics, value = w * sum(action): both prefer the correction for row 0, they
            # disagree for row 1, and both prefer DSRL's action for row 2.
            def forward(self, x, act):
                return torch.tensor([[1.,1.,-1.],[1.,-1.,-1.]],dtype=DTYPE)*act.sum(-1)
        learner.action_critic = Stub()
        out, opened = learner.gated_action(s,a)
        self.assertEqual(opened.tolist(),[True,False,False])
        torch.testing.assert_close(out[0],torch.full((2,),learner.gated['bound']*np.tanh(1.),dtype=DTYPE))
        self.assertTrue(torch.equal(out[1:],a[1:]))

    def test_reload_comparison_only_tolerates_return_roundoff(self):
        expected = {'bc': dict(mean_return=1., success_rate=1., episodes=[
            dict(seed=60000, success=True, steps=300, initial_state=[.1, .2], return_sum=1.)])}
        actual = copy.deepcopy(expected)
        actual['bc']['mean_return'] += 1e-12
        actual['bc']['episodes'][0]['return_sum'] += 1e-12
        self.assert_evaluations_close(actual, expected)
        for key, value in [('seed', 60001), ('success', False), ('steps', 299),
                           ('initial_state', [.1, .2+1e-12]), ('return_sum', 1.+1e-8)]:
            bad = copy.deepcopy(expected)
            bad['bc']['episodes'][0][key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.assert_evaluations_close(bad, expected)
        bad = copy.deepcopy(expected)
        bad['bc']['mean_return'] += 1e-8
        with self.assertRaises(AssertionError):
            self.assert_evaluations_close(bad, expected)

    def test_real_environments_and_prepared_data(self):
        # Every light config (configs/*_light.json); its data must be prepared.
        for path in sorted(ROOT.glob('configs/*_light.json')):
            cfg = json.loads(path.read_text()); task,h = cfg['task'],cfg['chunk']
            with self.subTest(task=task):
                data = np.load(DATA/f'{task}_h{h}.npz')
                meta = json.loads((DATA/f'{task}_h{h}.json').read_text())
                self.assertFalse(set(meta['episodes']['train']) & set(meta['episodes']['valid']))
                self.assertEqual(sha(DATA/f'{task}_h{h}.npz'),meta['data_sha256'])
                if 'horizon' in meta:
                    self.assertEqual(meta['horizon'],cfg['horizon'])
                env = Task(cfg)
                try:
                    adim = env.low.shape[0]
                    self.assertEqual(data['train_actions'].shape[1],h*adim)
                    s = env.reset(901)
                    ns = env.step(np.zeros(adim))
                    np.testing.assert_array_equal(s,env.reset(901))
                    np.testing.assert_array_equal(ns[0],env.step(np.zeros(adim))[0])
                    self.assertEqual(len(s)-1,data['train_states'].shape[1])
                finally: env.close()

    def test_short_real_training_and_reload(self):
        # Run on a compute node: actual BC and two RL updates, not performance evidence.
        for path in sorted(ROOT.glob('configs/*_light.json')):
            cfg = json.loads(path.read_text())
            cfg['bc'].update(hidden=16,layers=2,updates=2,batch_size=8)
            cfg.update(warmup_episodes=1,critic_warmup_updates=1,pretrain_updates=1,
                       online_steps=4,utd=1,batch_size=8,eval_episodes=1)
            cfg['learner'].update(hidden=16,flow_steps=2,train_flow_steps=2)
            cfg['learner']['dual'].update(correction_hidden=16,flow_every=1,flow_states=2,flow_samples=2)
            cfg['learner']['gated'].update(hidden=16,update_every=1)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                train_bc(cfg,root/'bc','cpu')
                for method in ('dsrl','dual','dual_aware','gated'):
                    train(cfg,root/'bc/flow.pt',root/method,'cpu',method,0)
                    state = torch.load(root/method/'learner.pt',weights_only=False)
                    base,_ = load_bc(root/'bc/flow.pt','cpu')
                    learner = make_learner(base,cfg['learner'],method)
                    learner.load_state_dict(state['learner'])
                    self.assert_evaluations_close(evaluate(cfg,base,learner,1,60000),
                                                 json.loads((root/method/'heldout.json').read_text()))
                for method in ('dual','dual_aware','gated'):
                    self.assertEqual(json.loads((root/'dsrl/warmup.json').read_text()),
                                     json.loads((root/method/'warmup.json').read_text()))


if __name__ == '__main__': unittest.main()
