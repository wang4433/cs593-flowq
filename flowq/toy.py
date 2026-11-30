"""Toy test bed for chunk DSRL / dual RL where every action's true value is known (no simulator).

Task: each episode draws a 2-D context c; the agent emits one 6-D arm command (chunk H = 1,
plus an ignored gripper command) and succeeds when it lands within ``radius`` of a target
a*(c). With horizon 1 the return is 4 on success and -1 on failure (Square's 5*raw - 1).

Demonstrations are a*(c) + w(c)*offset*u + noise*N(0, I), with w ramping from 0 to 1 along c0:
  easy (c0 < ramp[0]): centred on the target; misses come from the spread alone, which
                       noise steering can remove.
  hard (c0 > ramp[1]): consistently off target by ``offset`` (3.5 noise widths); BC only
                       hits in its tail, like a rare-success stage.

Training is flowq.chunk_rl.train unchanged (same learners, replay, warmup, evaluation), with
ToyTask plugged in. ``oracle`` arms replace the action critic by the exact value
5*success - 1 wherever the learners query it (noise-critic teacher, correction weights),
separating limits of the design from critic errors. ``summarize`` reports success by region
and, per final learner, the critic's ranking of BC candidates and the success rate of the
correction's own target under the true and the learned values.

  python -m flowq.toy bc --config configs/toy.json --out runs/toy/bc
  python -m flowq.toy train --config configs/toy.json --arm dual_klcap --seed 0 \
      --flow runs/toy/bc/flow.pt --out runs/toy/dual_klcap_s0
  python -m flowq.toy summarize --config configs/toy.json --dir runs/toy
"""
import argparse
import copy
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import chunk_rl
from .chunk import ChunkFlow, save as save_chunk_flow
from .dsrl import state_features
from .dual import capped_weights
from .flow import DTYPE, finite, freeze, rk4, tensor
from .runner import write_json

REGIONS = ('easy', 'mid', 'hard')


class ToyProblem:
    """Contexts, targets, demonstrations and the success test (numpy and torch)."""
    def __init__(self, p):
        self.p, self.dim = p, p['context_dim']
        self.W = np.random.default_rng(p['target_seed']).normal(size=(6, self.dim))
        self.u = np.ones(6)/math.sqrt(6)

    def context(self, seed):
        return np.random.default_rng(seed).uniform(-1, 1, self.dim)

    def target(self, c):
        return self.p['target_scale']*np.tanh(c @ self.W.T)

    def offset_weight(self, c):
        lo, hi = self.p['offset_ramp']
        return np.clip((c[..., 0]-lo)/(hi-lo), 0, 1)

    def region(self, c):
        lo, hi = self.p['offset_ramp']
        return 'easy' if c[0] < lo else 'hard' if c[0] > hi else 'mid'

    def success(self, c, a):
        return np.linalg.norm(a-self.target(c), axis=-1) < self.p['radius']

    def success_torch(self, c, a):
        target = self.p['target_scale']*torch.tanh(c @ torch.as_tensor(self.W.T, dtype=c.dtype, device=c.device))
        return (a-target).norm(dim=-1) < self.p['radius']

    def demos(self, n, seed):
        rng = np.random.default_rng(seed)
        c = rng.uniform(-1, 1, (n, self.dim))
        a = (self.target(c)+self.offset_weight(c)[:, None]*self.p['offset']*self.u
             + self.p['noise']*rng.normal(size=(n, 6)))
        if np.abs(a).max() >= .95:
            raise ValueError('Toy demonstrations too close to the action bound')
        return c, a


class ToyTask:
    """flowq.env.Task interface: observation = context + time remaining; gripper ignored."""
    def __init__(self, cfg, metadata=None):
        if metadata is not None and metadata != cfg['toy']:
            raise ValueError('Toy environment differs from the one the BC flow was trained on')
        self.cfg, self.problem, self.t, self.c = cfg, ToyProblem(cfg['toy']), 0, None

    def observation(self):
        return np.concatenate([self.c, [1-self.t/self.cfg['horizon']]]).astype(np.float64)

    def reset(self, seed):
        self.t, self.c = 0, self.problem.context(seed)
        return self.observation()

    def step(self, a):
        a = np.asarray(a, dtype=np.float64)
        if a.shape != (7,) or not np.isfinite(a).all() or np.any(np.abs(a[:6]) >= 1) or a[-1] not in (-1, 0, 1):
            raise ValueError('Invalid executed hybrid action')
        self.t += 1
        success = bool(self.problem.success(self.c, a[:6]))
        timeout = self.t >= self.cfg['horizon']
        reward = self.cfg['reward_scale']*float(success)+self.cfg['reward_bias']
        return self.observation(), reward, success or timeout, dict(success=success, timeout=timeout,
                                                                     raw_reward=float(success))

    def close(self):
        pass


def by_region(problem, contexts, hits):
    rows = {r: [0, 0] for r in REGIONS+('all',)}
    for c, h in zip(contexts, hits):
        for r in (problem.region(c), 'all'):
            rows[r][0] += int(h); rows[r][1] += 1
    return {r: dict(successes=k, n=n, rate=k/n if n else None) for r, (k, n) in rows.items()}


def train_bc(cfg, out):
    """Chunk-1 flow BC on toy demonstrations, saved in flowq.chunk's checkpoint format."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    b, problem = cfg['bc'], ToyProblem(cfg['toy'])
    np.random.seed(b['seed']); torch.manual_seed(b['seed']); torch.set_num_threads(1)
    start = time.perf_counter()
    c, a = problem.demos(b['demos'], b['seed'])
    s = tensor(c)
    actions = tensor(np.concatenate([a, -np.ones((len(a), 1))], 1))[:, None, :]  # gripper always open
    flow = ChunkFlow(problem.dim, 1, b['hidden'], b['layers'], cfg.get('flow_max_velocity'))
    flow.mean.copy_(s.mean(0)); flow.std.copy_(s.std(0))
    opt = torch.optim.Adam(flow.parameters(), lr=b['lr'])
    logs = []
    for step in range(1, b['updates']+1):
        i = torch.randint(len(s), (b['batch_size'],))
        loss, fm, ce = flow.loss(s[i], actions[i], cfg['boundary_epsilon'])
        finite(loss, 'BC loss'); opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0 or step == b['updates']:
            logs.append(dict(step=step, fm=fm.item(), gripper_ce=ce.item()))
            print(json.dumps(logs[-1]), flush=True)
    freeze(flow)
    # The BC policy on the held-out contexts the RL evaluations use (fresh noise per context).
    ec = np.stack([problem.context(cfg['dsrl']['eval_seed']+i) for i in range(cfg['dsrl']['eval_episodes'])])
    plan = flow.sample(tensor(ec), cfg['dsrl']['flow_steps'], torch.Generator().manual_seed(b['seed']+1))
    out.mkdir(parents=True)
    save_chunk_flow(flow, cfg, dict(env=copy.deepcopy(cfg['toy']), train_demos=[]), b['updates'], out/'flow.pt')
    report = dict(demos=by_region(problem, c, problem.success(c, a)),
                  bc_policy=by_region(problem, ec, problem.success(ec, plan[:, 0, :6].numpy())),
                  updates=logs, seconds=time.perf_counter()-start)
    write_json(out/'bc.json', report)
    print(json.dumps({k: {r: v['rate'] for r, v in report[k].items()} for k in ('demos', 'bc_policy')}), flush=True)


def arm_config(cfg, arm, seed):
    """Square-format run config: shared settings, the arm's dual rule, oracle flag, seed."""
    spec = cfg['arms'][arm]
    run = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in ('arms', 'dual')}
    run['dsrl'] = dict(run['dsrl'], seed=seed)
    if spec.get('dual') is not None:
        run['dsrl']['dual'] = dict(cfg['dual'], **spec['dual'])
    run['arm'], run['oracle'] = arm, bool(spec.get('oracle', False))
    return run


def oracle_factory(problem, run):
    """make_learner whose action-critic queries return the exact one-step value."""
    if run['horizon'] != 1:
        raise ValueError('The exact action value is only implemented for one-step episodes')
    make = chunk_rl.make_learner

    def make_oracle(base, learner_cfg, demos=None):
        learner = make(base, learner_cfg, demos)
        learned = learner.action_value

        def action_value(critic, states, arm):
            if critic is learner.action_critic or critic is learner.target:
                hit = problem.success_torch(states[:, :problem.dim], arm).to(states.dtype)
                return run['reward_scale']*hit+run['reward_bias']
            return learned(critic, states, arm)
        learner.action_value = action_value
        return learner
    return make_oracle


def train_arm(cfg, arm, seed, flow_path, out):
    run = arm_config(cfg, arm, seed)
    original = chunk_rl.make_learner
    if run['oracle']:
        chunk_rl.make_learner = oracle_factory(ToyProblem(run['toy']), run)
    try:
        return chunk_rl.train(run, flow_path, out, env_factory=ToyTask, device='cpu')
    finally:
        chunk_rl.make_learner = original


@torch.no_grad()
def diagnose(problem, run, checkpoint, flow_path, n):
    """Final learner on n held-out contexts x M fresh BC candidates (the correction's inputs)."""
    _, base, _, learner = chunk_rl.load_checkpoint(checkpoint, flow_path)
    d = run['dsrl']; dual = d.get('dual'); m = dual['flow_samples'] if dual else 32
    c = np.stack([problem.context(d['eval_seed']+i) for i in range(n)])
    regions = np.array([problem.region(x) for x in c])
    states = tensor(np.concatenate([c, np.ones((n, 1))], 1))
    rep = states.repeat_interleave(m, 0)
    torch.manual_seed(12345)
    z = torch.randn(len(rep), base.dim, dtype=DTYPE)
    arm = torch.tanh(rk4(lambda t, x: base.velocity(t, x, rep), z, 0, 1, d.get('train_flow_steps', d['flow_steps'])))
    hit = problem.success_torch(rep[:, :problem.dim], arm).to(DTYPE).reshape(n, m)
    q = learner.action_value(learner.action_critic, rep, arm).reshape(n, m)
    true_q = run['reward_scale']*hit+run['reward_bias']

    def weights(values):
        cap = learner.current_kl_cap()
        if cap is None:
            return torch.softmax(values/learner.flow_tau, -1)
        return capped_weights(values, cap, dual.get('tau_min', .01), dual.get('tau_max', 100.))[0]
    actor = learner.actor.distribution(state_features(base, states))
    # Pairwise ranking accuracy within states holding both hits and misses (0.5 = chance).
    pairs = hit[:, :, None]*(1-hit[:, None, :])
    agree = (pairs*(q[:, :, None] > q[:, None, :])).sum((1, 2))
    out = {}
    for r in REGIONS+('all',):
        k = torch.as_tensor(regions == r) if r != 'all' else torch.ones(n, dtype=torch.bool)
        if not k.any():
            continue
        mixed = k & (pairs.sum((1, 2)) > 0)
        row = dict(states=int(k.sum()), candidate_hit=hit[k].mean().item(), any_of_m_hit=hit[k].amax(1).mean().item(),
                   critic_top1_hit=hit[k].gather(1, q[k].argmax(1, keepdim=True)).mean().item(),
                   critic_rank_accuracy=(agree[mixed]/pairs[mixed].sum((1, 2))).mean().item() if mixed.any() else None,
                   latent_mean_norm=actor.mean[k].norm(dim=-1).mean().item(), latent_std=actor.scale[k].mean().item())
        if dual is not None:
            row['target_hit_true_q'] = (weights(true_q[k])*hit[k]).sum(1).mean().item()
            row['target_hit_learned_q'] = (weights(q[k])*hit[k]).sum(1).mean().item()
        out[r] = row
    return dict(candidates_per_state=m, regions=out)


def summarize(cfg, root, diag_states):
    problem, root = ToyProblem(cfg['toy']), Path(root)
    bc = json.loads((root/'bc'/'bc.json').read_text())
    pct = lambda v: '   -  ' if v is None else f'{100*v:5.1f}%'
    print('Success by region: easy / mid / hard / all')
    for key, label in (('demos', 'demonstrations'), ('bc_policy', 'BC flow (bc.json check)')):
        print(f'  {label:34}' + ' '.join(pct(bc[key][r]['rate']) for r in REGIONS+('all',)))
    finals, curves, diags, corrections, shown_bc = {}, {}, {}, {}, False
    for path in sorted(glob.glob(str(root/'*_s*'/'summary.json'))):
        d = Path(path).parent
        run = json.loads((d/'config.json').read_text())
        evs = json.loads((d/'evaluations.json').read_text())
        for method in ('bc', 'reshaped', 'dsrl'):
            if method in evs[-1]:
                eps = evs[-1][method]['episodes']
                acc = finals.setdefault((run['arm'], method), [[], []])
                acc[0] += [problem.context(e['seed']) for e in eps]; acc[1] += [e['success'] for e in eps]
        for ev in evs:
            eps = ev['dsrl']['episodes']
            curves.setdefault(run['arm'], {}).setdefault(ev['online_env_steps'], []).append(
                by_region(problem, [problem.context(e['seed']) for e in eps], [e['success'] for e in eps]))
        diags.setdefault(run['arm'], []).append(diagnose(problem, run, d/'chunk_rl.pt', root/'bc'/'flow.pt', diag_states))
        if run['dsrl'].get('dual') is not None:
            corrections.setdefault(run['arm'], []).append(json.loads((d/'updates.jsonl').read_text().splitlines()[-1]))
    print('\nFinal held-out evaluation, pooled over seeds (bc = frozen BC; reshaped = correction only,'
          ' prior noise; dsrl = learned noise through the run\'s flow):')
    for (arm, method), (cs, hits) in sorted(finals.items(), key=lambda kv: (kv[0][1] != 'bc', kv[0])):
        if method == 'bc':
            if shown_bc:
                continue
            shown_bc, arm = True, 'all runs'
        rows = by_region(problem, cs, hits)
        print(f'  {arm:18} {method:9} ' + ' '.join(pct(rows[r]['rate']) for r in REGIONS+('all',))
              + f'   (n={rows["all"]["n"]})')
    print('\nLearning curve of the steered policy (dsrl arm), mean over seeds: hard / all')
    for arm, points in sorted(curves.items()):
        print(f'  {arm:18} ' + '  '.join(
            f'{k:>6}: {pct(np.mean([p["hard"]["rate"] for p in v]))}/{pct(np.mean([p["all"]["rate"] for p in v]))}'
            for k, v in sorted(points.items())))
    print(f'\nFinal learners on {diag_states} held-out contexts x M fresh BC candidates, mean over seeds:')
    keys = ('candidate_hit', 'any_of_m_hit', 'critic_top1_hit', 'critic_rank_accuracy', 'target_hit_true_q',
            'target_hit_learned_q', 'latent_mean_norm', 'latent_std')
    print('  arm                region ' + ' '.join(f'{k:>20}' for k in keys))
    for arm, runs in sorted(diags.items()):
        for r in REGIONS+('all',):
            vals = [[x['regions'][r].get(k) for x in runs if r in x['regions']] for k in keys]
            vals = [[u for u in v if u is not None] for v in vals]
            cells = [f'{np.mean(v):.3f}' if v else '-' for v in vals]
            print(f'  {arm:18} {r:6} ' + ' '.join(f'{c:>20}' for c in cells))
    print('\nCorrection at the last logged update, mean over seeds:')
    for arm, rows in sorted(corrections.items()):
        print(f'  {arm:18} ' + ' '.join(f'{k}={np.mean([u[k] for u in rows]):.4g}' for k in (
            'flow_tau', 'flow_kl_cap', 'flow_weight_kl', 'flow_weight_ess', 'flow_displacement_mean',
            'flow_displacement_max') if all(u.get(k) is not None for u in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('bc')
    b.add_argument('--config', required=True)
    b.add_argument('--out', required=True)
    t = sub.add_parser('train')
    t.add_argument('--config', required=True)
    t.add_argument('--arm', required=True)
    t.add_argument('--seed', type=int, required=True)
    t.add_argument('--flow', required=True)
    t.add_argument('--out', required=True)
    s = sub.add_parser('summarize')
    s.add_argument('--config', required=True)
    s.add_argument('--dir', required=True)
    s.add_argument('--diag-states', type=int, default=1000)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.command == 'bc':
        train_bc(cfg, args.out)
    elif args.command == 'train':
        train_arm(cfg, args.arm, args.seed, args.flow, args.out)
    else:
        summarize(cfg, args.dir, args.diag_states)


if __name__ == '__main__':
    main()
