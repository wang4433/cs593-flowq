"""Continuous-action flow BC, DSRL and dual RL on lightweight state benchmarks.

Reuses the existing DSRL update and DualLearner correction objective. No fake arm
or gripper dimensions. One replay row is a whole chunk with its actual gamma^n.
The config's horizon is a finite-horizon objective, encoded in learner states.
Tasks: PushT, or any Minari (D4RL) dataset with a bounded continuous action vector and
either goal-conditioned dict observations (observation + desired_goal) or plain vector
observations (config key 'dataset'). Rewards are multiplied by the config's
'reward_scale' (default 1) for learning only; evaluation reports environment returns.

Methods: 'dsrl' (noise steering of the frozen BC flow), 'dual' (DSRL plus a flow-velocity
correction, flowq/dual.py), 'dual_aware' (dual whose correction trains on the DSRL actor's
noise, so it improves the executed actions) and 'gated' (DSRL unchanged plus an action-space
correction that is applied only where both critics agree it helps; see GatedLearner).
"""
import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .dsrl import DSRLLearner, LatentActor, state_features
from .dual import DualLearner, ResidualFlow
from .flow import DTYPE, Flow, fingerprint, freeze, mlp, tensor
from .light_data import DATA, ROOT, dataset_id, features, minari_dataset, sha
from .rl import Critic


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def seed(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)


def provenance():
    return dict(source={p.name:sha(p) for p in (ROOT/'flowq').glob('*.py')},
                packages={p:importlib.metadata.version(p) for p in
                          ('torch','numpy','gymnasium','gymnasium-robotics','gym-pusht','mujoco','minari')})


class ContinuousLearner(DSRLLearner):
    def __init__(self, flow, cfg):
        frozen = flow.frozen_parameters() if hasattr(flow, 'frozen_parameters') else flow.parameters()
        if flow.hybrid or flow.training or any(p.requires_grad for p in frozen):
            raise ValueError('Expected frozen continuous base flow')
        self.flow, self.cfg, self.device = flow, cfg, flow.mean.device
        n, dim = flow.obs_dim+1, flow.continuous_dim
        net = dict(layers=cfg['layers'], layer_norm=cfg['layer_norm'])
        self.actor = LatentActor(n, dim, cfg['hidden'], mean_bound=cfg['actor_mean_bound'],
                                std_min=cfg['actor_std_min'], **net).to(self.device)
        self.action_critic = Critic(n, dim, cfg['hidden'], **net).to(self.device)
        self.noise_critic = Critic(n, dim, cfg['hidden'], **net).to(self.device)
        self.target = copy.deepcopy(self.action_critic).requires_grad_(False)
        for name, module in [('actor',self.actor), ('action',self.action_critic), ('noise',self.noise_critic)]:
            setattr(self, name+'_opt', torch.optim.Adam(module.parameters(), lr=cfg['lr']))
        self.updates = 0

    @torch.no_grad()
    def action_value(self, critic, states, actions):
        return critic(state_features(self.flow, states), actions).min(0).values


class ContinuousDual(DualLearner, ContinuousLearner):
    def __init__(self, base, cfg):
        self.dual, self.base = cfg['dual'], base
        d = self.dual
        ContinuousLearner.__init__(self, ResidualFlow(base, d['residual_bound'],
                                   d['correction_hidden'], d['correction_layers'], True), cfg)
        if d['demo_weight'] != 0:
            raise ValueError('This runner currently uses BC candidates without a demo anchor')
        self.demo_states = self.demo_targets = None
        self.init_correction_training()


class GatedLearner(ContinuousLearner):
    """DSRL, unchanged, plus a correction of its final action applied only where both critics agree.

    The noise actor and noise critic work on the frozen BC flow exactly as standalone DSRL, so the
    correction never changes the noise -> action map they learn (the dual flow correction does).
    Executed action for DSRL's a = decode_BC(s, z), z ~ actor:
        a' = clip(a + bound*tanh(r([s, a])), -1, 1)
        a' if min_i Q_i(s, a') > max_i Q_i(s, a) + margin, else a,
    i.e. only if the pessimistic value of the corrected action beats the optimistic value of DSRL's
    action; when the critics are unsure the method acts exactly like DSRL. r starts at zero (the
    gate is then closed everywhere) and is trained on the actions DSRL actually picks, to maximize
    min_i Q_i(s, a') (scaled by the batch's mean |Q|) minus l2 * |a' - a|^2. TD targets bootstrap
    with the executed (gated) next action; DSRL's noise-critic teacher stays Q(s, decode_BC(z)).
    Config block learner.gated: bound, hidden, layers, lr, l2, margin, update_every.
    """
    def __init__(self, base, cfg):
        ContinuousLearner.__init__(self, base, cfg)   # actor/critics initialized exactly as DSRL's
        g = self.gated = cfg['gated']
        if not (g['bound'] > 0 and g['update_every'] >= 1 and g['l2'] >= 0):
            raise ValueError('Invalid gated settings')
        n, dim = base.obs_dim+1, base.continuous_dim
        with torch.random.fork_rng(devices=[]):  # do not shift any later random stream
            self.residual = mlp(n+dim, dim, g['hidden'], g['layers'], cfg['layer_norm']).to(self.device)
        last = [m for m in self.residual.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)  # starts as DSRL
        self.residual_opt = torch.optim.Adam(self.residual.parameters(), lr=g['lr'])
        self.residual_updates, self.gate_counts, self.residual_metrics = 0, [0, 0], {}

    def correction(self, x, a):
        return self.gated['bound']*torch.tanh(self.residual(torch.cat([x, a], -1)))

    @torch.no_grad()
    def gated_action(self, states, a, count=False):
        """(executed actions, gate-open mask) for DSRL's actions a at states."""
        x = state_features(self.flow, states)
        adjusted = (a+self.correction(x, a)).clamp(-1, 1)
        better = self.action_critic(x, adjusted).min(0).values > self.action_critic(x, a).max(0).values+self.gated['margin']
        if count:
            self.gate_counts[0] += int(better.sum()); self.gate_counts[1] += len(better)
        return torch.where(better[:, None], adjusted, a), better

    def _steered(self, states):
        z = self.actor.sample(state_features(self.flow, states))
        return self.flow.decode(states, z, steps=self.cfg.get('train_flow_steps', self.cfg['flow_steps']))

    @torch.no_grad()
    def td_target(self, rewards, next_states, terminals, discounts=None):
        # As DSRLLearner.td_target, but the next action is the executed (gated) one.
        target = rewards.clone()
        active = terminals == 0
        if active.any():
            ns = next_states[active]
            a, _ = self.gated_action(ns, self._steered(ns))
            discount = self.cfg['gamma'] if discounts is None else discounts[active]
            target[active] += discount*self.action_value(self.target, ns, a)
        return target

    def update(self, batch, train_actor=True):
        metrics = super().update(batch, train_actor)
        if train_actor and self.updates % self.gated['update_every'] == 0:
            self.update_residual(batch[0].to(self.device))
        metrics.update(self.residual_metrics)
        return metrics

    def update_residual(self, states):
        with torch.no_grad():
            x = state_features(self.flow, states)
            a = self._steered(states)
        delta = self.correction(x, a)
        adjusted = (a+delta).clamp(-1, 1)
        self.action_critic.requires_grad_(False)
        try:
            q = self.action_critic(x, adjusted).min(0).values
        finally:
            self.action_critic.requires_grad_(True)
        loss = -q.mean()/q.abs().mean().detach().clamp_min(1e-6)+self.gated['l2']*(adjusted-a).square().sum(-1).mean()
        self._step(loss, self.residual_opt, self.residual, 'residual loss')
        self.residual_updates += 1
        with torch.no_grad():
            _, better = self.gated_action(states, a)
        self.residual_metrics = dict(residual_updates=self.residual_updates, residual_loss=loss.item(),
                                     residual_mean_abs=(adjusted-a).abs().mean().item(),
                                     gate_open_batch=better.to(DTYPE).mean().item())
        return self.residual_metrics

    def state_dict(self):
        state = super().state_dict()
        state.update(residual=self.residual.state_dict(), residual_optimizer=self.residual_opt.state_dict(),
                     residual_updates=self.residual_updates)
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.residual.load_state_dict(state['residual'])
        self.residual_opt.load_state_dict(state['residual_optimizer'])
        self.residual_updates = state['residual_updates']


def make_learner(base, cfg, method):
    if method == 'gated':
        return GatedLearner(base, cfg)
    if method == 'dual_aware':
        # Dual RL whose flow correction trains on the noise the DSRL actor actually uses
        # (dual.candidates='actor') instead of N(0, I) noise; otherwise identical to 'dual'.
        cfg = dict(cfg, dual=dict(cfg['dual'], candidates='actor'))
        method = 'dual'
    # Correction initialization must not shift the actor/critic initialization seed.
    state = torch.random.get_rng_state()
    learner = ContinuousDual(base, cfg) if method == 'dual' else ContinuousLearner(base, cfg)
    if method == 'dual':
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(state)
            reference = ContinuousLearner(base, cfg)
        for name in ('actor','action_critic','noise_critic','target'):
            getattr(learner,name).load_state_dict(getattr(reference,name).state_dict())
    return learner


class Task:
    def __init__(self, cfg):
        import gymnasium as gym
        self.cfg, self.t = cfg, 0
        if cfg['task'] == 'pusht':
            import gym_pusht  # registration
            self.env = gym.make('gym_pusht/PushT-v0', obs_type='state', render_mode=None,
                                max_episode_steps=cfg['horizon'])
        else:
            import gymnasium_robotics
            gym.register_envs(gymnasium_robotics)
            self.env = minari_dataset(dataset_id(cfg)).recover_environment(eval_env=True)
            if self.env.spec.max_episode_steps != cfg['horizon']:
                raise ValueError('Config horizon must match the dataset evaluation environment')
        self.low, self.high = self.env.action_space.low, self.env.action_space.high
        if self.low.ndim != 1 or not (np.isfinite(self.low).all() and np.isfinite(self.high).all()):
            raise ValueError('Expected a bounded continuous action vector')

    def observe(self, obs):
        return np.concatenate([features(self.cfg['task'], obs), [1-self.t/self.cfg['horizon']]])

    def reset(self, n):
        self.t = 0
        obs, _ = self.env.reset(seed=n)
        return self.observe(obs)

    def step(self, action):
        a = np.asarray(action)
        if a.shape != self.low.shape or not np.isfinite(a).all() or (np.abs(a)>1).any():
            raise ValueError('Invalid normalized action')
        native = self.low+(a+1)*.5*(self.high-self.low)
        obs, reward, terminated, truncated, info = self.env.step(native)
        self.t += 1
        # The env's own flag (PushT is_success; PointMaze, AntMaze, Adroit success). Envs without one
        # (e.g. locomotion, where termination means falling) never count as successes.
        success = bool(info.get('is_success', info.get('success', False)))
        return self.observe(obs), float(reward), bool(terminated or truncated or self.t >= self.cfg['horizon']), success

    def close(self):
        self.env.close()


class Replay:
    def __init__(self, n):
        self.rows = []
        self.rng = np.random.default_rng(n)

    def add(self, *row):
        self.rows.append(tuple(np.array(x, dtype=np.float64, copy=True) for x in row))

    def batch(self, size):
        ids = self.rng.integers(len(self.rows), size=size)
        return tuple(tensor(np.stack(x)) for x in zip(*(self.rows[i] for i in ids)))

    def digest(self):
        import hashlib
        h = hashlib.sha256()
        for row in self.rows:
            for x in row:
                h.update(x.tobytes())
        return h.hexdigest()


@torch.no_grad()
def act(flow, learner, s, g, steps, prior=False, *, chunk, gate=True):
    """One (chunk, action_dim) plan of normalized actions. For a GatedLearner with learned noise,
    gate=True executes the gated correction (the method); gate=False gives its plain DSRL action."""
    state = tensor(s)[None].to(flow.mean.device)
    if prior:
        z = torch.randn(1, flow.continuous_dim, dtype=DTYPE, generator=g).to(state.device)
    else:
        z = learner.actor.sample(state_features(flow, state), generator=g)
    a = flow.decode(state, z, steps)
    if gate and not prior and isinstance(learner, GatedLearner):
        a, _ = learner.gated_action(state, a, count=True)
    return a[0].cpu().numpy().reshape(chunk,-1)


def run_chunk(env, s, plan, gamma):
    total, raw, success = 0., 0., False
    for n, a in enumerate(plan, 1):
        ns, r, done, hit = env.step(a)
        total += gamma**(n-1)*r; raw += r; success |= hit
        if done:
            break
    return ns, total, done, gamma**n, n, raw, success


def evaluate(cfg, base, learner, episodes, start_seed):
    """Paired arms on the same starts and noise: bc (BC, prior noise); reshaped (dual only: corrected
    flow, prior noise); steer_only (gated only: its DSRL action, correction off); dsrl (the trained
    method: learned noise, plus the dual flow correction or the gated action correction)."""
    gated = isinstance(learner, GatedLearner)
    arms = [('bc',base,True,False), ('dsrl',learner.flow,False,True)]
    if learner.flow is not base:
        arms.insert(1,('reshaped',learner.flow,True,False))
    if gated:
        arms.insert(1,('steer_only',learner.flow,False,False))
    modules = (base,learner.flow,learner.actor,learner.action_critic,learner.noise_critic)+((learner.residual,) if gated else ())
    before = [fingerprint(m) for m in modules]
    result = {}
    for name, flow, prior, gate in arms:
        if gated:
            learner.gate_counts = [0, 0]
        env, rows = Task(cfg), []
        try:
            for ep in range(episodes):
                nseed = start_seed+ep
                s = env.reset(nseed)
                initial = s.tolist()
                g = torch.Generator().manual_seed(nseed+100000)
                done, ret, success, steps = False, 0., False, 0
                while not done:
                    plan = act(flow,learner,s,g,cfg['learner']['flow_steps'],prior,chunk=cfg['chunk'],gate=gate)
                    s, _, done, _, n, raw, hit = run_chunk(env,s,plan,cfg['learner']['gamma'])
                    ret += raw; steps += n; success |= hit
                rows.append(dict(seed=nseed,success=success,return_sum=ret,steps=steps,initial_state=initial))
        finally:
            env.close()
        result[name] = dict(success_rate=float(np.mean([r['success'] for r in rows])),
                            mean_return=float(np.mean([r['return_sum'] for r in rows])), episodes=rows)
        if gated and gate:
            # Decisions where the correction was executed (both critics agreed it helps).
            result[name]['gate_open'], result[name]['decisions'] = learner.gate_counts
    assert before == [fingerprint(m) for m in modules]
    for name in result:
        assert [e['initial_state'] for e in result[name]['episodes']] == [e['initial_state'] for e in result['bc']['episodes']]
    return result


def load_bc(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    f = Flow(ck['obs_dim'], ck['action_dim'], hidden=ck['hidden'], hybrid=False,
             max_velocity=6., layers=ck['layers'])
    f.load_state_dict(ck['flow'])
    return freeze(f.to(device)), ck


def train_bc(cfg, out, device):
    out.mkdir(parents=True, exist_ok=False)
    seed(0)
    data_path = DATA/f"{cfg['task']}_h{cfg['chunk']}.npz"
    data = np.load(data_path)
    s, a, vs, va = [tensor(data[k]).to(device) for k in ('train_states','train_actions','valid_states','valid_actions')]
    b = cfg['bc']
    f = Flow(s.shape[1], a.shape[1], hidden=b['hidden'], layers=b['layers'], hybrid=False,max_velocity=6.).to(device)
    with torch.no_grad():
        f.mean.copy_(s.mean(0)); f.std.copy_(s.std(0).clamp_min(.02))
    opt = torch.optim.Adam(f.parameters(),lr=b['lr'])
    history = []
    for step in range(1,b['updates']+1):
        i = torch.randint(len(s),(b['batch_size'],),device=device)
        loss = f.loss(s[i],a[i]); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(f.parameters(),10.,error_if_nonfinite=True); opt.step()
        if step % 500 == 0 or step == b['updates']:
            with torch.random.fork_rng(), torch.no_grad():
                torch.manual_seed(123)
                j = torch.randint(len(vs),(min(2048,len(vs)),),device=device)
                val = f.loss(vs[j],va[j]).item()
            row = dict(update=step,train_loss=loss.item(),valid_loss=val)
            history.append(row); print(json.dumps(row),flush=True)
    manifest = json.loads(data_path.with_suffix('.json').read_text())
    if sha(data_path) != manifest['data_sha256']:
        raise ValueError('Prepared dataset hash mismatch')
    torch.save(dict(schema='flowq.light_bc.v1', flow=f.state_dict(),obs_dim=s.shape[1],action_dim=a.shape[1],
                    hidden=b['hidden'],layers=b['layers'],config=cfg,data=manifest,provenance=provenance()),out/'flow.pt')
    write(out/'bc.json',dict(history=history,data=manifest,config=cfg,provenance=provenance()))


def train(cfg, flow_path, out, device, method, nseed):
    out.mkdir(parents=True,exist_ok=False)
    cfg = copy.deepcopy(cfg)
    seed(nseed)
    base, ck = load_bc(flow_path,device)
    if ck['config']['task'] != cfg['task'] or ck['config']['chunk'] != cfg['chunk']:
        raise ValueError('BC task/chunk mismatch')
    learner = make_learner(base,cfg['learner'],method)
    # Same update RNG starts for both methods; extra dual updates will consume it later.
    seed(nseed+10)
    replay = Replay(nseed+1)
    frozen = fingerprint(base)
    write(out/'config.json',dict(config=cfg,seed=nseed,method=method,flow_sha256=sha(flow_path),provenance=provenance()))
    env = Task(cfg)
    if base.continuous_dim != cfg['chunk']*env.low.shape[0]:
        raise ValueError('BC action size does not match chunk x environment action size')
    # Learning-only reward scale (exact no-op at the default 1).
    scale = float(cfg.get('reward_scale', 1.))
    if not scale > 0:
        raise ValueError('reward_scale must be positive')
    g = torch.Generator().manual_seed(nseed+100)
    warmsteps = 0
    try:
        for ep in range(cfg['warmup_episodes']):
            s, done = env.reset(nseed+1000+ep), False
            while not done:
                plan = act(base,learner,s,g,cfg['learner']['flow_steps'],True,chunk=cfg['chunk'])
                ns,r,done,discount,n,_,_ = run_chunk(env,s,plan,cfg['learner']['gamma'])
                replay.add(s,plan.flatten(),scale*r,ns,done,discount); s = ns; warmsteps += n
        warmup_hash = replay.digest()
        write(out/'warmup.json',dict(steps=warmsteps,transitions=len(replay.rows),sha256=warmup_hash))
        with (out/'updates.jsonl').open('w') as log:
            def update(actor):
                m = learner.update(replay.batch(cfg['batch_size']),train_actor=actor)
                if learner.updates % 50 == 0 or learner.updates == 1:
                    log.write(json.dumps(dict(update=learner.updates,**m),allow_nan=False)+'\n'); log.flush()
            for _ in range(cfg['critic_warmup_updates']): update(False)
            for _ in range(cfg['pretrain_updates']): update(True)
            online, decisions, ep, ep_return, ep_success = 0,0,0,0.,False
            s = env.reset(nseed+200000)
            while online < cfg['online_steps']:
                plan = act(learner.flow,learner,s,g,cfg['learner']['flow_steps'],chunk=cfg['chunk'])
                ns,r,done,discount,n,raw,hit = run_chunk(env,s,plan,cfg['learner']['gamma'])
                replay.add(s,plan.flatten(),scale*r,ns,done,discount); s = ns
                online += n; decisions += 1; ep_return += raw; ep_success |= hit
                for _ in range(cfg['utd']): update(True)
                if done:
                    print(json.dumps(dict(online_steps=online,episode=ep,return_sum=ep_return,success=ep_success)),flush=True)
                    ep += 1; ep_return,ep_success = 0.,False
                    s = env.reset(nseed+200000+ep)
        assert fingerprint(base) == frozen
        assert learner.updates == cfg['critic_warmup_updates']+cfg['pretrain_updates']+decisions*cfg['utd']
        checkpoint = dict(schema='flowq.light_rl.v1',config=cfg,seed=nseed,method=method,
                          learner=learner.state_dict(),flow_sha256=sha(flow_path),provenance=provenance())
        torch.save(checkpoint,out/'learner.pt')
        ev = evaluate(cfg,base,learner,cfg['eval_episodes'],60000)
        write(out/'heldout.json',ev)
        write(out/'summary.json',dict(config=cfg,method=method,seed=nseed,online_steps=online,
              warmup_steps=warmsteps,warmup_sha256=warmup_hash,updates=learner.updates,
              flow_updates=getattr(learner,'flow_updates',0),frozen_unchanged=True,evaluation=ev))
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['bc','train','eval'])
    p.add_argument('--config',required=True); p.add_argument('--out',required=True)
    p.add_argument('--flow'); p.add_argument('--checkpoint')
    p.add_argument('--method',choices=['dsrl','dual','dual_aware','gated'],default='dsrl'); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cuda'); p.add_argument('--threads',type=int,default=1)
    a = p.parse_args(); torch.set_num_threads(a.threads)
    cfg = json.loads(Path(a.config).read_text()); out = Path(a.out)
    if a.command == 'bc': train_bc(cfg,out,a.device)
    elif a.command == 'train': train(cfg,a.flow,out,a.device,a.method,a.seed)
    else:
        ck = torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        if ck['schema'] != 'flowq.light_rl.v1' or ck['flow_sha256'] != sha(a.flow) or ck['config'] != cfg:
            raise ValueError('Checkpoint contract mismatch')
        base,_ = load_bc(a.flow,a.device)
        learner = make_learner(base,cfg['learner'],ck['method']); learner.load_state_dict(ck['learner'])
        if out.exists(): raise FileExistsError(out)
        write(out,evaluate(cfg,base,learner,cfg['eval_episodes'],60000))


if __name__ == '__main__': main()
