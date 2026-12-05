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
noise, so it improves the executed actions), 'gated' (DSRL unchanged plus an action-space
correction that is applied only where both critics agree it helps; see GatedLearner) and 'joint'
(one network both chooses the noise and corrects the flow, trained by one objective; see JointLearner)
and 'joint_sde' (a stochastic generation chain: learned initial noise and stochastic, corrected flow
steps, both credited by the same advantage-weighted chain likelihood; see JointSDELearner) and 'two_stage'
(DSRL's noise actor plus a bounded action correction that is trained toward, and executed only on, improvements
both critics verify; see TwoStageLearner).
"""
import argparse
import copy
import importlib.metadata
import json
import math
import multiprocessing
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .dsrl import DSRLLearner, LatentActor, state_features
from .dual import DualLearner, ResidualFlow, capped_weights
from .flow import DTYPE, Flow, finite, fingerprint, freeze, mlp, rk4, tensor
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


def rk4_cost(field, x, start, stop, steps):
    """Differentiable RK4 of dx/dt = v together with a running cost de/dt = c; field(t, x) -> (v, c).
    Returns (x(stop), e(stop)) with e(start) = 0."""
    h = (stop-start)/steps
    e = torch.zeros_like(x[:, :1])
    for i in range(steps):
        t = start+i*h
        v1, c1 = field(t, x)
        v2, c2 = field(t+h/2, x+h*v1/2)
        v3, c3 = field(t+h/2, x+h*v2/2)
        v4, c4 = field(t+h, x+h*v3)
        x = x+h*(v1+2*v2+2*v3+v4)/6
        e = e+h*(c1+2*c2+2*c3+c4)/6
    return x, e[:, 0]


class JointLearner(ContinuousLearner):
    """One network both chooses the noise and corrects the frozen BC flow; one objective trains it.

    A single velocity network u(s, x, t), t in [-1, 1], drives one ODE from fresh noise eps ~ N(0, I):
        t in [-1, 0]:  dx/dt = m*tanh(u)                 noise stage: moves eps to the noise z the flow decodes
        t in [0, 1]:   dx/dt = v_BC(s, x, t) + r*tanh(u)  action stage: bounded correction of the BC flow
    and the executed action is tanh(x(1)). u starts at zero, i.e. exactly the BC policy. The network is
    trained, by backpropagation through the ODE, to minimize
        E_{s, eps}[ -min_i Q_i(s, a) + beta * 1/2 * int ||c||^2 dt ],
    where c is the deviation from the BC path (m*tanh(u) in the noise stage, r*tanh(u) in the action
    stage). The critic judges the executed action and its gradient reaches both stages: the noise stage
    learns which noise is good given the correction, and the correction learns on the actions the chosen
    noise actually produces. beta is the config's kl_beta: for a constant noise shift mu the noise-stage
    cost is 1/2 |mu|^2, DSRL's KL term for the same shift. The action critic is trained by TD with next
    actions from the same ODE; there is no noise actor and no noise critic.
    Config block learner.joint: hidden, layers, lr, noise_bound (m), residual_bound (r), noise_steps (RK4
    steps of the noise stage; the action stage uses train_flow_steps in training, flow_steps when acting).
    """
    def __init__(self, base, cfg):
        ContinuousLearner.__init__(self, base, cfg)   # critics initialized exactly as DSRL's
        self.actor = self.noise_critic = self.actor_opt = self.noise_opt = None   # unused by this method
        j = self.joint_cfg = cfg['joint']
        if not (j['noise_bound'] > 0 and j['residual_bound'] > 0 and j['noise_steps'] >= 1):
            raise ValueError('Invalid joint settings')
        n, self.dim = base.obs_dim+1, base.continuous_dim
        with torch.random.fork_rng(devices=[]):  # do not shift any later random stream
            self.joint = mlp(n+self.dim+1, self.dim, j['hidden'], j['layers'], cfg['layer_norm']).to(self.device)
        last = [m for m in self.joint.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)   # u = 0: exactly the BC policy
        self.joint_opt = torch.optim.Adam(self.joint.parameters(), lr=j['lr'])
        self.joint_metrics = {}

    def path(self, states, eps, steps, noise_stage=True, action_stage=True):
        """(actions, noise-stage cost, action-stage cost) per state; differentiable unless under no_grad.
        noise_stage=False feeds eps to the flow unchanged; action_stage=False decodes with the BC flow."""
        j, x = self.joint_cfg, state_features(self.flow, states)
        zero = torch.zeros(len(states), dtype=eps.dtype, device=eps.device)

        def u(t, y):
            return self.joint(torch.cat([x, y, torch.full_like(y[:, :1], t)], -1))

        def noise_field(t, y):
            c = j['noise_bound']*torch.tanh(u(t, y))
            return c, .5*c.square().sum(-1, keepdim=True)

        def action_field(t, y):
            v = self.flow.velocity(t, y, states)
            if not action_stage:
                return v, torch.zeros_like(y[:, :1])
            c = j['residual_bound']*torch.tanh(u(t, y))
            return v+c, .5*c.square().sum(-1, keepdim=True)

        z, noise_cost = rk4_cost(noise_field, eps, -1., 0., j['noise_steps']) if noise_stage else (eps, zero)
        y, action_cost = rk4_cost(action_field, z, 0., 1., steps)
        finite(y, 'joint ODE solution')
        a = torch.tanh(y)
        if (a.abs() >= 1).any():
            raise FloatingPointError('Floating-point tanh saturation')
        return a, noise_cost, action_cost

    @torch.no_grad()
    def decode(self, states, eps, steps, noise_stage=True, action_stage=True):
        return self.path(states, eps, steps, noise_stage, action_stage)[0]

    def noise(self, states):
        return torch.randn(len(states), self.dim, dtype=states.dtype, device=states.device)

    @torch.no_grad()
    def td_target(self, rewards, next_states, terminals, discounts=None):
        # As DSRLLearner.td_target, with the next action from the joint policy.
        target = rewards.clone()
        active = terminals == 0
        if active.any():
            ns = next_states[active]
            a = self.decode(ns, self.noise(ns), self.cfg.get('train_flow_steps', self.cfg['flow_steps']))
            discount = self.cfg['gamma'] if discounts is None else discounts[active]
            target[active] += discount*self.action_value(self.target, ns, a)
        return target

    def update(self, batch, train_actor=True):
        batch = [v.to(self.device, non_blocking=True) for v in batch]
        states, actions, rewards, next_states, terminals = batch[:5]
        x = state_features(self.flow, states)
        target = self.td_target(rewards, next_states, terminals, batch[5] if len(batch) > 5 else None)
        action_loss = (self.action_critic(x, actions)-target).square().mean()
        self._step(action_loss, self.action_opt, self.action_critic, 'action critic loss')
        if train_actor:
            self.action_critic.requires_grad_(False)
            try:
                a, noise_cost, action_cost = self.path(states, self.noise(states),
                                                       self.cfg.get('train_flow_steps', self.cfg['flow_steps']))
                q = self.action_critic(x, a).min(0).values
                loss = (self.cfg['kl_beta']*(noise_cost+action_cost)-q).mean()
                self._step(loss, self.joint_opt, self.joint, 'joint policy loss')
            finally:
                self.action_critic.requires_grad_(True)
            self.joint_metrics = dict(joint_loss=loss.item(), joint_q=q.mean().item(),
                                      noise_cost=noise_cost.mean().item(), action_cost=action_cost.mean().item())
        with torch.no_grad():
            for target_p, p in zip(self.target.parameters(), self.action_critic.parameters()):
                target_p.lerp_(p, self.cfg['tau'])
        self.updates += 1
        return dict(action_critic_loss=action_loss.item(), td_target_mean=target.mean().item(), **self.joint_metrics)

    def state_dict(self):
        return dict(joint=self.joint.state_dict(), action_critic=self.action_critic.state_dict(),
                    target=self.target.state_dict(), joint_optimizer=self.joint_opt.state_dict(),
                    action_optimizer=self.action_opt.state_dict(), updates=self.updates)

    def load_state_dict(self, state):
        for name in ('joint', 'action_critic', 'target'):
            getattr(self, name).load_state_dict(state[name])
        self.joint_opt.load_state_dict(state['joint_optimizer'])
        self.action_opt.load_state_dict(state['action_optimizer'])
        self.updates = state['updates']


class JointSDELearner(ContinuousLearner):
    """A stochastic generation chain whose initial noise and transitions are credited by the same rollouts.

        p(x_{0:K} | s) = pi_w(x_0 | s) * prod_k p_theta(x_{k+1} | x_k, s, k),   a = tanh(x_K)
        pi_w            = DSRL's Gaussian noise actor (initialized exactly as DSRL's)
        p_theta(.|x_k)  = N(x_k + h*(b_k + r*tanh(g_theta(s, x_k, t_k))), sigma_k^2 h I),  t_k = k/K, h = 1/K
        b_k             = v_BC + sigma_k^2/2 * score_BC,  score_BC = (t v_BC - x)/(1 - t)
        sigma_k         = sigma_max * (1 - t_k)
    b is the drift of the SDE that keeps the frozen BC flow's marginals (the score of a linear-interpolant
    flow follows from its velocity; the 1/(1-t) is cancelled by sigma's (1-t)^2), so with x_0 ~ N(0, I) and
    g = 0 the chain samples BC's distribution up to discretization and the BC network's velocity bound.
    Update, off-policy and without environment steps: for every replay state sample M chains, score their
    final actions with the action critic, A_j = Q_j - mean_j Q (per-state baseline), and minimize
        -mean[A_j * (log pi_w(x_0) + sum_k log p_theta(x_{k+1} | x_k))]
        + beta * (KL(pi_w || N(0, I)) + sum_k h |r tanh(g_k)|^2 / (2 sigma_k^2)),
    The implemented estimator credits each decision with Q minus downstream conditional KL,
    uses a leave-one-out baseline, and retains the direct conditional-KL derivatives.
    This includes the effect of steering on which costly intermediate states are visited.
    It never differentiates the critic in the action. Regularization uses the KL of
    the noise actor to the prior and the per-step Gaussian KL of each corrected transition to BC's.
    beta is the config's kl_beta. The action critic is trained by TD with next actions from the same chain.
    With joint_sde.regularized_critic (method 'joint_sde_reg') the TD target is regularized (Geist et al., 2019):
        y = r + gamma (Q_target(s', a') - beta (KL(pi_w(.|s') || N(0, I)) + sum_k h |c_k|^2 / (2 sigma_k^2))),
    with (a', its chain) one sample of the generation chain at s', so the critic and the actor share the objective
    V(s) = E[Q(s, a)] - beta R(s), and the critic also accounts for the future cost of steering and denoising.
    With joint_sde.slow_critic_tau (method 'joint_sde_slow', tau 0.0005) the actor and correction score their chains
    with a slowly averaged copy of the action critic (copied from it at the first actor update, then
    Polyak-averaged with that rate), so the critic's preferences stay fixed long enough for the actor to follow
    them; the critic itself trains as before.
    Config block learner.joint_sde: hidden, layers, lr (correction network), residual_bound (r), sigma_max,
    samples (M). The noise actor keeps DSRL's settings (hidden, layers, lr, mean bound, std floor).
    """
    def __init__(self, base, cfg):
        ContinuousLearner.__init__(self, base, cfg)   # noise actor and critics initialized exactly as DSRL's
        self.noise_critic = self.noise_opt = None     # unused by this method
        j = self.sde = cfg['joint_sde']
        if not (j['residual_bound'] > 0 and j['sigma_max'] > 0 and j['samples'] >= 2):
            raise ValueError('Invalid joint_sde settings')
        if type(j.get('regularized_critic', False)) is not bool:
            raise ValueError('joint_sde.regularized_critic must be true or false')
        self.slow_critic, self.slow_synced = None, False
        if j.get('slow_critic_tau') is not None:
            if not 0 < j['slow_critic_tau'] <= 1:
                raise ValueError('joint_sde.slow_critic_tau must lie in (0, 1]')
            self.slow_critic = copy.deepcopy(self.action_critic).requires_grad_(False)
        n, self.dim = base.obs_dim+1, base.continuous_dim
        with torch.random.fork_rng(devices=[]):  # do not shift any later random stream
            self.correction = mlp(n+self.dim+1, self.dim, j['hidden'], j['layers'], cfg['layer_norm']).to(self.device)
        last = [m for m in self.correction.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)   # g = 0: BC's transitions
        self.correction_opt = torch.optim.Adam(self.correction.parameters(), lr=j['lr'])
        self.sde_metrics = {}

    def steps(self):
        return self.cfg.get('train_flow_steps', self.cfg['flow_steps'])

    def correct(self, x, y, t):
        """Bounded drift correction r*tanh(g(s, x_k, t_k)); x = state features."""
        return self.sde['residual_bound']*torch.tanh(self.correction(torch.cat([x, y, torch.full_like(y[:, :1], t)], -1)))

    @torch.no_grad()
    def chain(self, states, x0, steps, correct=True, generator=None, with_cost=False):
        """Sampled chain [x_0..x_K] and BC drift means [x_k + h b_k] (k < K); with_cost adds the chain's
        transition KL sum_k h |c_k|^2 / (2 sigma_k^2). Step noise from `generator` (CPU, for paired
        evaluation) or the global stream."""
        x, h = state_features(self.flow, states), 1./steps
        xs, base_means, y = [x0], [], x0
        cost = torch.zeros_like(x0[:, 0])
        for k in range(steps):
            t = k*h
            v = self.flow.velocity(t, y, states)
            sigma = self.sde['sigma_max']*(1-t)
            base_mean = y+h*(v+.5*sigma**2*(t*v-y)/(1-t))
            if correct:
                c = self.correct(x, y, t)
                mean = base_mean+h*c
                cost = cost+h*c.square().sum(-1)/(2*sigma**2)
            else:
                mean = base_mean
            if generator is None:
                noise = torch.randn_like(y)
            else:
                noise = torch.randn(y.shape, dtype=y.dtype, generator=generator).to(y.device)
            y = mean+sigma*h**.5*noise
            xs.append(y); base_means.append(base_mean)
        finite(y, 'joint_sde chain')
        if (torch.tanh(y).abs() >= 1).any():
            raise FloatingPointError('Floating-point tanh saturation')
        return (xs, base_means, cost) if with_cost else (xs, base_means)

    @torch.no_grad()
    def sample(self, states, steps, steer=True, correct=True, generator=None):
        """Actions: initial noise from the actor (steer) or N(0, I); corrected (correct) or BC transitions."""
        x = state_features(self.flow, states)
        if steer:
            x0 = self.actor.sample(x, generator=generator)
        elif generator is None:
            x0 = torch.randn(len(states), self.dim, dtype=states.dtype, device=states.device)
        else:
            x0 = torch.randn(len(states), self.dim, dtype=DTYPE, generator=generator).to(states.device)
        return torch.tanh(self.chain(states, x0, steps, correct, generator)[0][-1])

    @torch.no_grad()
    def td_target(self, rewards, next_states, terminals, discounts=None):
        # As DSRLLearner.td_target, with the next action sampled from the chain.
        target = rewards.clone()
        active = terminals == 0
        if active.any():
            ns = next_states[active]
            if self.sde.get('regularized_critic', False):
                # V(s') = Q(s', a') - beta R(s'): the same regularized objective the actor maximizes
                x = state_features(self.flow, ns)
                xs, _, cost = self.chain(ns, self.actor.sample(x), self.steps(), with_cost=True)
                value = self.action_value(self.target, ns, torch.tanh(xs[-1]))-self.cfg['kl_beta']*(self.actor.kl(x)+cost)
            else:
                value = self.action_value(self.target, ns, self.sample(ns, self.steps()))
            discount = self.cfg['gamma'] if discounts is None else discounts[active]
            target[active] += discount*value
        return target

    def update(self, batch, train_actor=True):
        batch = [v.to(self.device, non_blocking=True) for v in batch]
        states, actions, rewards, next_states, terminals = batch[:5]
        x = state_features(self.flow, states)
        target = self.td_target(rewards, next_states, terminals, batch[5] if len(batch) > 5 else None)
        action_loss = (self.action_critic(x, actions)-target).square().mean()
        self._step(action_loss, self.action_opt, self.action_critic, 'action critic loss')
        if train_actor:
            critic = self.action_critic
            if self.slow_critic is not None:
                if not self.slow_synced:   # start the slow copy from the critic trained during warmup
                    self.slow_critic.load_state_dict(self.action_critic.state_dict()); self.slow_synced = True
                critic = self.slow_critic
            m, steps = self.sde['samples'], self.steps()
            h = 1./steps
            rep, xr = states.repeat_interleave(m, 0), x.repeat_interleave(m, 0)
            with torch.no_grad():
                x0 = self.actor.sample(xr)
                xs, base_means = self.chain(rep, x0, steps)
                q = self.action_value(critic, rep, torch.tanh(xs[-1])).reshape(-1, m)
                adv = (q-q.mean(-1, keepdim=True)).reshape(-1)
            from .chain_objective import chain_objective
            logp = self.actor.distribution(xr).log_prob(x0).sum(-1)
            transition_logps, transition_kls = [], []
            for k in range(steps):
                t = k*h
                sigma = self.sde['sigma_max']*(1-t)
                c = self.correct(xr, xs[k], t)
                transition_logps.append(torch.distributions.Normal(base_means[k]+h*c, sigma*h**.5).log_prob(xs[k+1]).sum(-1))
                transition_kls.append(h*c.square().sum(-1)/(2*sigma**2))
            kl_init = self.actor.kl(x)
            conditional_kl = torch.stack(transition_kls, -1).reshape(-1, m, steps)
            kl_trans = conditional_kl.sum(-1)
            loss = chain_objective(logp.reshape(-1, m),
                                   torch.stack(transition_logps, -1).reshape(-1, m, steps),
                                   q, kl_init, conditional_kl, self.cfg['kl_beta'])
            finite(loss, 'joint_sde loss')
            self.actor_opt.zero_grad(set_to_none=True); self.correction_opt.zero_grad(set_to_none=True)
            loss.backward()
            for module in (self.actor, self.correction):
                torch.nn.utils.clip_grad_norm_(module.parameters(), self.cfg['grad_clip'], error_if_nonfinite=True)
            self.actor_opt.step(); self.correction_opt.step()
            self.sde_metrics = dict(sde_loss=loss.item(), sde_q=q.mean().item(), sde_adv_std=adv.std().item(),
                                    kl_init=kl_init.mean().item(), kl_trans=kl_trans.mean().item())
        with torch.no_grad():
            for target_p, p in zip(self.target.parameters(), self.action_critic.parameters()):
                target_p.lerp_(p, self.cfg['tau'])
            if self.slow_synced:
                for slow_p, p in zip(self.slow_critic.parameters(), self.action_critic.parameters()):
                    slow_p.lerp_(p, self.sde['slow_critic_tau'])
        self.updates += 1
        return dict(action_critic_loss=action_loss.item(), td_target_mean=target.mean().item(), **self.sde_metrics)

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), correction=self.correction.state_dict(),
                    action_critic=self.action_critic.state_dict(), target=self.target.state_dict(),
                    actor_optimizer=self.actor_opt.state_dict(), correction_optimizer=self.correction_opt.state_dict(),
                    action_optimizer=self.action_opt.state_dict(), updates=self.updates,
                    **({} if self.slow_critic is None else dict(slow_critic=self.slow_critic.state_dict(),
                                                                slow_synced=self.slow_synced)))

    def load_state_dict(self, state):
        for name in ('actor', 'correction', 'action_critic', 'target'):
            getattr(self, name).load_state_dict(state[name])
        for name in ('actor', 'correction', 'action'):
            getattr(self, name+'_opt').load_state_dict(state[name+'_optimizer'])
        self.updates = state['updates']
        if self.slow_critic is not None:
            self.slow_critic.load_state_dict(state['slow_critic']); self.slow_synced = state['slow_synced']


class TwoStageLearner(ContinuousLearner):
    """Two stages of one policy: DSRL's noise actor, then a verified, bounded action correction.

        y = f_BC(s, z) (frozen BC flow, before its tanh),  z ~ pi_w(.|s)          stage 1: DSRL's noise actor
        Delta = r tanh(d(s, tanh y)),  executed a = tanh(y + g Delta)              stage 2: action corrector
        g = 1[ I(s, y, Delta) > margin ]  (two_stage.gate; g = 1 without it)
        I(s, y, delta) = min_k [Q_k(s, tanh(y + delta)) - Q_k(s, tanh y)] - lambda |delta|^2
    I is the improvement of a correction over the unchanged action that both twin critics agree on, minus the
    correction penalty lambda (two_stage.correction_penalty). The executed (gated) composite action is stored,
    used as the TD next action and as the noise critic's teacher, and evaluated, so Q is the value of the
    two-stage policy and stage 1 chooses noise for what stage 2 will make of it. The gate always uses the
    online action critic; TD values use the target critic.
    Stage 2 update, on stage 1's own samples z ~ pi_w: candidates the corrector can execute,
        delta_0 = 0, delta_1 = Delta(s, y) (its current output), and delta_i = clip(c_i + sigma_i xi_i, -r, r)
        around the current output and around 0 (sigma_i cycling over two_stage.candidate_scales),
    are scored by I directly (delta_0 scores 0). If the best improves by more than the margin it is the
    regression target, otherwise the target is zero: no verified improvement means no correction. There is
    no absolute-noise penalty in stage 2; stage 1 keeps its KL(pi_w || N(0, I)).
    Schedules (two_stage.schedule): 'frozen_stage1' (stage 1 loaded from a trained DSRL run and never
    updated; train(stage1=...)), 'alternate' (blocks of block_updates policy updates, stage 1 first, each
    stage trained while the other is held fixed), 'simultaneous' (both every update). The critics train
    every update in every schedule, the noise critic on the current gated policy, so it is current when stage 1
    resumes. The inactive network is snapshotted at each block start and checked unchanged at the block's end.
    frozen_stage1 fixes the steering, not the executed policy: the corrector changes, and the online critic
    changes which corrections the gate accepts (unlike the frozen-critic diagnostic).
    Corrector exploration (two_stage.explore_fraction, explore_scale; default off): while collecting training
    data, each decision with probability explore_fraction executes clip(Delta + explore_scale xi, -r, r) ungated,
    so the critics learn the value of corrections the gate would not yet accept. TD targets, the noise-critic
    teacher and evaluation always use the gated policy.
    Config block learner.two_stage: hidden, layers, lr, residual_bound (r), candidates (M, including delta_0 and
    delta_1), candidate_scales, states (replay states per corrector update), correction_penalty, margin, gate,
    schedule, block_updates; optional explore_fraction, explore_scale, and combined (method two_stage_combined:
    steer_mean_bound, explore_fraction, explore_scale).
    """
    SCHEDULES = ('frozen_stage1', 'alternate', 'simultaneous')

    def __init__(self, base, cfg):
        ContinuousLearner.__init__(self, base, cfg)   # actor and critics initialized exactly as DSRL's
        j = self.two = cfg['two_stage']
        for key in ('hidden', 'layers', 'states', 'block_updates'):
            if type(j.get(key)) is not int or j[key] < 1:
                raise ValueError(f'Invalid two_stage setting: {key}')
        if type(j.get('candidates')) is not int or j['candidates'] < 3:
            raise ValueError('two_stage.candidates must be an integer >= 3')
        for key in ('lr', 'residual_bound'):
            if type(j.get(key)) not in (int, float) or not 0 < j[key] < float('inf'):
                raise ValueError(f'Invalid two_stage setting: {key}')
        for key in ('correction_penalty', 'margin'):
            if type(j.get(key)) not in (int, float) or not 0 <= j[key] < float('inf'):
                raise ValueError(f'Invalid two_stage setting: {key}')
        scales = j.get('candidate_scales')
        if not (isinstance(scales, list) and scales and all(type(v) in (int, float) and v > 0 for v in scales)):
            raise ValueError('two_stage.candidate_scales must be a list of positive numbers')
        if type(j.get('gate')) is not bool or j.get('schedule') not in self.SCHEDULES:
            raise ValueError('Invalid two_stage gate or schedule')
        self.explore_fraction, self.explore_scale = j.get('explore_fraction', 0.), j.get('explore_scale', 0.)
        if not (type(self.explore_fraction) in (int, float) and 0 <= self.explore_fraction <= 1
                and type(self.explore_scale) in (int, float) and 0 <= self.explore_scale < float('inf')
                and (self.explore_fraction == 0 or self.explore_scale > 0)):
            raise ValueError('Invalid two_stage explore_fraction or explore_scale')
        self.explore_counts = [0, 0]   # [explored, training decisions] (data collection only)
        n, self.dim = base.obs_dim+1, base.continuous_dim
        with torch.random.fork_rng(devices=[]):   # do not shift any later random stream
            self.corrector = mlp(n+self.dim, self.dim, j['hidden'], j['layers'], cfg['layer_norm']).to(self.device)
        last = [m for m in self.corrector.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)   # Delta = 0: starts as DSRL
        self.corrector_opt = torch.optim.Adam(self.corrector.parameters(), lr=j['lr'])
        self.corrector_updates, self.policy_updates, self.stage1_updates, self.corrector_metrics = 0, 0, 0, {}
        self.frozen_snapshot = None   # (name, parameters) of the network held fixed in the current block
        # Evaluation counters (set by run_episodes): [executed, decisions, sum of predicted improvement of the
        # executed correction, sum of executed action displacement, sum of the proposed correction's pessimistic
        # gain (before the penalty), sum of its penalty].
        self.counting, self.gate_counts = False, [0.]*6

    def load_stage1(self, state):
        """Stage 1 and the critics from a trained DSRL learner (same BC, seed and learner settings)."""
        for name in ('actor', 'action_critic', 'noise_critic', 'target'):
            getattr(self, name).load_state_dict(state[name])
        for name in ('actor', 'action', 'noise'):
            getattr(self, name+'_opt').load_state_dict(state[name+'_optimizer'])

    def steps(self):
        return self.cfg.get('train_flow_steps', self.cfg['flow_steps'])

    @torch.no_grad()
    def latent(self, states, z, steps):
        """f_BC(s, z) before the tanh (Flow.decode's ODE)."""
        return rk4(lambda t, y: self.flow.velocity(t, y, states), z, 0, 1, steps)

    def delta(self, states, y):
        return self.two['residual_bound']*torch.tanh(
            self.corrector(torch.cat([state_features(self.flow, states), torch.tanh(y)], -1)))

    @torch.no_grad()
    def pessimistic_gain(self, states, y, delta):
        """min_k [Q_k(s, tanh(y + delta)) - Q_k(s, tanh y)]: both twin critics must predict improvement."""
        x = state_features(self.flow, states)
        return (self.action_critic(x, torch.tanh(y+delta))-self.action_critic(x, torch.tanh(y))).min(0).values

    def penalty(self, delta):
        return self.two['correction_penalty']*delta.square().sum(-1)

    @torch.no_grad()
    def compose(self, states, z, steps, correct=True, explore=None):
        """Executed action from noise z: BC's action, then (correct) stage 2's correction where it passes the gate.
        explore (training data collection only): a generator; see the class docstring."""
        y = self.latent(states, z, steps)
        if correct:
            d = self.delta(states, y)
            if explore is not None and self.explore_fraction > 0:
                r = self.two['residual_bound']
                u = torch.rand(len(d), 1, dtype=d.dtype, generator=explore).to(d.device)
                xi = torch.randn(d.shape, dtype=d.dtype, generator=explore).to(d.device)
                ex = u < self.explore_fraction
                tried = (d+self.explore_scale*xi).clamp(-r, r)
                if self.two['gate']:
                    d = d*(self.pessimistic_gain(states, y, d)-self.penalty(d) > self.two['margin'])[:, None].to(d.dtype)
                self.explore_counts[0] += int(ex.sum()); self.explore_counts[1] += len(d)
                d = torch.where(ex, tried, d)
            elif self.two['gate'] or self.counting:
                raw, pen = self.pessimistic_gain(states, y, d), self.penalty(d)
                gain = raw-pen   # I(s, y, Delta)
                ok = gain > self.two['margin'] if self.two['gate'] else torch.ones_like(gain, dtype=torch.bool)
                d = d*ok[:, None].to(d.dtype)
                if self.counting:
                    moved = (torch.tanh(y+d)-torch.tanh(y)).norm(dim=-1)
                    for i, v in enumerate((ok.sum(), len(ok), (gain*ok).sum(), moved.sum(), raw.sum(), pen.sum())):
                        self.gate_counts[i] += float(v)
            y = y+d
        a = torch.tanh(y)
        if (a.abs() >= 1).any():
            raise FloatingPointError('Floating-point tanh saturation')
        return a

    @torch.no_grad()
    def decoded_value(self, critic, states, z):
        # DSRL's TD target and noise-critic teacher both read the executed (gated) composite action.
        return self.action_value(critic, states, self.compose(states, z, self.steps()))

    def update_corrector(self, states):
        j, m, steps = self.two, self.two['candidates'], self.steps()
        r, lam = j['residual_bound'], j['correction_penalty']
        s = states[:j['states']]   # replay batches are uniform, so the first rows are a random subset
        n = len(s)
        with torch.no_grad():
            x = state_features(self.flow, s)
            z = self.actor.sample(x)
            y = self.latent(s, z, steps)
            current = self.delta(s, y)
            k = m-2
            idx = torch.arange(k, device=y.device)
            scales = torch.tensor(j['candidate_scales'], dtype=y.dtype, device=y.device)[idx % len(j['candidate_scales'])]
            centers = torch.where((idx % 2 == 0)[None, :, None], current[:, None], torch.zeros_like(current)[:, None])
            local = (centers+scales[None, :, None]*torch.randn(n, k, self.dim, dtype=y.dtype, device=y.device)).clamp(-r, r)
            cand = torch.cat([torch.zeros_like(current)[:, None], current[:, None], local], 1)   # (n, m, dim)
            xr = x.repeat_interleave(m, 0)
            q = self.action_critic(xr, torch.tanh(y.repeat_interleave(m, 0)+cand.reshape(-1, self.dim))).reshape(-1, n, m)
            raw = (q-q[..., :1]).min(0).values   # pessimistic gain over delta_0 (per critic, then min)
            pen = lam*cand.square().sum(-1)
            gain = raw-pen   # gain[:, 0] = 0
            best, arg = gain[:, 1:].max(-1)
            rows = torch.arange(n, device=y.device)
            improves = best > j['margin']
            target = torch.where(improves[:, None], cand[rows, arg+1], torch.zeros_like(current))
            # The current output is candidate 1, so gain[:, 1] is exactly the gate's verdict on it.
            ok = gain[:, 1] > j['margin']
            moved = (torch.tanh(y+current)-torch.tanh(y)).norm(dim=-1)
            mu = self.actor.distribution(x).mean
            y_mu = self.latent(s, mu, steps)
            shift = y_mu-self.latent(s, torch.zeros_like(mu), steps)
            cos = torch.nn.functional.cosine_similarity(self.delta(s, y_mu), shift, dim=-1, eps=1e-12)
        loss = (self.delta(s, y)-target).square().sum(-1).mean()
        self._step(loss, self.corrector_opt, self.corrector, 'corrector loss')
        self.corrector_updates += 1
        okf = ok.to(DTYPE)
        self.corrector_metrics = dict(
            corrector_updates=self.corrector_updates, corrector_loss=loss.item(),
            gate_rate=okf.mean().item(), executed_improvement=(gain[:, 1]*okf).mean().item(),
            improvement_when_executed=(gain[:, 1][ok].mean().item() if ok.any() else None),
            displacement_when_executed=(moved[ok].mean().item() if ok.any() else None),
            target_nonzero=improves.to(DTYPE).mean().item(), best_candidate_improvement=best.mean().item(),
            # I = gain - penalty, separately, for the current output and the best candidate (scale check)
            proposed_gain=raw[:, 1].mean().item(), proposed_penalty=pen[:, 1].mean().item(),
            best_candidate_gain=raw[rows, arg+1].mean().item(), best_candidate_penalty=pen[rows, arg+1].mean().item(),
            stage_cosine=cos.mean().item())

    def check_frozen(self):
        """The network held fixed during the block that just ended must be bit-identical to its snapshot."""
        if self.frozen_snapshot is not None:
            name, params = self.frozen_snapshot
            if any(not torch.equal(a, b) for a, b in zip(params, getattr(self, name).parameters())):
                raise RuntimeError(f'two_stage: {name} changed during a block in which it was held fixed')
        self.frozen_snapshot = None

    def update(self, batch, train_actor=True):
        if not train_actor:   # critic warmup: critics only
            return dict(super().update(batch, False), **self.corrector_metrics)
        # k counts actor-enabled updates only (critic warmup excluded); blocks are block_updates of them.
        schedule, k = self.two['schedule'], self.policy_updates
        self.policy_updates += 1
        if schedule == 'frozen_stage1':
            stage1, stage2 = False, True
        elif schedule == 'alternate':
            stage1 = (k//self.two['block_updates']) % 2 == 0
            stage2 = not stage1
        else:
            stage1 = stage2 = True
        if k % self.two['block_updates'] == 0:   # block start: verify the last block's fixed network, snapshot the next
            self.check_frozen()
            if stage1 != stage2:
                name = 'actor' if stage2 else 'corrector'
                self.frozen_snapshot = (name, [p.detach().clone() for p in getattr(self, name).parameters()])
        metrics = super().update(batch, stage1)   # critics and noise critic always; the noise actor only in its turn
        self.stage1_updates += stage1
        if stage2:
            self.update_corrector(batch[0].to(self.device, non_blocking=True))
        if self.explore_fraction > 0:
            metrics['explored_fraction'] = self.explore_counts[0]/max(self.explore_counts[1], 1)
        return dict(metrics, training_stage=3 if stage1 and stage2 else 1 if stage1 else 2,
                    stage1_updates=self.stage1_updates, **self.corrector_metrics)

    def state_dict(self):
        self.check_frozen()   # the final, possibly partial, block
        state = super().state_dict()
        state.update(corrector=self.corrector.state_dict(), corrector_optimizer=self.corrector_opt.state_dict(),
                     corrector_updates=self.corrector_updates, policy_updates=self.policy_updates,
                     stage1_updates=self.stage1_updates)
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.corrector.load_state_dict(state['corrector'])
        self.corrector_opt.load_state_dict(state['corrector_optimizer'])
        self.corrector_updates, self.policy_updates = state['corrector_updates'], state['policy_updates']
        self.stage1_updates = state['stage1_updates']


class TwoStageV1Learner(TwoStageLearner):
    """SUPERSEDED first version of two_stage (configs whose two_stage block has 'radius'); kept only so its runs
    can still be evaluated. Two stages of one policy, each trained knowing what the other does.

        y = f_BC(s, z) (frozen BC flow, before its tanh),  z ~ pi_w(.|s)    stage 1: DSRL's noise actor
        a = tanh(y + Delta(s, tanh y)),  Delta = r tanh(d(s, tanh y))       stage 2: bounded action corrector
    The composite action is executed, stored, used as the TD next action and evaluated, so Q is the value
    of the two-stage policy.
    Stage 1 is DSRL unchanged except that every decoded value (its TD target and its noise critic's teacher)
    applies the current corrector: the noise is chosen for what stage 2 will make of it.
    Stage 2 trains on stage 1's actual samples z ~ pi_w (not N(0, I)). Each sample's candidates are its own
    action y and nearby BC actions y_i = f_BC(s, z + rho xi_i), xi_i ~ N(0, I), all in BC's support, weighted
        w_i = softmax_i((Q(s, tanh y_i) - beta |eps_i|^2 / 2) / tau),   eps_i the candidate's noise,
    beta = kl_beta, the price stage 1 pays per sample in KL(pi_w || N(0, I)), so stage 2 cannot steer for
    free. tau is set per state by Dual's capped_weights (KL of the weights to uniform within kl_cap,
    ramped from kl_cap_start over kl_ramp_updates corrector updates). Delta regresses to sum_i w_i y_i - y.
    Delta is anchored to stage 1's own action, never to BC's unsteered one, so it cannot pull back against
    stage 1, and it vanishes where stage 1's sample is already the best nearby. Neither stage differentiates
    the flow; stage 1 follows its noise critic's gradient, stage 2 is a regression.
    Config block learner.two_stage: hidden, layers, lr, residual_bound (r), radius (rho), candidates,
    states (replay states per corrector update), kl_cap, kl_cap_start, kl_ramp_updates, tau_min, tau_max.
    """
    def __init__(self, base, cfg):
        ContinuousLearner.__init__(self, base, cfg)   # actor and critics initialized exactly as DSRL's
        j = self.two = cfg['two_stage']
        for key in ('hidden', 'layers', 'candidates', 'states', 'kl_ramp_updates'):
            if type(j.get(key)) is not int or j[key] < 1:
                raise ValueError(f'Invalid two_stage setting: {key}')
        for key in ('lr', 'residual_bound', 'radius', 'tau_min', 'tau_max'):
            if type(j.get(key)) not in (int, float) or not 0 < j[key] < float('inf'):
                raise ValueError(f'Invalid two_stage setting: {key}')
        if not (type(j.get('kl_cap')) in (int, float) and type(j.get('kl_cap_start')) in (int, float)
                and 0 <= j['kl_cap_start'] <= j['kl_cap'] < float('inf') and j['tau_min'] <= j['tau_max']):
            raise ValueError('Invalid two_stage kl_cap, kl_cap_start or tau range')
        n, self.dim = base.obs_dim+1, base.continuous_dim
        with torch.random.fork_rng(devices=[]):   # do not shift any later random stream
            self.corrector = mlp(n+self.dim, self.dim, j['hidden'], j['layers'], cfg['layer_norm']).to(self.device)
        last = [m for m in self.corrector.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)   # Delta = 0: starts as DSRL
        self.corrector_opt = torch.optim.Adam(self.corrector.parameters(), lr=j['lr'])
        self.corrector_updates, self.corrector_metrics = 0, {}

    def steps(self):
        return self.cfg.get('train_flow_steps', self.cfg['flow_steps'])

    @torch.no_grad()
    def latent(self, states, z, steps):
        """f_BC(s, z) before the tanh (Flow.decode's ODE)."""
        return rk4(lambda t, y: self.flow.velocity(t, y, states), z, 0, 1, steps)

    def delta(self, states, y):
        return self.two['residual_bound']*torch.tanh(
            self.corrector(torch.cat([state_features(self.flow, states), torch.tanh(y)], -1)))

    @torch.no_grad()
    def compose(self, states, z, steps, correct=True):
        """Executed action from noise z: BC's action, then (correct) stage 2's delta."""
        y = self.latent(states, z, steps)
        if correct:
            y = y+self.delta(states, y)
        a = torch.tanh(y)
        if (a.abs() >= 1).any():
            raise FloatingPointError('Floating-point tanh saturation')
        return a

    @torch.no_grad()
    def decoded_value(self, critic, states, z):
        # DSRL's TD target and noise-critic teacher both read the composite action.
        return self.action_value(critic, states, self.compose(states, z, self.steps()))

    def current_kl_cap(self):
        j = self.two
        frac = min(1., self.corrector_updates/j['kl_ramp_updates'])
        return j['kl_cap_start']+frac*(j['kl_cap']-j['kl_cap_start'])

    def update_corrector(self, states):
        j, m, steps = self.two, self.two['candidates'], self.steps()
        s = states[:j['states']]   # replay batches are uniform, so the first rows are a random subset
        n, cap = len(s), self.current_kl_cap()
        with torch.no_grad():
            x = state_features(self.flow, s)
            z = self.actor.sample(x)
            eps = torch.cat([z[:, None], z[:, None]+j['radius']*torch.randn(n, m, self.dim, dtype=z.dtype, device=z.device)], 1)
            rep = s.repeat_interleave(m+1, 0)
            y = self.latent(rep, eps.reshape(-1, self.dim), steps)
            q = self.action_value(self.action_critic, rep, torch.tanh(y)).reshape(n, m+1)
            score = q-self.cfg['kl_beta']*eps.square().sum(-1)/2
            w, tau = capped_weights(score, cap, j['tau_min'], j['tau_max'])
            y = y.reshape(n, m+1, self.dim)
            target = ((w[..., None]*y).sum(1)-y[:, 0]).clamp(-j['residual_bound'], j['residual_bound'])
        pred = self.delta(s, y[:, 0])
        loss = (pred-target).square().sum(-1).mean()
        self._step(loss, self.corrector_opt, self.corrector, 'corrector loss')
        self.corrector_updates += 1
        with torch.no_grad():
            # Do the stages oppose each other? Cosine between stage 2's delta at stage 1's mean action and
            # stage 1's mean shift f_BC(s, mu_w) - f_BC(s, 0); persistently negative means cancelling.
            mu = self.actor.distribution(x).mean
            y_mu = self.latent(s, mu, steps)
            shift = y_mu-self.latent(s, torch.zeros_like(mu), steps)
            cos = torch.nn.functional.cosine_similarity(self.delta(s, y_mu), shift, dim=-1, eps=1e-12)
        self.corrector_metrics = dict(
            corrector_updates=self.corrector_updates, corrector_loss=loss.item(), corrector_kl_cap=cap,
            corrector_tau=None if tau is None else tau.log().mean().exp().item(),
            corrector_target_norm=target.norm(dim=-1).mean().item(), corrector_delta_norm=pred.norm(dim=-1).mean().item(),
            corrector_own_best=(w.argmax(-1) == 0).to(DTYPE).mean().item(), candidate_q_spread=q.std(-1).mean().item(),
            stage_cosine=cos.mean().item(), stage1_shift_norm=shift.norm(dim=-1).mean().item())

    def update(self, batch, train_actor=True):
        metrics = ContinuousLearner.update(self, batch, train_actor)   # DSRL: critic, noise critic (composite teacher), actor
        if train_actor:
            self.update_corrector(batch[0].to(self.device, non_blocking=True))
        return dict(metrics, **self.corrector_metrics)

    def state_dict(self):
        state = ContinuousLearner.state_dict(self)
        state.update(corrector=self.corrector.state_dict(), corrector_optimizer=self.corrector_opt.state_dict(),
                     corrector_updates=self.corrector_updates)
        return state

    def load_state_dict(self, state):
        ContinuousLearner.load_state_dict(self, state)
        self.corrector.load_state_dict(state['corrector'])
        self.corrector_opt.load_state_dict(state['corrector_optimizer'])
        self.corrector_updates = state['corrector_updates']


def paired_summary(first, second):
    """Paired comparison of two arms' episodes on the same starts: starts only each solves (exact two-sided
    sign test) and the per-episode return difference (first - second)."""
    if [e['seed'] for e in first] != [e['seed'] for e in second]:
        raise ValueError('Arms were not evaluated on the same starts')
    a = sum(x['success'] and not y['success'] for x, y in zip(first, second))
    b = sum(y['success'] and not x['success'] for x, y in zip(first, second))
    n = a+b
    p = 1. if n == 0 else min(1., 2*sum(math.comb(n, i) for i in range(min(a, b)+1))/2**n)
    d = np.array([x['return_sum']-y['return_sum'] for x, y in zip(first, second)])
    return dict(only_first=a, only_second=b, sign_test_p=p, return_difference=float(d.mean()),
                return_difference_se=float(d.std(ddof=1)/np.sqrt(len(d))) if len(d) > 1 else None,
                episodes_better=int((d > 0).sum()), episodes_worse=int((d < 0).sum()))


def make_learner(base, cfg, method):
    if method == 'gated':
        return GatedLearner(base, cfg)
    if method == 'joint':
        return JointLearner(base, cfg)
    if method == 'two_stage':
        # 'radius' marks the superseded first version's config (runs started before the verified correction)
        return (TwoStageV1Learner if 'radius' in cfg['two_stage'] else TwoStageLearner)(base, cfg)
    if method in ('two_stage_frozen', 'two_stage_alt'):
        # two_stage with stage 1 frozen (loaded from a trained DSRL run) or alternating blocks
        schedule = 'frozen_stage1' if method == 'two_stage_frozen' else 'alternate'
        return TwoStageLearner(base, dict(cfg, two_stage=dict(cfg['two_stage'], schedule=schedule)))
    if method == 'two_stage_combined':
        # Conservative steering (noise-actor mean within +-steer_mean_bound prior std, KL unchanged), corrector
        # exploration during data collection, and alternating blocks.
        c = cfg['two_stage']['combined']
        return TwoStageLearner(base, dict(cfg, actor_mean_bound=c['steer_mean_bound'], two_stage=dict(
            cfg['two_stage'], schedule='alternate', explore_fraction=c['explore_fraction'], explore_scale=c['explore_scale'])))
    if method == 'joint_sde':
        return JointSDELearner(base, cfg)
    if method == 'joint_sde_slow':
        # joint_sde whose actor scores chains with a slowly averaged critic (joint_sde.slow_critic_tau)
        return JointSDELearner(base, dict(cfg, joint_sde=dict(cfg['joint_sde'], slow_critic_tau=0.0005)))
    if method == 'joint_sde_reg':
        # joint_sde with the regularized TD target (joint_sde.regularized_critic); otherwise identical
        return JointSDELearner(base, dict(cfg, joint_sde=dict(cfg['joint_sde'], regularized_critic=True)))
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
def act(flow, learner, s, g, steps, prior=False, *, chunk, gate=True, stages=(True, True), explore=False):
    """One (chunk, action_dim) plan of normalized actions. For a GatedLearner with learned noise,
    gate=True executes the gated correction (the method); gate=False gives its plain DSRL action.
    For a JointLearner (prior=False), stages = (noise stage on, action stage on); eps is drawn from g
    exactly as BC's prior noise. For a JointSDELearner, stages = (learned initial noise, corrected steps).
    For a TwoStageLearner, stages = (learned noise, else BC's prior noise drawn from g; stage 2 corrector);
    explore (training data collection) applies its corrector exploration, drawn from g."""
    state = tensor(s)[None].to(flow.mean.device)
    if prior:
        z = torch.randn(1, flow.continuous_dim, dtype=DTYPE, generator=g).to(state.device)
    elif isinstance(learner, JointLearner):
        eps = torch.randn(1, flow.continuous_dim, dtype=DTYPE, generator=g).to(state.device)
        return learner.decode(state, eps, steps, *stages)[0].cpu().numpy().reshape(chunk,-1)
    elif isinstance(learner, JointSDELearner):
        return learner.sample(state, steps, *stages, generator=g)[0].cpu().numpy().reshape(chunk,-1)
    elif isinstance(learner, TwoStageLearner):
        if stages[0]:
            z = learner.actor.sample(state_features(flow, state), generator=g)
        else:
            z = torch.randn(1, flow.continuous_dim, dtype=DTYPE, generator=g).to(state.device)
        extra = dict(explore=g) if explore else {}
        return learner.compose(state, z, steps, stages[1], **extra)[0].cpu().numpy().reshape(chunk,-1)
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


def eval_arms(base, learner):
    """Paired arms on the same starts and noise: bc (BC, prior noise); reshaped (dual only: corrected
    flow, prior noise; joint: noise stage off); steer_only (gated: its DSRL action, correction off; joint:
    action stage off); dsrl (the trained method: learned noise, plus the dual flow correction or the gated
    action correction; joint: both stages). joint_sde: bc_sde (BC through the stochastic chain, prior noise),
    reshaped (corrected chain, prior noise), steer_only (learned noise, BC chain), dsrl (both). two_stage:
    steer_only (stage 1 only), polish_only (stage 2 on BC's prior-noise action), dsrl (both).
    Returns [(name, flow, prior, gate, stages)]."""
    arms = [('bc',base,True,False), ('dsrl',learner.flow,False,True)]
    if learner.flow is not base:
        arms.insert(1,('reshaped',learner.flow,True,False))
    if isinstance(learner, GatedLearner):
        arms.insert(1,('steer_only',learner.flow,False,False))
    stages = {}
    if isinstance(learner, JointLearner):
        arms = [('bc',base,True,False), ('reshaped',base,False,False), ('steer_only',base,False,False), ('dsrl',base,False,False)]
        stages = dict(reshaped=(False, True), steer_only=(True, False))
    if isinstance(learner, JointSDELearner):
        arms = [('bc',base,True,False), ('bc_sde',base,False,False), ('reshaped',base,False,False),
                ('steer_only',base,False,False), ('dsrl',base,False,False)]
        stages = dict(bc_sde=(False, False), reshaped=(False, True), steer_only=(True, False))
    if isinstance(learner, TwoStageLearner):
        arms = [('bc',base,True,False), ('steer_only',base,False,False), ('polish_only',base,False,False), ('dsrl',base,False,False)]
        stages = dict(steer_only=(True, False), polish_only=(False, True))
    return [arm+(stages.get(arm[0], (True, True)),) for arm in arms]


def eval_modules(base, learner):
    """Every module evaluation reads (fingerprinted before and after, and in each evaluation worker)."""
    extra = ((learner.joint,) if isinstance(learner, JointLearner) else
             (learner.actor,learner.correction) if isinstance(learner, JointSDELearner) else (learner.actor,learner.noise_critic))
    return ((base,learner.flow,learner.action_critic)+extra+((learner.residual,) if isinstance(learner, GatedLearner) else ())
            +((learner.corrector,) if isinstance(learner, TwoStageLearner) else ()))


def run_episodes(cfg, learner, arm, seeds):
    """Episodes of one arm in a fresh environment; each episode is fixed by its seed (start and noise).
    Returns the rows and the learner's gate counters for these episodes (GatedLearner: [gate open, decisions];
    TwoStageLearner: [executed, decisions, summed predicted improvement and displacement of executed corrections,
    summed pessimistic gain and penalty of proposed corrections])."""
    name, flow, prior, gate, stages = arm
    if isinstance(learner, GatedLearner):
        learner.gate_counts = [0, 0]
    if isinstance(learner, TwoStageLearner):
        learner.gate_counts, learner.counting = [0.]*6, True
    env, rows = Task(cfg), []
    try:
        for nseed in seeds:
            s = env.reset(nseed)
            initial = s.tolist()
            g = torch.Generator().manual_seed(nseed+100000)
            done, ret, success, steps = False, 0., False, 0
            while not done:
                plan = act(flow,learner,s,g,cfg['learner']['flow_steps'],prior,chunk=cfg['chunk'],gate=gate,stages=stages)
                s, _, done, _, n, raw, hit = run_chunk(env,s,plan,cfg['learner']['gamma'])
                ret += raw; steps += n; success |= hit
            rows.append(dict(seed=nseed,success=success,return_sum=ret,steps=steps,initial_state=initial))
    finally:
        env.close()
        learner.counting = False
    return rows, list(getattr(learner, 'gate_counts', [0, 0]))


_EVAL_WORKER = None


def _eval_worker_init(cfg, flow_path, checkpoint, device, expected):
    """Evaluation worker: rebuilds the trained learner from its saved checkpoint and checks it is the same."""
    global _EVAL_WORKER
    try:   # an exception here would make the pool respawn workers forever; report it from the first job instead
        torch.set_num_threads(1)
        base, _ = load_bc(flow_path, device)
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        learner = make_learner(base, cfg['learner'], ck['method']); learner.load_state_dict(ck['learner'])
        if [fingerprint(m) for m in eval_modules(base, learner)] != expected:
            raise RuntimeError('Evaluation worker did not reproduce the evaluated learner')
        _EVAL_WORKER = (cfg, learner, {arm[0]: arm for arm in eval_arms(base, learner)})
    except Exception as error:
        _EVAL_WORKER = error


def _eval_worker_run(job):
    name, seeds = job
    if isinstance(_EVAL_WORKER, Exception):
        raise RuntimeError(f'Evaluation worker failed to start: {_EVAL_WORKER!r}')
    cfg, learner, arms = _EVAL_WORKER
    return name, run_episodes(cfg, learner, arms[name], seeds)


def evaluate(cfg, base, learner, episodes, start_seed, workers=1, source=None):
    """Held-out evaluation of every arm of eval_arms. workers > 1 runs (arm, episode block) jobs in that many
    spawned processes, each rebuilding the learner from source = (BC flow path, learner checkpoint path);
    episodes are seeded individually, so the result does not depend on the split."""
    arms = eval_arms(base, learner)
    modules = eval_modules(base, learner)
    before = [fingerprint(m) for m in modules]
    seeds = list(range(start_seed, start_seed+episodes))
    runs = {arm[0]: ([], None) for arm in arms}
    if workers > 1:
        flow_path, checkpoint = source
        block = max(1, -(-len(seeds)*len(arms)//(4*workers)))
        jobs = [(arm[0], seeds[i:i+block]) for arm in arms for i in range(0, len(seeds), block)]
        context = multiprocessing.get_context('spawn')
        with context.Pool(min(workers, len(jobs)), _eval_worker_init,
                          (cfg, str(flow_path), str(checkpoint), str(base.mean.device), before)) as pool:
            for name, (rows, counts) in pool.imap_unordered(_eval_worker_run, jobs):
                old_rows, old = runs[name]
                runs[name] = (old_rows+rows, counts if old is None else [u+v for u, v in zip(old, counts)])
        for rows, _ in runs.values():
            rows.sort(key=lambda r: r['seed'])
    else:
        for arm in arms:
            runs[arm[0]] = run_episodes(cfg, learner, arm, seeds)
    result = {}
    for name, flow, prior, gate, stages in arms:
        rows, counts = runs[name]
        assert [r['seed'] for r in rows] == seeds
        result[name] = dict(success_rate=float(np.mean([r['success'] for r in rows])),
                            mean_return=float(np.mean([r['return_sum'] for r in rows])), episodes=rows)
        if isinstance(learner, TwoStageLearner) and not isinstance(learner, TwoStageV1Learner) and not prior and stages[1]:
            done, total, gain, moved, raw, pen = counts
            result[name].update(gate_open=done, decisions=total, gate_rate=done/max(total, 1),
                                predicted_improvement_executed=gain/max(total, 1),
                                predicted_improvement_when_executed=gain/max(done, 1),
                                displacement_when_executed=moved/max(done, 1),
                                proposed_gain=raw/max(total, 1), proposed_penalty=pen/max(total, 1))
        if isinstance(learner, GatedLearner) and gate:
            # Decisions where the correction was executed (both critics agreed it helps).
            result[name]['gate_open'], result[name]['decisions'] = counts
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


def train(cfg, flow_path, out, device, method, nseed, eval_workers=1, stage1=None):
    out.mkdir(parents=True,exist_ok=False)
    cfg = copy.deepcopy(cfg)
    seed(nseed)
    base, ck = load_bc(flow_path,device)
    if ck['config']['task'] != cfg['task'] or ck['config']['chunk'] != cfg['chunk']:
        raise ValueError('BC task/chunk mismatch')
    learner = make_learner(base,cfg['learner'],method)
    frozen_stage1 = isinstance(learner, TwoStageLearner) and learner.two['schedule'] == 'frozen_stage1'
    if frozen_stage1 != (stage1 is not None):
        raise ValueError('--stage1 (a trained DSRL learner.pt) is required by, and only used with, two_stage frozen_stage1')
    if stage1 is not None:
        ck1 = torch.load(stage1, map_location='cpu', weights_only=False)
        plain = lambda c: {k: v for k, v in c['learner'].items() if not isinstance(v, dict)}
        if (ck1.get('method') != 'dsrl' or ck1['seed'] != nseed or ck1['flow_sha256'] != sha(flow_path)
                or plain(ck1['config']) != plain(cfg) or ck1['config']['task'] != cfg['task']):
            raise ValueError('Stage-1 checkpoint must be a DSRL run with the same BC, seed, task and learner settings')
        learner.load_stage1(ck1['learner'])
    # Same update RNG starts for both methods; extra dual updates will consume it later.
    seed(nseed+10)
    replay = Replay(nseed+1)
    frozen = fingerprint(base)
    write(out/'config.json',dict(config=cfg,seed=nseed,method=method,flow_sha256=sha(flow_path),provenance=provenance(),
                                 stage1=None if stage1 is None else dict(path=str(stage1),sha256=sha(Path(stage1)))))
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
                plan = act(learner.flow,learner,s,g,cfg['learner']['flow_steps'],chunk=cfg['chunk'],explore=True)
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
        ev = evaluate(cfg,base,learner,cfg['eval_episodes'],60000,eval_workers,(flow_path,out/'learner.pt'))
        write(out/'heldout.json',ev)
        extra = {}
        if isinstance(learner, TwoStageLearner):
            # Does the correction improve on steering alone (same starts, noise and stage 1)?
            extra['paired_vs_steering'] = paired_summary(ev['dsrl']['episodes'], ev['steer_only']['episodes'])
        write(out/'summary.json',dict(config=cfg,method=method,seed=nseed,online_steps=online,
              warmup_steps=warmsteps,warmup_sha256=warmup_hash,updates=learner.updates,
              flow_updates=getattr(learner,'flow_updates',0),frozen_unchanged=True,evaluation=ev,**extra))
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['bc','train','eval'])
    p.add_argument('--config',required=True); p.add_argument('--out',required=True)
    p.add_argument('--flow'); p.add_argument('--checkpoint')
    p.add_argument('--method',choices=['dsrl','dual','dual_aware','gated','joint','joint_sde','joint_sde_reg','joint_sde_slow','two_stage','two_stage_frozen','two_stage_alt','two_stage_combined'],default='dsrl'); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cuda'); p.add_argument('--threads',type=int,default=1)
    p.add_argument('--eval_workers',type=int,default=1,help='processes for the held-out evaluation')
    p.add_argument('--stage1',help='two_stage_frozen: trained DSRL learner.pt (same BC and seed) used as frozen stage 1')
    a = p.parse_args(); torch.set_num_threads(a.threads)
    if a.eval_workers < 1: raise ValueError('--eval_workers must be at least 1')
    cfg = json.loads(Path(a.config).read_text()); out = Path(a.out)
    if a.command == 'bc': train_bc(cfg,out,a.device)
    elif a.command == 'train': train(cfg,a.flow,out,a.device,a.method,a.seed,a.eval_workers,a.stage1)
    else:
        ck = torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        if ck['schema'] != 'flowq.light_rl.v1' or ck['flow_sha256'] != sha(a.flow) or ck['config'] != cfg:
            raise ValueError('Checkpoint contract mismatch')
        base,_ = load_bc(a.flow,a.device)
        learner = make_learner(base,cfg['learner'],ck['method']); learner.load_state_dict(ck['learner'])
        if out.exists(): raise FileExistsError(out)
        write(out,evaluate(cfg,base,learner,cfg['eval_episodes'],60000,a.eval_workers,(a.flow,a.checkpoint)))


if __name__ == '__main__': main()
