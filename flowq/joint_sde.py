"""Stochastic joint generation policy (joint_sde) for the robomimic chunk learners (state: flowq.chunk_rl,
image: flowq.img_rl).

The method of flowq.light_rl.JointSDELearner (see its docstring) with the estimator of
flowq.chain_objective: a learned Gaussian initial noise (the DSRL actor), then K Euler-Maruyama steps
    x_{k+1} = m_k + sigma_k sqrt(h) eps,   m_k = x_k + h (b_k + r tanh(g(s, x_k, t_k))),
    b_k = v_BC + sigma_k^2/2 (t_k v_BC - x_k)/(1 - t_k),   sigma_k = sigma_max (1 - t_k),
where b keeps the frozen BC flow's marginals in continuous time; with N(0, I) noise and no correction the chain
approximates BC only up to Euler discretization, BC's velocity bound and (image) the mean clamping; the bc_sde
evaluation arm measures the gap.
Each decision is credited with the critic's value of the final action minus the downstream per-step KL;
regularization is beta R(s), R = KL(actor || N(0, I)) + sum_k |m_k - m_k^BC|^2 / (2 sigma_k^2 h).
With joint_sde.regularized_critic the TD target is regularized too (Geist et al., 2019),
    y = r + gamma^n (Q_target(s', a') - beta R(s', chain)),   (a', chain) one sample at s',
so critic and actor share the objective V(s) = E[Q(s, a)] - beta R(s).
The host learner provides self.flow (frozen BC), self.actor, self.action_critic, self.target,
self.action_value(critic, states, actions), self.squash(y) (executed continuous action) and, for the image
policy, clamp_mean = True (ReinFlow's clamp of every intermediate mean to [-1, 1]).
"""
import torch
from torch import nn

from .chain_objective import chain_objective
from .dsrl import state_features
from .flow import finite, generator_device, mlp


def validate(j):
    for key in ('hidden', 'layers', 'samples'):
        if type(j.get(key)) is not int or j[key] < (2 if key == 'samples' else 1):
            raise ValueError(f'Invalid joint_sde setting: {key}')
    for key in ('lr', 'residual_bound', 'sigma_max'):
        if type(j.get(key)) not in (int, float) or not 0 < j[key] < float('inf'):
            raise ValueError(f'Invalid joint_sde setting: {key}')
    if type(j.get('regularized_critic', False)) is not bool:
        raise ValueError('joint_sde.regularized_critic must be true or false')


class JointSDEMixin:
    clamp_mean = False

    def init_joint_sde(self, cfg):
        """After the DSRL learner's own initialization (same actor and critics); drops the noise critic."""
        j = self.sde = cfg['joint_sde']
        validate(j)
        self.noise_critic = self.noise_opt = None
        n, dim = self.flow.obs_dim+1, self.flow.dim
        with torch.random.fork_rng(devices=[]):   # do not shift any later random stream
            self.correction = mlp(n+dim+1, dim, j['hidden'], j['layers'], cfg.get('layer_norm', False)).to(self.device)
        last = [m for m in self.correction.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)   # g = 0: BC's transitions
        self.correction_opt = torch.optim.Adam(self.correction.parameters(), lr=j['lr'])
        self.sde_metrics = {}

    def sde_steps(self):
        return self.cfg.get('train_flow_steps', self.cfg['flow_steps'])

    def correct(self, x, y, t):
        return self.sde['residual_bound']*torch.tanh(self.correction(torch.cat([x, y, torch.full_like(y[:, :1], t)], -1)))

    def step_mean(self, y, drift, h):
        mean = y+h*drift
        return mean.clamp(-1, 1) if self.clamp_mean else mean

    @torch.no_grad()
    def chain(self, states, x0, steps, correct=True, generator=None, with_cost=False):
        """Sampled chain [x_0..x_K] and BC drifts [b_k] (k < K); with_cost adds the transition KL
        sum_k |m_k - m_k^BC|^2 / (2 sigma_k^2 h)."""
        x, h = state_features(self.flow, states), 1./steps
        xs, drifts, y = [x0], [], x0
        cost = torch.zeros_like(x0[:, 0])
        for k in range(steps):
            t = k*h
            v = self.flow.velocity(t, y, states).to(y.dtype)
            sigma = self.sde['sigma_max']*(1-t)
            b = v+.5*sigma**2*(t*v-y)/(1-t)
            mean = self.step_mean(y, b+self.correct(x, y, t) if correct else b, h)
            if with_cost and correct:
                cost = cost+(mean-self.step_mean(y, b, h)).square().sum(-1)/(2*sigma**2*h)
            noise = torch.randn(y.shape, dtype=y.dtype, device=generator_device(generator, y.device),
                                generator=generator).to(y.device)
            y = mean+sigma*h**.5*noise
            xs.append(y); drifts.append(b)
        finite(y, 'joint_sde chain')
        return (xs, drifts, cost) if with_cost else (xs, drifts)

    @torch.no_grad()
    def sample(self, states, steps, steer=True, correct=True, generator=None):
        """Executed continuous actions: initial noise from the actor (steer) or N(0, I); corrected or BC steps."""
        if steer:
            x0 = self.actor.sample(state_features(self.flow, states), generator=generator)
        else:
            x0 = torch.randn(len(states), self.flow.dim, dtype=states.dtype,
                             device=generator_device(generator, states.device), generator=generator).to(states.device)
        return self.squash(self.chain(states, x0, steps, correct, generator)[0][-1])

    @torch.no_grad()
    def td_target(self, rewards, next_states, terminals, discounts=None):
        target = rewards.clone()
        active = terminals == 0
        if active.any():
            ns = next_states[active]
            if self.sde.get('regularized_critic', False):
                # V(s') = Q(s', a') - beta R(s'): the same regularized objective the actor maximizes
                x = state_features(self.flow, ns)
                xs, _, cost = self.chain(ns, self.actor.sample(x), self.sde_steps(), with_cost=True)
                value = self.action_value(self.target, ns, self.squash(xs[-1]))-self.cfg['kl_beta']*(self.actor.kl(x)+cost)
            else:
                value = self.action_value(self.target, ns, self.sample(ns, self.sde_steps()))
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
            m, steps = self.sde['samples'], self.sde_steps()
            h = 1./steps
            rep, xr = states.repeat_interleave(m, 0), x.repeat_interleave(m, 0)
            with torch.no_grad():
                x0 = self.actor.sample(xr)
                xs, drifts = self.chain(rep, x0, steps)
                q = self.action_value(self.action_critic, rep, self.squash(xs[-1])).reshape(-1, m)
            initial_logp = self.actor.distribution(xr).log_prob(x0).sum(-1)
            logps, kls = [], []
            for k in range(steps):
                t = k*h
                sigma = self.sde['sigma_max']*(1-t)
                base = self.step_mean(xs[k], drifts[k], h)
                mean = self.step_mean(xs[k], drifts[k]+self.correct(xr, xs[k], t), h)
                logps.append(torch.distributions.Normal(mean, sigma*h**.5).log_prob(xs[k+1]).sum(-1))
                kls.append((mean-base).square().sum(-1)/(2*sigma**2*h))
            kl_init = self.actor.kl(x)
            conditional_kl = torch.stack(kls, -1).reshape(-1, m, steps)
            loss = chain_objective(initial_logp.reshape(-1, m), torch.stack(logps, -1).reshape(-1, m, steps),
                                   q, kl_init, conditional_kl, self.cfg['kl_beta'])
            finite(loss, 'joint_sde loss')
            self.actor_opt.zero_grad(set_to_none=True); self.correction_opt.zero_grad(set_to_none=True)
            loss.backward()
            for module in (self.actor, self.correction):
                torch.nn.utils.clip_grad_norm_(module.parameters(), self.cfg['grad_clip'], error_if_nonfinite=True)
            self.actor_opt.step(); self.correction_opt.step()
            self.sde_metrics = dict(sde_loss=loss.item(), sde_q=q.mean().item(),
                                    sde_adv_std=(q-q.mean(-1, keepdim=True)).std().item(),
                                    kl_init=kl_init.mean().item(), kl_trans=conditional_kl.sum(-1).mean().item())
        with torch.no_grad():
            for target_p, p in zip(self.target.parameters(), self.action_critic.parameters()):
                target_p.lerp_(p, self.cfg['tau'])
        self.updates += 1
        return dict(action_critic_loss=action_loss.item(), td_target_mean=target.mean().item(), **self.sde_metrics)

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), correction=self.correction.state_dict(),
                    action_critic=self.action_critic.state_dict(), target=self.target.state_dict(),
                    actor_optimizer=self.actor_opt.state_dict(), correction_optimizer=self.correction_opt.state_dict(),
                    action_optimizer=self.action_opt.state_dict(), updates=self.updates)

    def load_state_dict(self, state):
        for name in ('actor', 'correction', 'action_critic', 'target'):
            getattr(self, name).load_state_dict(state[name])
        for name in ('actor', 'correction', 'action'):
            getattr(self, name+'_opt').load_state_dict(state[name+'_optimizer'])
        self.updates = state['updates']
