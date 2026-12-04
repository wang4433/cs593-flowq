"""Chunk DSRL and dual RL on a frozen IMAGE-based flow-matching BC policy (perception).

Base policy: ReinFlow's pretrained 1-Rectified-Flow robomimic image policies (github.com/ReinFlow/ReinFlow,
release @ e722e15; checkpoints log/log_robomimic_pretrained/{can,square}/ReFlow/state_2000.pt from the
Hugging Face dataset ReinFlow/ReinFlow-data-checkpoints-logs, EMA weights). Each sees one 96x96 RGB camera
(Can: wrist, Square: front) through a small ViT plus 9 normalized proprio numbers and outputs a chunk of
4 normalized 7-D actions, all executed. Its environment stack is used unchanged (robomimic EnvRobosuite +
ReinFlow's RobomimicImageWrapper: same images, state normalization and action scaling as in BC training).

What the learners see: the BC network's own visual-proprioceptive embedding (ViT -> SpatialEmb, then the
9 proprio numbers; no augmentation, as in ReinFlow's fine-tuning actor), computed once per observation,
plus time remaining (as in flowq.env). With that as the state, the learners are flowq's chunk DSRL-NA and
dual learners (flowq/dsrl.py, flowq/dual.py), unchanged except:
  * the noise is the whole (4, 7) chunk noise (28 numbers) and the critics score the (4, 7) chunk;
  * decoding is ReFlow.sample with clip_intermediate_actions=True: Euler steps at t_i = linspace(0, 1-1/K,
    K)[i], clamping to [-1, 1] after every step, K = flow_steps. ReinFlow's own runs use K = 1, where the
    output barely depends on the noise (one step from pure noise lands near the conditional mean), so
    steering needs more steps; we use 8, as DSRL's robomimic configs do (ddim_steps 8);
  * the gripper is the 7th continuous action (no separate gripper head).
Training loop, the paired bc / reshaped / dsrl evaluation, checkpoints and the reward follow flowq.chunk_rl.

  python -m flowq.img_rl train --config configs/img_can_dsrl.json --seed 0 --device cuda --out runs/x/dsrl_s0
  python -m flowq.img_rl eval --checkpoint runs/x/dsrl_s0/img_rl.pt --episodes 200 --seed 60000 \
      --device cuda --out runs/x/dsrl_s0/heldout.json
"""
import argparse
import contextlib
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import sha256
from .dsrl import DSRLLearner, LatentActor, state_features
from .dsrl_runner import device_info, resolve_device, validate_config as validate_dsrl
from .dual import DualLearner
from .flow import DTYPE, finite, fingerprint, freeze, generator_device, mlp, tensor
from .joint_sde import JointSDEMixin, validate as validate_joint_sde
from .rl import Critic
from .runner import seed, write_json

REPO = Path(__file__).resolve().parents[1]
# mjModel fields robosuite writes when it resets an episode (object/bin placement, site colours) plus cameras
# and lights: with the simulator state, they fix what the cameras see.
SCENE_MODEL_FIELDS = ('body_pos', 'body_quat', 'geom_rgba', 'site_rgba', 'cam_pos', 'cam_quat', 'light_pos', 'light_dir')


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def deterministic_gpu():
    """Repeatable GPU numerics for the frozen BC (the paired evaluation compares arms on identical starts):
    deterministic cuDNN convolution algorithms (the ViT patch embedding) and a fixed cuBLAS workspace."""
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def repo_path(p):
    p = Path(p)
    return p if p.is_absolute() else REPO/p


@contextlib.contextmanager
def reinflow_imports(root):
    """ReinFlow's packages (model, env, util) are top-level names; import them from its checkout."""
    root = str(Path(root).resolve())
    sys.path.insert(0, root)
    try:
        yield
    finally:
        sys.path.remove(root)


def validate_config(cfg):
    validate_dsrl(cfg)
    d, im = cfg['dsrl'], cfg.get('image')
    if im is None:
        raise ValueError('Image RL needs an "image" block')
    for key in ('reinflow_root', 'checkpoint', 'normalization', 'env_meta', 'low_dim_keys', 'image_keys',
                'mlp_dims', 'vit', 'horizon_steps', 'action_dim', 'obs_dim', 'time_dim', 'spatial_emb',
                'img_shape', 'max_denoising_steps'):
        if key not in im:
            raise ValueError(f'image.{key} missing')
    if len(im['image_keys']) != 1:
        raise ValueError('Exactly one camera (ReinFlow num_img=1 policies)')
    if im['spatial_emb'] < 2:
        raise ValueError('The released image policies use SpatialEmb (spatial_emb > 1)')
    if d.get('train_flow_steps', d['flow_steps']) != d['flow_steps']:
        raise ValueError('Learner decoding must match executed decoding (train_flow_steps == flow_steps)')
    for key in ('gripper_samples', 'bc_ema'):
        if key in d:
            raise ValueError(f'{key} does not apply to the image policy')
    dual = d.get('dual')
    if dual is not None and dual['demo_weight'] > 0:
        raise ValueError('The demonstration anchor is not supported for the image policy')
    if d.get('joint_sde') is not None:
        if dual is not None:
            raise ValueError('joint_sde and dual are exclusive')
        validate_joint_sde(d['joint_sde'])


def euler_decode(velocity32, s, z, steps):
    """ReFlow.sample(clip_intermediate_actions=True) on explicit noise: float32 Euler steps at
    t_i = linspace(0, 1-1/K, K)[i], x += v dt, clamp to [-1, 1] after every step. Returns float64."""
    x = z.float().clone()
    grid = torch.linspace(0, 1-1/steps, steps, device=x.device)
    dt = (1/steps)*torch.ones_like(x)
    for i in range(steps):
        x += velocity32(grid[i].expand(len(x)), x, s)*dt
        x = x.clamp(-1, 1)
    return x.to(DTYPE)


class ImageBC(nn.Module):
    """Frozen ReinFlow image ReFlow behind flowq's flow interface. Learner states are
    [frozen features (obs_dim), time remaining]; noise and actions are flattened (H, 7) chunks."""
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        net = policy.network
        if net.augment or net.num_img != 1:
            raise ValueError('Expected the fine-tuning actor setting: one image, augmentation off')
        self.chunk, self.action_dim = policy.horizon_steps, policy.action_dim
        self.dim = self.continuous_dim = self.chunk*self.action_dim
        self.obs_dim, self.time_dim = net.cond_enc_dim, net.time_dim
        self.register_buffer('mean', torch.zeros(self.obs_dim, dtype=DTYPE))
        self.register_buffer('std', torch.ones(self.obs_dim, dtype=DTYPE))
        freeze(self)

    @torch.no_grad()
    def features(self, rgb, state):
        """VisionFlowMLP.forward's cond_encoded: SpatialEmb(ViT(rgb), state) then the proprio state.
        rgb: (B, 3, H, W) float in [0, 255]; state: (B, 9) normalized proprio."""
        net = self.policy.network
        state = state.float()
        feat = net.compress.forward(net.backbone.forward(rgb.float()), state)
        return torch.cat([feat, state], -1)

    def normalized(self, s):
        return s[:, :self.obs_dim]

    def squash(self, y):
        return y  # decode already returns executed (clamped) actions

    def frozen_parameters(self):
        return self.parameters()

    def velocity32(self, t, x, s):
        """VisionFlowMLP.forward on cached features: mlp_mean([action, time embedding, cond])."""
        net, b = self.policy.network, len(x)
        time = t.reshape(b, 1).float() if torch.is_tensor(t) else torch.full((b, 1), float(t), device=x.device)
        time_emb = net.time_embedding(time).view(b, self.time_dim)
        return net.mlp_mean(torch.cat([x.float(), time_emb, self.normalized(s).float()], -1))

    def velocity(self, t, x, s):
        return self.velocity32(t, x, s).to(DTYPE)

    @torch.no_grad()
    def decode(self, s, z, steps):
        return euler_decode(self.velocity32, s, z, steps)

    @torch.no_grad()
    def base_latent(self, s, z, steps):
        return self.decode(s, z, steps)


class ImageResidualFlow(nn.Module):
    """Frozen ImageBC plus a bounded velocity correction (dual RL); starts exactly at BC: with a zero
    correction the float32 decoding adds +0.0 to every base velocity."""
    def __init__(self, base, bound, hidden, layers, layer_norm=False):
        super().__init__()
        if not math.isfinite(bound) or bound <= 0:
            raise ValueError('Residual bound must be finite and positive')
        if base.training or any(p.requires_grad for p in base.parameters()):
            raise ValueError('ImageResidualFlow requires a frozen, evaluation-mode base')
        self.base, self.bound = base, float(bound)
        self.obs_dim, self.chunk, self.action_dim = base.obs_dim, base.chunk, base.action_dim
        self.dim = self.continuous_dim = base.dim
        self.correction = mlp(self.obs_dim+self.dim+1, self.dim, hidden, layers, layer_norm).to(base.mean.device)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.eval()

    @property
    def mean(self):
        return self.base.mean

    @property
    def std(self):
        return self.base.std

    def frozen_parameters(self):
        return self.base.parameters()

    def normalized(self, s):
        return self.base.normalized(s)

    def squash(self, y):
        return y

    def correction_velocity(self, t, x, s):
        b = len(x)
        time = t.reshape(b, 1).to(DTYPE) if torch.is_tensor(t) else torch.full((b, 1), float(t), dtype=DTYPE,
                                                                                device=x.device)
        g = self.correction(torch.cat([self.normalized(s).to(DTYPE), x.to(DTYPE), time], -1))
        return self.bound*torch.tanh(g)

    def velocity32(self, t, x, s):
        return self.base.velocity32(t, x, s)+self.correction_velocity(t, x, s).float()

    def velocity(self, t, x, s):
        # float64; gradients reach only the correction
        return self.base.velocity32(t, x, s).to(DTYPE)+self.correction_velocity(t, x, s)

    @torch.no_grad()
    def decode(self, s, z, steps):
        return euler_decode(self.velocity32, s, z, steps)

    @torch.no_grad()
    def base_latent(self, s, z, steps):
        return self.base.decode(s, z, steps)

    def matching_loss(self, s, y1, weights=None):
        finite(y1, 'flow target')
        x0 = torch.randn_like(y1)
        t = torch.rand_like(y1[:, :1])
        err = (self.velocity(t, (1-t)*x0+t*y1, s)-(y1-x0)).square().mean(-1)
        return err.mean() if weights is None else (weights*err).sum()/weights.sum()


class ImageDSRLLearner(DSRLLearner):
    """Chunk DSRL-NA over the (H, 7) chunk noise; update/td_target/state are DSRLLearner's."""
    def __init__(self, flow, cfg):
        if flow.training or any(p.requires_grad for p in flow.frozen_parameters()):
            raise ValueError('Image DSRL requires a frozen, evaluation-mode base policy')
        self.flow, self.cfg, self.device, self.chunk = flow, cfg, flow.mean.device, flow.chunk
        n = flow.obs_dim+1
        net = dict(layers=cfg.get('layers', 2), layer_norm=cfg.get('layer_norm', False))
        self.actor = LatentActor(n, flow.dim, cfg['hidden'], mean_bound=cfg.get('actor_mean_bound', 2.),
                                 std_min=cfg.get('actor_std_min', math.exp(-5)), **net).to(self.device)
        self.action_critic = Critic(n, flow.dim, cfg['hidden'], **net).to(self.device)
        self.noise_critic = Critic(n, flow.dim, cfg['hidden'], **net).to(self.device)
        self.target = copy.deepcopy(self.action_critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg['lr'])
        self.action_opt = torch.optim.Adam(self.action_critic.parameters(), lr=cfg['lr'])
        self.noise_opt = torch.optim.Adam(self.noise_critic.parameters(), lr=cfg['lr'])
        self.updates = 0

    @torch.no_grad()
    def decoded_value(self, critic, states, z):
        return self.action_value(critic, states, self.flow.decode(states, z, self.cfg['flow_steps']))

    @torch.no_grad()
    def action_value(self, critic, states, chunk):
        """min_i Q_i(x, chunk); the gripper is part of the continuous chunk."""
        return critic(state_features(self.flow, states), chunk).min(0).values


class ImageDualLearner(DualLearner, ImageDSRLLearner):
    """Dual RL: update / update_flow / state dicts are DualLearner's; decoding and values are
    ImageDSRLLearner's (method resolution order)."""
    def __init__(self, base, cfg, demos=None):
        if demos is not None:
            raise ValueError('The demonstration anchor is not supported for the image policy')
        self.dual = cfg['dual']
        flow = ImageResidualFlow(base, self.dual['residual_bound'], self.dual.get('correction_hidden', cfg['hidden']),
                                 self.dual.get('correction_layers', cfg.get('layers', 2)),
                                 self.dual.get('correction_layer_norm', False))
        ImageDSRLLearner.__init__(self, flow, cfg)
        self.base = base
        self.demo_states = self.demo_targets = None
        self.init_correction_training()


class ImageJointSDELearner(JointSDEMixin, ImageDSRLLearner):
    """Stochastic joint generation policy (flowq/joint_sde.py) over the (H, 7) chunk. As in ReinFlow's
    noisy fine-tuning chain, every intermediate mean is clamped to [-1, 1] and the final action is clamped."""
    clamp_mean = True

    def __init__(self, base, cfg):
        ImageDSRLLearner.__init__(self, base, cfg)
        self.init_joint_sde(cfg)

    def squash(self, y):
        return y.clamp(-1, 1)


def make_learner(base, cfg):
    learner_cfg = dict(cfg['dsrl'], gamma=cfg['gamma'])
    if cfg['dsrl'].get('joint_sde') is not None:
        return ImageJointSDELearner(base, learner_cfg)
    if cfg['dsrl'].get('dual') is not None:
        return ImageDualLearner(base, learner_cfg)
    return ImageDSRLLearner(base, learner_cfg)


def load_bc(cfg, device):
    """ReinFlow's image ReFlow (fine-tuning actor settings: augmentation off), EMA weights, frozen."""
    im = cfg['image']
    with reinflow_imports(im['reinflow_root']):
        from model.common.vit import VitEncoder, VitEncoderConfig
        from model.flow.mlp_flow import VisionFlowMLP
        from model.flow.reflow import ReFlow
    vit = VitEncoderConfig()
    for key, value in im['vit'].items():
        setattr(vit, key, value)
    c, h, w = im['img_shape']
    backbone = VitEncoder(obs_shape=list(im['img_shape']), cfg=vit, num_channel=c, img_h=h, img_w=w)
    net = VisionFlowMLP(backbone=backbone, action_dim=im['action_dim'], horizon_steps=im['horizon_steps'],
                        cond_dim=im['obs_dim'], img_cond_steps=1, time_dim=im['time_dim'], mlp_dims=im['mlp_dims'],
                        residual_style=True, spatial_emb=im['spatial_emb'], augment=False)
    policy = ReFlow(network=net, device=device, horizon_steps=im['horizon_steps'], action_dim=im['action_dim'],
                    act_min=-1, act_max=1, obs_dim=im['obs_dim'], max_denoising_steps=im['max_denoising_steps'],
                    seed=None)  # seed=None: ReFlow would otherwise reseed the global RNGs
    data = torch.load(repo_path(im['checkpoint']), map_location='cpu', weights_only=True)
    if 'ema' not in data:
        raise ValueError(f'No EMA weights in {im["checkpoint"]}: {list(data)}')
    missing, unexpected = policy.load_state_dict(data['ema'], strict=False)
    if missing:
        raise ValueError(f'Checkpoint lacks parameters: {missing}')
    bc = ImageBC(policy.to(device)).to(device)
    return bc, dict(checkpoint=str(repo_path(im['checkpoint'])), checkpoint_sha256=sha256(repo_path(im['checkpoint'])),
                    unexpected_keys=list(unexpected), fingerprint=fingerprint(bc))


class ImageTask:
    """robomimic image env through ReinFlow's wrapper; observations become [features, time remaining].
    Episodes end at the first success or after `horizon` steps; reward = reward_scale*success + reward_bias."""
    def __init__(self, cfg, bc):
        im = cfg['image']
        root = Path(im['reinflow_root'])
        with reinflow_imports(root):
            import robomimic.utils.env_utils as EnvUtils
            import robomimic.utils.obs_utils as ObsUtils
            from env.gym_utils.wrapper.robomimic_image import RobomimicImageWrapper
        # robomimic keeps one global key -> modality table (it decides which keys are processed as
        # images); set ours before every call into the env so several tasks can coexist in a process.
        self.modalities = {'low_dim': list(im['low_dim_keys']), 'rgb': list(im['image_keys'])}
        self.obs_utils = ObsUtils
        ObsUtils.initialize_obs_modality_mapping_from_dict(self.modalities)
        env_meta = json.loads((root/im['env_meta']).read_text())
        env_meta['reward_shaping'] = False
        env = EnvUtils.create_env_from_metadata(env_meta=env_meta, render=False, render_offscreen=False,
                                                use_image_obs=True)
        env.env.hard_reset = False  # as ReinFlow's make_async
        shape_meta = dict(obs=dict(rgb=dict(shape=list(im['img_shape'])), state=dict(shape=[im['obs_dim']])),
                          action=dict(shape=[im['action_dim']]))
        self.env = RobomimicImageWrapper(env, shape_meta=shape_meta, normalization_path=str(repo_path(im['normalization'])),
                                         low_dim_keys=list(im['low_dim_keys']), image_keys=list(im['image_keys']))
        self.cfg, self.bc, self.t = cfg, bc, 0

    def observation(self, obs):
        dev = self.bc.mean.device
        rgb = torch.as_tensor(np.asarray(obs['rgb'], dtype=np.float32), device=dev)[None]
        state = torch.as_tensor(np.asarray(obs['state'], dtype=np.float32), device=dev)[None]
        feat = self.bc.features(rgb, state)[0].double().cpu().numpy()
        s = np.concatenate([feat, [1-self.t/self.cfg['horizon']]])
        if not np.isfinite(s).all():
            raise FloatingPointError('Invalid observation features')
        return s

    def activate(self):
        """Call before anything that renders. robosuite 1.4.1 renders into whatever OpenGL context is
        current (MjRenderContext.render/read_pixels never call make_current), so with several envs in one
        process (training + evaluation env, or tests) each env must make its own context current first.
        Also restores this env's robomimic key -> modality table (one global table per process)."""
        self.obs_utils.initialize_obs_modality_mapping_from_dict(self.modalities)
        context = self.env.env.env.sim._render_context_offscreen
        if context is None:
            raise RuntimeError('Image env has no offscreen render context')
        context.gl_ctx.make_current()

    def reset(self, seed):
        self.t = 0
        self.activate()
        self.last_obs = self.env.reset(options={'seed': int(seed)})
        return self.observation(self.last_obs)

    def fingerprints(self, s):
        """Hashes of the current state at three levels: the simulator scene (time, qpos, qvel and the model
        fields robosuite edits on reset), the raw camera image, and the observation s the learners see.
        Two episodes start identically only if all three match."""
        sim = self.env.env.env.sim
        model = sim.model._model
        scene = np.concatenate([np.asarray(sim.get_state().flatten(), dtype=np.float64)]
                               + [np.asarray(getattr(model, k), dtype=np.float64).ravel() for k in SCENE_MODEL_FIELDS])
        return dict(scene=digest(scene), image=digest(np.asarray(self.last_obs['rgb'])), observation=digest(s))

    def step(self, command):
        command = np.asarray(command, dtype=np.float64)
        if command.shape != (self.cfg['image']['action_dim'],) or not np.isfinite(command).all() \
                or np.abs(command).max() > 1:
            raise ValueError('Invalid normalized action')
        self.activate()
        obs, raw, _, _ = self.env.step(command)
        self.last_obs = obs
        self.t += 1
        success = bool(self.env.env.is_success()['task'])
        timeout = self.t >= self.cfg['horizon']
        reward = self.cfg['reward_scale']*float(success)+self.cfg['reward_bias']
        return self.observation(obs), reward, success or timeout, dict(success=success, timeout=timeout,
                                                                         raw_reward=float(raw))

    def close(self):
        pass


class ImageReplay:
    """(state, flattened (H, 7) chunk, discounted reward sum, next state, done, gamma^n)."""
    def __init__(self, obs_dim, chunk, action_dim, capacity, seed=0):
        if capacity < 1:
            raise ValueError('Replay capacity must be positive')
        self.obs_dim, self.shape, self.capacity = obs_dim, (chunk, action_dim), capacity
        self.rows, self.pos = [], 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def add(self, s, chunk, reward, ns, done, discount):
        s, chunk, ns = [np.asarray(v, dtype=np.float64) for v in (s, chunk, ns)]
        if s.shape != (self.obs_dim,) or ns.shape != s.shape or chunk.shape != self.shape:
            raise ValueError('Invalid chunk transition dimensions')
        for name, value in [('state', s), ('chunk', chunk), ('reward', reward), ('next state', ns)]:
            finite(value, name)
        if np.abs(chunk).max() > 1:
            raise ValueError('Chunk actions must lie in [-1, 1]')
        if done not in (0, 1, False, True) or not 0 < discount <= 1:
            raise ValueError('Invalid terminal flag or discount')
        row = (s.copy(), chunk.reshape(-1).copy(), float(reward), ns.copy(), float(done), float(discount))
        if len(self) < self.capacity:
            self.rows.append(row)
        else:
            self.rows[self.pos] = row
        self.pos = (self.pos+1) % self.capacity

    def batch(self, size):
        if not self.rows or size < 1:
            raise ValueError('Cannot sample empty replay or a nonpositive batch')
        indices = self.rng.integers(len(self), size=size)
        return tuple(tensor(np.stack(x)) for x in zip(*(self.rows[i] for i in indices)))


@torch.no_grad()
def act(flow, learner, state, generator, steps, baseline=False):
    """One (H, 7) normalized action chunk. baseline: prior noise from `generator` (CPU, so the noise
    stream is the same for every arm and device); otherwise the learner's latent actor."""
    s = tensor(state)[None].to(flow.mean.device)
    if isinstance(baseline, tuple) or (baseline is False and hasattr(learner, 'sde')):
        # joint_sde: baseline=(steer, correct) selects an ablation of the chain; False is the full policy
        stages = baseline if isinstance(baseline, tuple) else (True, True)
        plan = learner.sample(s, learner.sde_steps(), *stages, generator=generator)
        return plan.reshape(flow.chunk, flow.action_dim).cpu().numpy(), None
    if baseline:
        z = torch.randn(1, flow.dim, dtype=s.dtype, device=generator_device(generator, s.device),
                        generator=generator).to(s.device)
    else:
        z = learner.actor.sample(state_features(flow, s), generator=generator)
    plan = flow.decode(s, z, steps).reshape(flow.chunk, flow.action_dim)
    return plan.cpu().numpy(), z[0].cpu().numpy()


def evaluate(cfg, base, learner, env=None):
    """Paired arms on the same seeds and base noise: bc (BC, prior noise), reshaped (corrected flow,
    prior noise; dual only), dsrl (learner's flow, learned noise). env: an ImageTask to reuse; training
    passes one made at its start, because a discarded env must never be freed mid-run: robosuite 1.4.1's
    MjRenderContext.__del__ frees MuJoCo's GL objects in whatever GL context is current (usually the
    training env's), and render context <-> sim is a reference cycle, so the garbage collector frees it at
    an arbitrary time. That wiped the training env's buffers (broken images) in job 12783249."""
    d, gamma = cfg['dsrl'], cfg['gamma']
    arms = [('bc', base, True)]
    sde = hasattr(learner, 'sde')
    if sde:   # joint_sde ablations: (steer, correct)
        arms += [('bc_sde', base, (False, False)), ('reshaped', base, (False, True)),
                 ('steer_only', base, (True, False)), ('dsrl', base, (True, True))]
    else:
        if learner.flow is not base:
            arms.append(('reshaped', learner.flow, True))
        arms.append(('dsrl', learner.flow, False))
    modules = tuple(m for m in (base, learner.flow, learner.actor, learner.action_critic, learner.noise_critic,
                                learner.target, learner.correction if sde else None) if m is not None)
    before, modes = [fingerprint(m) for m in modules], [m.training for m in modules]
    updates, np_state, result = learner.updates, np.random.get_state(), {}
    bc_starts, max_start_diff = {}, {}
    own_env = env is None
    if own_env:
        env = ImageTask(cfg, base)
    try:
        for m in modules:
            m.eval()
        with torch.random.fork_rng(devices=[base.mean.device] if base.mean.is_cuda else []):
            for method, flow, baseline in arms:
                episodes = []
                for ep in range(d['eval_episodes']):
                    reset_seed = d['eval_seed']+ep
                    g = torch.Generator().manual_seed(reset_seed+100000)
                    s = env.reset(reset_seed)
                    start = env.fingerprints(s)
                    if method == 'bc':
                        bc_starts[reset_seed] = s
                    else:
                        max_start_diff[method] = max(max_start_diff.get(method, 0.),
                                                     float(np.abs(s-bc_starts[reset_seed]).max()))
                    done, reward_sum, discounted, n = False, 0., 0., 0
                    while not done:
                        plan, _ = act(flow, learner, s, g, d['flow_steps'], baseline)
                        for command in plan:
                            s, r, done, info = env.step(command)
                            discounted += gamma**n*r; reward_sum += r; n += 1
                            if done:
                                break
                    episodes.append(dict(seed=reset_seed, success=bool(info['success']), steps=n,
                                         return_sum=reward_sum, discounted_return=discounted,
                                         initial_scene_sha256=start['scene'], initial_image_sha256=start['image'],
                                         initial_observation_sha256=start['observation']))
                result[method] = dict(success_rate=float(np.mean([e['success'] for e in episodes])),
                    mean_discounted_return=float(np.mean([e['discounted_return'] for e in episodes])),
                    environment_steps=sum(e['steps'] for e in episodes), episodes=episodes)
    finally:
        if own_env:
            env.close()
        np.random.set_state(np_state)
        for m, mode in zip(modules, modes):
            m.train(mode)
    assert before == [fingerprint(m) for m in modules] and updates == learner.updates
    # How identical each arm's starts were to the BC arm's, per level (recorded, not asserted: a mismatch
    # is reported with the results instead of discarding the run; see ImageTask.fingerprints).
    pairing = {}
    for method, _, _ in arms[1:]:
        pairs = list(zip(result['bc']['episodes'], result[method]['episodes']))
        pairing[method] = {f'{k}_identical': sum(a[f'initial_{k}_sha256'] == b[f'initial_{k}_sha256'] for a, b in pairs)
                           for k in ('scene', 'image', 'observation')}
        pairing[method].update(starts=len(pairs), max_observation_abs_diff=max_start_diff.get(method, 0.))
    result.update(pairing=pairing, evaluation_did_not_train=True, chunk=base.chunk,
                  evaluation_steps=sum(result[m]['environment_steps'] for m, _, _ in arms))
    return result


def save_checkpoint(path, cfg, bc_info, base, learner, training_steps):
    torch.save(dict(schema='flowq.img_rl.v1', config=cfg, bc_checkpoint_sha256=bc_info['checkpoint_sha256'],
                    bc_fingerprint=fingerprint(base), learner=learner.state_dict(),
                    training_env_steps=training_steps), path)


def load_checkpoint(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck.get('schema') != 'flowq.img_rl.v1':
        raise ValueError('Not an image RL checkpoint')
    cfg = ck['config']
    validate_config(cfg)
    base, info = load_bc(cfg, device)
    if info['checkpoint_sha256'] != ck['bc_checkpoint_sha256'] or info['fingerprint'] != ck['bc_fingerprint']:
        raise ValueError('Frozen BC checkpoint or weights differ from training')
    learner = make_learner(base, cfg)
    learner.load_state_dict(ck['learner'])
    return cfg, base, info, learner


def train(cfg, out, device='cpu'):
    validate_config(cfg)
    d, gamma = cfg['dsrl'], cfg['gamma']
    dual = d.get('dual')
    if not d['warmup_episodes']:
        raise ValueError('Image RL needs BC warmup episodes')
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    seed(d['seed'])
    device = torch.device(device)
    base, bc_info = load_bc(cfg, device)
    initial = fingerprint(base)
    learner = make_learner(base, cfg)
    replay = ImageReplay(base.obs_dim+1, base.chunk, base.action_dim, d['replay_capacity'], d['seed']+1)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'config.json', cfg)
    write_json(out/'device.json', dict(device_info(device), bc=bc_info))
    start, noise_rng = time.perf_counter(), torch.Generator().manual_seed(d['seed']+100)
    warmup_steps = online_steps = evaluation_steps = decisions = 0
    episodes, evaluations, update_seconds = [], [], 0.

    def run_chunk(env, s, flow, baseline):
        """Execute one chunk; store one transition. Returns next state, steps, raw reward, done, info."""
        plan, _ = act(flow, learner, s, noise_rng, d['flow_steps'], baseline)
        discounted, raw, n = 0., 0., 0
        for command in plan:
            ns, r, done, info = env.step(command)
            discounted += gamma**n*r; raw += r; n += 1
            if done:
                break
        replay.add(s, plan, discounted, ns, done, gamma**n)
        return ns, n, raw, done, info

    env = ImageTask(cfg, base)
    eval_env = ImageTask(cfg, base)  # one evaluation env for the whole run (see evaluate)
    try:
        for ep in range(d['warmup_episodes']):
            s, done, n, ret = env.reset(d['seed']+1000+ep), False, 0, 0.
            while not done:
                s, k, r, done, info = run_chunk(env, s, base, True)
                n += k; ret += r
            warmup_steps += n
            episodes.append(dict(stage='warmup', episode=ep, steps=n, success=bool(info['success']), return_sum=ret))
            print(json.dumps(episodes[-1]), flush=True)
        warmup = [e for e in episodes if e['stage'] == 'warmup']
        write_json(out/'warmup.json', dict(episodes=len(warmup), successes=sum(e['success'] for e in warmup),
            environment_steps=warmup_steps, decisions=len(replay),
            retained_positive_reward_transitions=sum(row[2] > 0 for row in replay.rows)))

        with (out/'updates.jsonl').open('w') as log:
            def update(train_actor, stage):
                nonlocal update_seconds
                tick = time.perf_counter()
                metrics = learner.update(replay.batch(d['batch_size']), train_actor=train_actor)
                elapsed = time.perf_counter()-tick
                update_seconds += elapsed
                if learner.updates % d['log_stride'] == 0 or learner.updates == 1:
                    log.write(json.dumps(dict(stage=stage, update=learner.updates,
                        training_env_steps=warmup_steps+online_steps, update_seconds=elapsed,
                        **metrics), allow_nan=False)+'\n')
                    log.flush()

            def evaluate_now():
                nonlocal evaluation_steps
                ev = evaluate(cfg, base, learner, eval_env)
                ev['training_env_steps'] = warmup_steps+online_steps
                ev['online_env_steps'] = online_steps
                evaluations.append(ev); evaluation_steps += ev['evaluation_steps']
                write_json(out/'evaluations.json', evaluations)
                save_checkpoint(out/'img_rl.pt', cfg, bc_info, base, learner, warmup_steps+online_steps)

            for _ in range(d['critic_warmup_updates']):
                update(False, 'critic_warmup')
            for _ in range(d['pretrain_updates']):
                update(True, 'pretrain')

            ep, n, ret = 0, 0, 0.
            next_eval = d['eval_interval']
            s = env.reset(d['seed']+200000)
            while online_steps < d['online_steps']:
                s, k, r, done, info = run_chunk(env, s, learner.flow, False)
                online_steps += k; decisions += 1; n += k; ret += r
                for _ in range(d['utd']):
                    update(True, 'online')
                if done:
                    episodes.append(dict(stage='online', episode=ep, steps=n, success=bool(info['success']),
                                         return_sum=ret, training_env_steps=warmup_steps+online_steps))
                    print(json.dumps(episodes[-1]), flush=True)
                    ep += 1; n, ret = 0, 0.
                    if online_steps < d['online_steps']:
                        s = env.reset(d['seed']+200000+ep)
                if online_steps >= next_eval or online_steps >= d['online_steps']:
                    evaluate_now()
                    while next_eval <= online_steps:
                        next_eval += d['eval_interval']
            if not d['online_steps']:
                evaluate_now()
    finally:
        env.close()
        eval_env.close()
    assert fingerprint(base) == initial
    assert all(not p.requires_grad and p.grad is None for p in base.parameters())
    assert learner.updates == d['critic_warmup_updates']+d['pretrain_updates']+decisions*d['utd']
    save_checkpoint(out/'img_rl.pt', cfg, bc_info, base, learner, warmup_steps+online_steps)
    report = dict(algorithm=('Image chunk joint SDE' if d.get('joint_sde') is not None else
                             'Image chunk dual RL' if dual is not None else 'Image chunk DSRL'), chunk=base.chunk,
        bc=bc_info, frozen_unchanged=True, config=cfg, flow_updates=getattr(learner, 'flow_updates', 0),
        warmup_env_steps=warmup_steps, online_env_steps=online_steps, online_decisions=decisions,
        training_env_steps=warmup_steps+online_steps, evaluation_env_steps=evaluation_steps,
        updates=learner.updates, retained_replay_transitions=len(replay), learner_update_seconds=update_seconds,
        mean_update_seconds=update_seconds/max(learner.updates, 1), partial_online_episode_steps=n,
        compute=device_info(device), episodes=episodes, evaluations=evaluations,
        seconds=time.perf_counter()-start)
    write_json(out/'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train', help='BC warmup, then image chunk DSRL or dual RL')
    t.add_argument('--config', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--seed', type=int)
    t.add_argument('--device', default='auto')
    e = sub.add_parser('eval', help='Paired bc / reshaped / dsrl evaluation of a saved learner')
    e.add_argument('--checkpoint', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--episodes', type=int)
    e.add_argument('--seed', type=int)
    e.add_argument('--device', default='auto')
    args = parser.parse_args()
    deterministic_gpu()
    device = resolve_device(args.device)
    if args.command == 'train':
        cfg = json.loads(Path(args.config).read_text())
        if args.seed is not None:
            cfg['dsrl']['seed'] = args.seed
        train(cfg, args.out, device=device)
    else:
        if Path(args.out).exists():
            raise FileExistsError(args.out)
        cfg, base, info, learner = load_checkpoint(args.checkpoint, device)
        cfg = copy.deepcopy(cfg)
        if args.episodes is not None:
            cfg['dsrl']['eval_episodes'] = args.episodes
        if args.seed is not None:
            cfg['dsrl']['eval_seed'] = args.seed
        validate_config(cfg); seed(cfg['dsrl']['seed'])
        report = evaluate(cfg, base, learner)
        # bc_checkpoint, not bc: 'bc' is the BC arm's evaluation
        report.update(compute=device_info(device), config=cfg, bc_checkpoint=info,
                      checkpoint_sha256=sha256(args.checkpoint))
        write_json(args.out, report)


if __name__ == '__main__':
    main()
