"""How DSRL steering and the dual(-aware) correction change the image policy's actions.

Part 1 (actions): along BC's own trajectories (held-out seeds 60000+, BC with prior noise), at every
decision compute, on the SAME noise draw z0 (steered noise = actor mean + actor std * z0, as in the
evaluation): BC chunk, DSRL chunk (BC flow, DSRL actor noise), dual_aware steering only (BC flow,
its actor noise), dual_aware correction only (corrected flow, z0), dual_aware full (corrected flow,
its actor noise); the chunk's spread over 64 random noises; and each learner's twin-min critic value.
Part 2 (failures): bc / dsrl / dual_aware arms (as in flowq.img_rl.evaluate) on held-out seeds; each
episode classified from the simulator (can lifted? success?).

Usage (GPU, cs593-img env, from the repo root):
  python final_results/scripts/img_action_analysis.py runs/img_rl_<job>_can OUT_JSON [part1 episodes] [part2 episodes]
The failure classification (part 2) tracks the can, so it is only meaningful for Can runs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]   # <repo>/final_results/scripts/img_action_analysis.py
sys.path[:0] = [str(REPO), str(REPO/'shims')]
from flowq.dsrl import state_features  # noqa: E402
from flowq.flow import DTYPE, tensor  # noqa: E402
from flowq.img_rl import ImageTask, act, deterministic_gpu, load_checkpoint  # noqa: E402

DIMS = ['dx', 'dy', 'dz', 'rot_x', 'rot_y', 'rot_z', 'gripper']


def can_height(env):
    try:
        e = env.env.env.env
        return float(e.sim.data.body_xpos[e.obj_body_id['Can']][2])
    except Exception:
        return float('nan')


def per_dim(a, b):
    return (a-b).abs().view(-1, 7).mean(0).tolist()   # mean over the 4 chunk steps, per action dim


def part1(run, n_ep, have_aware, steps=8):
    dev = torch.device('cuda')
    rows = []
    for s in range(3):
        cfg, base, _, dsrl = load_checkpoint(f'{run}/dsrl_s{s}/img_rl.pt', dev)
        aware = load_checkpoint(f'{run}/dual_aware_s{s}/img_rl.pt', dev)[3] if have_aware else None
        env = ImageTask(cfg, base)
        for ep in range(n_ep):
            seed = 60000+ep
            x, done = env.reset(seed), False
            z_can0 = can_height(env)
            g = torch.Generator().manual_seed(seed+100000)
            while not done:
                S = tensor(x)[None].to(dev)
                z0 = torch.randn(1, base.dim, dtype=DTYPE, generator=g).to(dev)
                with torch.no_grad():
                    a_bc = base.decode(S, z0, steps)
                    Z = torch.randn(64, base.dim, dtype=DTYPE, device=dev)
                    spread = base.decode(S.repeat(64, 1), Z, steps).std(0).view(-1, 7).mean(0).tolist()
                    dd = dsrl.actor.distribution(state_features(base, S))
                    z_d = dd.mean+dd.scale*z0
                    a_d = base.decode(S, z_d, steps)
                    qd = lambda a: float(dsrl.action_value(dsrl.action_critic, S, a))
                    row = dict(seed=s, ep=ep, t=env.t, lift=can_height(env)-z_can0, grip_bc=float(a_bc.view(-1, 7)[0, 6]),
                               z_shift_dsrl=float((z_d-z0).abs().mean()), spread=spread, d_dsrl=per_dim(a_d, a_bc),
                               q_dsrl_gain=qd(a_d)-qd(a_bc))
                    if aware is not None:
                        da = aware.actor.distribution(state_features(aware.flow, S))
                        z_a = da.mean+da.scale*z0
                        a_as, a_ac, a_af = base.decode(S, z_a, steps), aware.flow.decode(S, z0, steps), aware.flow.decode(S, z_a, steps)
                        qa = lambda a: float(aware.action_value(aware.action_critic, S, a))
                        q_bc = qa(a_bc)
                        row.update(z_shift_aware=float((z_a-z0).abs().mean()), d_aware_steer=per_dim(a_as, a_bc),
                                   d_aware_corr=per_dim(a_ac, a_bc), d_aware_full=per_dim(a_af, a_bc),
                                   q_aware_gain=qa(a_af)-q_bc, q_aware_corr_gain=qa(a_ac)-q_bc, q_aware_steer_gain=qa(a_as)-q_bc)
                rows.append(row)
                for c in a_bc.view(-1, 7).cpu().numpy():
                    x, _, done, _ = env.step(c)
                    if done:
                        break
        print(f'part1 seed {s}: {sum(r["seed"] == s for r in rows)} decisions', flush=True)
    return rows


def part2(run, n_ep, have_aware, steps=8):
    dev = torch.device('cuda')
    cfg, base, _, dsrl = load_checkpoint(f'{run}/dsrl_s0/img_rl.pt', dev)
    arms = [('bc', base, dsrl, True), ('dsrl', base, dsrl, False)]
    if have_aware:
        aware = load_checkpoint(f'{run}/dual_aware_s0/img_rl.pt', dev)[3]
        arms += [('aware_corr_only', aware.flow, aware, True), ('aware_full', aware.flow, aware, False)]
    env = ImageTask(cfg, base)
    out = {}
    for name, flow, learner, baseline in arms:
        eps = []
        for ep in range(n_ep):
            seed = 60000+ep
            x, done = env.reset(seed), False
            z0 = can_height(env)
            g = torch.Generator().manual_seed(seed+100000)
            lift, first_lift, n = 0., None, 0
            while not done:
                plan, _ = act(flow, learner, x, g, steps, baseline)
                for c in plan:
                    x, _, done, info = env.step(c)
                    n += 1
                    h = can_height(env)-z0
                    if h > .03 and first_lift is None:
                        first_lift = n
                    lift = max(lift, h)
                    if done:
                        break
            final = can_height(env)-z0
            mode = ('success' if info['success'] else 'never lifted' if lift < .03
                    else 'lifted, then dropped' if final < .01 else 'lifted, not placed (timeout)')
            eps.append(dict(seed=seed, success=bool(info['success']), steps=n, max_lift=lift, first_lift_step=first_lift, mode=mode))
        out[name] = eps
        print(f'part2 {name}: ' + ', '.join(f"{m} {sum(e['mode'] == m for e in eps)}" for m in sorted({e['mode'] for e in eps})), flush=True)
    return out


def summarize(rows, fails):
    def mean_dims(key, sel=lambda r: True):
        v = np.array([r[key] for r in rows if key in r and sel(r)])
        return v.mean(0) if len(v) else None
    print('\nPART 1: mean |change| per action dimension (normalized units, actions in [-1, 1]), averaged over decisions')
    print(f"{'':28}" + ''.join(f'{d:>9}' for d in DIMS))
    for key, label in [('spread', 'BC spread over noise'), ('d_dsrl', 'DSRL vs BC'), ('d_aware_steer', 'aware steering vs BC'),
                       ('d_aware_corr', 'aware correction vs BC'), ('d_aware_full', 'aware full vs BC')]:
        m = mean_dims(key)
        if m is not None:
            print(f'{label:28}' + ''.join(f'{x:9.4f}' for x in m))
    for key in ('z_shift_dsrl', 'z_shift_aware'):
        v = [r[key] for r in rows if key in r]
        if v:
            print(f'{key}: mean |steered noise - prior noise| per dim = {np.mean(v):.4f} (prior noise itself has mean |z| = 0.80)')
    for key in ('q_dsrl_gain', 'q_aware_steer_gain', 'q_aware_corr_gain', 'q_aware_gain'):
        v = np.array([r[key] for r in rows if key in r])
        if len(v):
            print(f'critic-predicted gain {key}: mean {v.mean():+.4f}, median {np.median(v):+.4f}, positive in {(v > 0).mean():.0%} of decisions')
    print('\nBy phase (can height above start, from the simulator): mean over action dims of |change|')
    phases = [('can on table (lift < 2 cm)', lambda r: not r['lift'] > .02), ('can lifted (>= 2 cm)', lambda r: r['lift'] > .02)]
    for label, sel in phases:
        n = sum(1 for r in rows if sel(r))
        parts = [f'{k}={mean_dims(k, sel).mean():.4f}' for k in ('spread', 'd_dsrl', 'd_aware_corr', 'd_aware_full') if mean_dims(k, sel) is not None]
        print(f'  {label:28} decisions {n:5}  ' + '  '.join(parts))
    if fails:
        print('\nPART 2: episode outcomes (seed-0 checkpoints)')
        for arm, eps in fails.items():
            modes = {}
            for e in eps:
                modes[e['mode']] = modes.get(e['mode'], 0)+1
            succ = [e['steps'] for e in eps if e['success']]
            lifts = [e['first_lift_step'] for e in eps if e['first_lift_step']]
            print(f"  {arm:16} {modes}  steps/success {np.mean(succ) if succ else float('nan'):.0f}  first lift at step {np.mean(lifts) if lifts else float('nan'):.0f}")
        bc = fails['bc']
        for arm in [a for a in fails if a != 'bc']:
            gained = [(b['mode'], x['mode']) for b, x in zip(bc, fails[arm]) if x['success'] and not b['success']]
            lost = [(b['mode'], x['mode']) for b, x in zip(bc, fails[arm]) if b['success'] and not x['success']]
            print(f'  {arm} vs bc: gained {len(gained)} (bc was: {[m for m, _ in gained]}), lost {len(lost)} (now: {[m for _, m in lost]})')


if __name__ == '__main__':
    run, out = sys.argv[1], sys.argv[2]
    n1 = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    n2 = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    deterministic_gpu()
    have_aware = Path(f'{run}/dual_aware_s0/img_rl.pt').exists()
    rows = part1(run, n1, have_aware)
    fails = part2(run, n2, have_aware) if n2 > 0 else {}
    Path(out).write_text(json.dumps(dict(run=run, part1=rows, part2=fails))+'\n')
    summarize(rows, fails)
