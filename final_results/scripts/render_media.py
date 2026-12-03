"""Behaviour videos and filmstrips for every method, from identical held-out starts.

  python render_media.py state|image|light   (each in its own environment; see render_media.sh)

For each task: the seed-0 checkpoint of every method (BC = the frozen BC with random noise) replays held-out
starts 60000-60002 plus the first start where the methods' recorded held-out outcomes differ, using the
evaluation's own act() and noise seed (start + 100000), so the episodes are the held-out ones. Each replay's
outcome is checked against the recorded held-out result and written in the labels ("matches held-out" or not).
Writes media/videos/<task>/start<seed>_<method>.mp4, media/videos/<task>/start<seed>_side_by_side.mp4 and
media/images/<task>/start<seed>_filmstrip.png. All environments stay alive until the end (robosuite frees a
discarded env's GL objects in whatever context is current).
"""
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]   # <repo>/final_results/scripts/render_media.py
RUNS = REPO/'runs'
MEDIA = Path(__file__).resolve().parents[1]/'media'
sys.path[:0] = [str(REPO), str(REPO/'shims')]
SIZE, FPS, BASE_STARTS = 256, 20, [60000, 60001, 60002]
KEEP = []   # every env created, kept alive until exit

# task -> (BC flow or None, [(label, run dir, method dir, arm)])   arm 'bc' = frozen BC with random noise
STATE = {'can': ('runs/chunk_bc/can_stage1_h1/flow.pt',
                 [('BC', 'chunk_rl_12711426', 'dsrl', 'bc'), ('DSRL', 'chunk_rl_12711426', 'dsrl', 'dsrl'),
                  ('Dual', 'chunk_rl_12711426', 'dual', 'dsrl'), ('dual_aware', 'chunk_rl_12829103', 'dual', 'dsrl')]),
         'lift': ('runs/chunk_bc/lift_stage1_h1/flow.pt',
                  [('BC', 'chunk_rl_12764882', 'dsrl', 'bc'), ('DSRL', 'chunk_rl_12764882', 'dsrl', 'dsrl'),
                   ('Dual', 'chunk_rl_12764882', 'dual', 'dsrl'), ('dual_aware', 'chunk_rl_12829104', 'dual', 'dsrl')]),
         'square': ('runs/chunk_bc/h4_wide/flow_50000.pt',
                    [('BC', 'chunk_rl_12726860', 'dsrl', 'bc'), ('DSRL', 'chunk_rl_12726860', 'dsrl', 'dsrl'),
                     ('Dual', 'chunk_rl_12726860', 'dual', 'dsrl'), ('dual_aware', 'chunk_rl_12829105', 'dual', 'dsrl')])}
IMAGE = {'can': [('BC', 'img_rl_12813854_can', 'dsrl_kl01', 'bc'), ('DSRL', 'img_rl_12813854_can', 'dsrl_kl01', 'dsrl'),
                 ('dual_aware', 'img_rl_12813854_can', 'dual_aware_kl01', 'dsrl')],
         'square': [('BC', 'img_rl_12829315_square', 'dsrl_kl01', 'bc'), ('DSRL', 'img_rl_12829315_square', 'dsrl_kl01', 'dsrl'),
                    ('dual_aware', 'img_rl_12829315_square', 'dual_aware_kl01', 'dsrl')],
         'lift': [('BC', 'img_rl_12829207_lift', 'dsrl_kl01', 'bc'), ('DSRL', 'img_rl_12829207_lift', 'dsrl_kl01', 'dsrl'),
                  ('dual_aware', 'img_rl_12829207_lift', 'dual_aware_kl01', 'dsrl')]}
LIGHT_JOBS = {'pusht': ('12797031', '12798719', '12799619'), 'pointmaze': ('12797032', '12798720', '12799620'),
              'pointmaze_medium': ('12797741', '12798721', '12799621'), 'pen_human': ('12797742', '12798722', '12799622'),
              'door_human': ('12797743', '12798723', '12799623')}
LIGHT = {t: [('BC', f'light_{t}_{b}', 'dsrl', 'bc'), ('DSRL', f'light_{t}_{b}', 'dsrl', 'dsrl'), ('Dual', f'light_{t}_{b}', 'dual', 'dsrl'),
             ('dual_aware', f'light_{t}_{a}', 'dual_aware', 'dsrl'), ('Gated', f'light_{t}_{g}', 'gated', 'dsrl')]
         for t, (b, g, a) in LIGHT_JOBS.items()}


def recorded(run, method, arm):
    """Seed-0 held-out episodes {start: episode}."""
    return {e['seed']: e for e in json.loads((RUNS/run/f'{method}_s0'/'heldout.json').read_text())[arm]['episodes']}


def choose_starts(spec):
    recs = [recorded(r, m, a) for _, r, m, a in spec]
    starts = list(BASE_STARTS)
    for s in sorted(recs[0]):
        if s not in starts and len({rec[s]['success'] for rec in recs}) > 1:
            starts.append(s)
            break
    return starts, recs


def fit(frame):
    return np.asarray(Image.fromarray(np.ascontiguousarray(frame).astype(np.uint8)).resize((SIZE, SIZE)))


def tile(frame, text, colour):
    img = Image.fromarray(frame).convert('RGB')
    canvas = Image.new('RGB', (img.width, img.height+34), (255, 255, 255))
    canvas.paste(img, (0, 34))
    d = ImageDraw.Draw(canvas)
    for i, line in enumerate(text.split('\n')[:2]):
        d.text((6, 3+15*i), line, fill=colour)
    return np.asarray(canvas)


def write_outputs(task, start, results):
    import imageio.v2 as imageio
    vdir, idir = MEDIA/'videos'/task, MEDIA/'images'/task
    vdir.mkdir(parents=True, exist_ok=True); idir.mkdir(parents=True, exist_ok=True)
    labels = {}
    for label, frames, outcome in results:
        ok = outcome['success']
        labels[label] = (f"{label}: {'SUCCESS' if ok else 'fail'} in {outcome['steps']} steps\n"
                         f"{'matches held-out' if outcome['matches'] else 'differs from held-out record'}",
                         (0, 120, 0) if ok else (170, 0, 0))
        with imageio.get_writer(vdir/f'start{start}_{label}.mp4', fps=FPS, codec='libx264', quality=8) as w:
            for f in frames:
                w.append_data(tile(f, *labels[label]))
    n = max(len(f) for _, f, _ in results)
    with imageio.get_writer(vdir/f'start{start}_side_by_side.mp4', fps=FPS, codec='libx264', quality=8) as w:
        for i in range(n):
            w.append_data(np.concatenate([tile(f[min(i, len(f)-1)], *labels[l]) for l, f, _ in results], 1))
    rows = []
    for label, frames, _ in results:
        picks = [frames[min(int(q*(len(frames)-1)), len(frames)-1)] for q in (0, .2, .4, .6, .8, 1.)]
        rows.append(np.concatenate([tile(f, *(labels[label] if j == 0 else (f'{int(q*100)}% of episode', (60, 60, 60))))
                                    for j, (f, q) in enumerate(zip(picks, (0, .2, .4, .6, .8, 1.)))], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(idir/f'start{start}_filmstrip.png')
    print(f'  {task} start {start}: ' + ', '.join(f"{l} {'ok' if o['success'] else 'fail'}/{o['steps']}"
                                               f"{'' if o['matches'] else ' (!)'}" for l, _, o in results), flush=True)


def run_domain(specs, make_player, prefix):
    for task, spec in specs.items():
        try:
            spec_runs = spec[1] if isinstance(spec, tuple) else spec
            starts, recs = choose_starts(spec_runs)
            players = [(label, make_player(task, spec, label, run, method, arm)) for label, run, method, arm in spec_runs]
            for start in starts:
                results = []
                for (label, play), rec in zip(players, recs):
                    frames, success, steps, ret = play(start)
                    r = rec.get(start, {})
                    results.append((label, frames, dict(success=success, steps=steps,
                                                        matches=r.get('success') == success and r.get('steps') == steps)))
                write_outputs(f'{prefix}_{task}', start, results)
        except Exception:
            print(f'FAILED {prefix} {task}:\n{traceback.format_exc()}', flush=True)


def state_player(task, spec, label, run, method, arm):
    from flowq.chunk_rl import act, load_checkpoint
    from flowq.env import Task
    from flowq.runner import seed as seed_everything
    cfg, base, bc, learner = load_checkpoint(str(RUNS/run/f'{method}_s0'/'chunk_rl.pt'), str(REPO/spec[0]))
    seed_everything(cfg['dsrl']['seed'])
    for m in (base, learner.flow, learner.actor):
        m.eval()
    baseline = arm == 'bc'
    flow = base if baseline else learner.flow
    env = Task(cfg, bc['manifest']['env']); KEEP.append(env)

    def render():
        return fit(env.env.sim.render(width=SIZE, height=SIZE, camera_name='agentview')[::-1])

    def play(start):
        with torch.random.fork_rng():
            g = torch.Generator().manual_seed(start+100000)
            s, done, n, ret = env.reset(start), False, 0, 0.
            frames = [render()]
            while not done:
                plan, _ = act(flow, learner, s, g, cfg['dsrl']['flow_steps'], baseline)
                for c in plan:
                    s, r, done, info = env.step(c); n += 1; ret += r
                    frames.append(render())
                    if done:
                        break
        return frames, bool(info['success']), n, ret
    return play


def image_player(task, spec, label, run, method, arm):
    from flowq.img_rl import ImageTask, act, load_checkpoint
    cfg, base, _, learner = load_checkpoint(str(RUNS/run/f'{method}_s0'/'img_rl.pt'), torch.device('cuda'))
    for m in (base, learner.flow, learner.actor):
        m.eval()
    baseline = arm == 'bc'
    flow = base if baseline else learner.flow
    env = ImageTask(cfg, base); KEEP.append(env)

    def render():
        env.activate()
        scene = fit(env.env.env.env.sim.render(width=SIZE, height=SIZE, camera_name='agentview')[::-1])
        wrist = np.asarray(env.last_obs['rgb'], dtype=np.float32)   # what the policy sees (3, 96, 96)
        wrist = fit(np.clip(np.transpose(wrist, (1, 2, 0)), 0, 255))
        return np.concatenate([scene, wrist], 1)

    def play(start):
        with torch.random.fork_rng(devices=[0]):
            g = torch.Generator().manual_seed(start+100000)
            s, done, n, ret = env.reset(start), False, 0, 0.
            frames = [render()]
            while not done:
                plan, _ = act(flow, learner, s, g, cfg['dsrl']['flow_steps'], baseline)
                for c in plan:
                    s, r, done, info = env.step(c); n += 1; ret += r
                    frames.append(render())
                    if done:
                        break
        return frames, bool(info['success']), n, ret
    return play


def light_player(task, spec, label, run, method, arm):
    import gymnasium as gym
    from flowq.light_data import dataset_id, minari_dataset
    from flowq.light_rl import Task, act, load_bc, make_learner
    ck = torch.load(RUNS/run/f'{method}_s0'/'learner.pt', map_location='cpu', weights_only=False)
    cfg = ck['config']
    base, _ = load_bc(str(RUNS/f'light_{task}_{LIGHT_JOBS[task][0]}'/'bc'/'flow.pt'), 'cuda')
    learner = make_learner(base, cfg['learner'], ck['method']); learner.load_state_dict(ck['learner'])
    baseline = arm == 'bc'
    flow = base if baseline else learner.flow
    env = Task(cfg)
    env.env.close()   # same task, rebuilt with rendering (rendering does not change the dynamics)
    if cfg['task'] == 'pusht':
        import gym_pusht  # noqa: F401  (registration)
        env.env = gym.make('gym_pusht/PushT-v0', obs_type='state', render_mode='rgb_array', max_episode_steps=cfg['horizon'])
    else:
        import gymnasium_robotics
        gym.register_envs(gymnasium_robotics)
        env.env = minari_dataset(dataset_id(cfg)).recover_environment(eval_env=True, render_mode='rgb_array')
    KEEP.append(env)

    def play(start):
        with torch.random.fork_rng(devices=[0]):
            g = torch.Generator().manual_seed(start+100000)
            s, done, n, ret, hit = env.reset(start), False, 0, 0., False
            frames = [fit(env.env.render())]
            while not done:
                plan = act(flow, learner, s, g, cfg['learner']['flow_steps'], prior=baseline, chunk=cfg['chunk'])
                for a in plan:
                    s, r, done, success = env.step(a); n += 1; ret += r; hit |= success
                    frames.append(fit(env.env.render()))
                    if done:
                        break
        return frames, bool(hit), n, ret
    return play


if __name__ == '__main__':
    which = sys.argv[1]
    torch.set_num_threads(2)
    if which == 'state':
        run_domain(STATE, state_player, 'robomimic_state')
    elif which == 'image':
        from flowq.img_rl import deterministic_gpu
        deterministic_gpu()
        run_domain(IMAGE, image_player, 'robomimic_image')
    elif which == 'light':
        run_domain(LIGHT, light_player, 'light')
    else:
        raise SystemExit('usage: render_media.py state|image|light')
