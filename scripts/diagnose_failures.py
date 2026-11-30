"""Where do Square episodes fail? Replays the held-out paired evaluation of a saved chunk RL
checkpoint (same reset seeds and noise streams as flowq.chunk_rl.evaluate) while recording,
after every step, the grasp contact, nut height, nut-to-peg distance, success-region flag and
the executed gripper command with its classifier probability. The gripper is either sampled
(as in training and evaluation) or set to the head's most likely command; the categorical
draw is made in both cases, so both variants consume identical random streams.

  run        one policy / gripper variant -> <out>.json (episodes) + <out>.npz (per step)
  summarize  failure categories per policy family, sampled vs most-likely gripper (paired),
             and a check that every sampled run reproduces the earlier heldout.json exactly.
"""
import argparse
import glob
import hashlib
import json
import os

import numpy as np
import torch

from flowq.chunk_rl import decode_chunk, load_checkpoint
from flowq.dsrl import state_features
from flowq.env import Task
from flowq.flow import generator_device, tensor
from flowq.runner import seed as seed_everything

COLUMNS = ['grasp', 'nut_height', 'peg_xy_dist', 'eef_nut_dist', 'on_peg', 'gripper_cmd',
           'p_gripper_cmd', 'p_gripper_max']
HOLD, LIFT, NEAR = 3, .02, .05   # grasp run (steps), lift above the resting height (m), near the peg in xy (m)
SETTLE = 10   # the nut spawns ~6 cm above the table and lands within ~5 steps; its height here is the rest height


@torch.no_grad()
def act(flow, learner, state, generator, steps, baseline, gripper):
    """flowq.chunk_rl.act with an optional most-likely gripper; returns the plan and gripper probs."""
    s = tensor(state)[None].to(flow.mean.device)
    if baseline:
        z = torch.randn(1, flow.dim, dtype=s.dtype, device=generator_device(generator, s.device),
                        generator=generator).to(s.device)
    else:
        z = learner.actor.sample(state_features(flow, s), generator=generator)
    arm = decode_chunk(flow, s, z, steps).reshape(flow.chunk, 6)
    probs = torch.softmax(flow.gripper_logits(s), -1).flatten(0, 1)
    grip = torch.multinomial(probs.to(generator_device(generator, probs.device)), 1, generator=generator)-1
    if gripper == 'argmax':
        grip = probs.argmax(-1, keepdim=True)-1   # the draw above still advances the stream
    plan = torch.cat([arm, grip.to(arm.device, arm.dtype)], -1)
    return plan.cpu().numpy(), probs.cpu().numpy()


class Episodes:
    """One policy / gripper variant on the paired evaluation protocol of flowq.chunk_rl.evaluate."""
    def __init__(self, checkpoint, flow_path, arm, gripper):
        cfg, base, bc, learner = load_checkpoint(checkpoint, flow_path)
        seed_everything(cfg['dsrl']['seed'])      # as `flowq.chunk_rl eval`
        for m in (base, learner.flow, learner.actor):
            m.eval()
        self.flow, self.baseline = (base, True) if arm == 'bc' else (learner.flow, False)
        self.learner, self.gripper = learner, gripper
        self.gamma, self.steps = cfg['gamma'], cfg['dsrl']['flow_steps']
        self.env = Task(cfg, bc['manifest']['env'])
        self.sim = self.env.env
        self.references()

    def references(self):
        """Active nut and its peg; refreshed after every reset (a hard reset rebuilds the model)."""
        sim = self.sim
        self.nut = sim.nuts[sim.nut_id]
        self.nut_body = sim.obj_body_id[self.nut.name]
        self.peg_body = (sim.peg1_body_id, sim.peg2_body_id)[sim.nut_id]

    def signals(self, cmd, p_cmd, p_max):
        sim, d = self.sim, self.sim.sim.data
        nut_pos = np.array(d.body_xpos[self.nut_body])
        eef = np.array(d.site_xpos[sim.robots[0].eef_site_id])
        return [float(sim._check_grasp(gripper=sim.robots[0].gripper, object_geoms=self.nut.contact_geoms)),
                nut_pos[2]-sim.table_offset[2],
                float(np.linalg.norm(nut_pos[:2]-np.array(d.body_xpos[self.peg_body][:2]))),
                float(np.linalg.norm(eef-nut_pos)), float(sim.on_peg(nut_pos, sim.nut_id)), cmd, p_cmd, p_max]

    def play(self, reset_seed, on_step=None):
        """One episode; on_step(step, row) after the reset (step 0) and after every env step."""
        with torch.random.fork_rng():
            g = torch.Generator().manual_seed(reset_seed+100000)
            s = self.env.reset(reset_seed)
            self.references()
            initial = hashlib.sha256(s.tobytes()).hexdigest()
            rows, done, discounted, total, n = [self.signals(np.nan, np.nan, np.nan)], False, 0., 0., 0
            if on_step:
                on_step(0, rows[0])
            while not done:
                plan, probs = act(self.flow, self.learner, s, g, self.steps, self.baseline, self.gripper)
                for k, command in enumerate(plan):
                    s, r, done, info = self.env.step(command)
                    c = int(command[-1])
                    rows.append(self.signals(c, float(probs[k, c+1]), float(probs[k].max())))
                    discounted += self.gamma**n*r; total += r; n += 1
                    if on_step:
                        on_step(n, rows[-1])
                    if done:
                        break
        return (dict(seed=reset_seed, success=bool(info['success']), steps=n, return_sum=total,
                     discounted_return=discounted, initial_observation_sha256=initial),
                np.asarray(rows, dtype=np.float32))


def run(args):
    policy, episodes, arrays = Episodes(args.checkpoint, args.flow, args.arm, args.gripper), [], {}
    try:
        for ep in range(args.episodes):
            episode, arrays[f'ep{ep}'] = policy.play(args.seed+ep)
            episodes.append(episode)
    finally:
        policy.env.close()
    json.dump(dict(checkpoint=args.checkpoint, arm=args.arm, gripper=args.gripper, seed=args.seed,
                   columns=COLUMNS, episodes=episodes), open(args.out+'.json', 'w'), indent=1)
    np.savez_compressed(args.out+'.npz', **arrays)
    print(f"{os.path.basename(args.out)}: {sum(e['success'] for e in episodes)}/{len(episodes)} successes")


GRIPPER = {-1: 'OPEN', 0: 'HALF', 1: 'CLOSE'}


def video(args):
    """Render one held-out episode live (two cameras + per-step signals) as .mp4 and .webm."""
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from robosuite.utils.binding_utils import MjRenderContextOffscreen
    from render_bc_results import font
    ref = json.load(open(os.path.join(os.path.dirname(args.checkpoint), 'heldout.json')))
    expected = next(e for e in ref['bc' if args.arm == 'bc' else 'dsrl']['episodes'] if e['seed'] == args.episode_seed)
    policy = Episodes(args.checkpoint, args.flow, args.arm, args.gripper)
    cameras = [c for c in ('sideview', 'agentview') if c in policy.sim.sim.model.camera_names]
    outcome = f"{'SUCCESS' if expected['success'] else 'FAILED'} in {expected['steps']} steps"
    writers = {'mp4': imageio.get_writer(args.out+'.mp4', fps=args.fps, codec='libx264', quality=8,
                                         pixelformat='yuv420p', ffmpeg_params=['-movflags', '+faststart'])}
    try:   # webm is only for in-editor viewing (VS Code cannot play H.264); never fatal
        writers['webm'] = imageio.get_writer(args.out+'.webm', fps=args.fps, codec='libvpx-vp9', quality=None,
                                             ffmpeg_params=['-b:v', '0', '-crf', '34'])
    except Exception as error:
        print('webm writer unavailable:', error)
    state = {}

    def write(frame):
        for kind in list(writers):
            try:
                writers[kind].append_data(frame)
            except Exception as error:
                if kind == 'mp4':
                    raise
                print('webm writing failed, keeping mp4 only:', error)
                writers.pop(kind)

    def on_step(step, row):
        if step == 0:
            ctx = MjRenderContextOffscreen(policy.sim.sim, device_id=-1)
            ctx.vopt.geomgroup[0] = 0; ctx.vopt.geomgroup[1] = 1   # visual geoms only
            state['ctx'] = ctx
        views = [policy.sim.sim.render(width=640, height=480, camera_name=c)[::-1] for c in cameras]
        canvas = Image.new('RGB', (640*len(views), 600), '#111827')
        for i, v in enumerate(views):
            canvas.paste(Image.fromarray(np.ascontiguousarray(v)), (640*i, 56))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 8), f'Square | {args.label} | held-out seed {args.episode_seed}', font=font(24, True), fill='white')
        draw.text((16+640*(len(views)-1), 12), f'Result: {outcome}', font=font(20, True),
                  fill='#66e0ae' if expected['success'] else '#ffcb78')
        grasp, height, peg, _, on_peg, cmd, p_cmd, p_max = row
        line = (f'step {step:03d}  |  grasp {"YES" if grasp > .5 else "no "}  |  nut height {100*height:5.1f} cm'
                f'  |  nut-peg {100*peg:5.1f} cm' + ('  |  ON PEG' if on_peg > .5 else ''))
        draw.text((16, 544), line, font=font(18), fill='white')
        if not np.isnan(cmd):
            off = p_cmd < p_max
            draw.text((16, 570), f'gripper {GRIPPER[int(cmd)]} (p={p_cmd:.2f})' +
                      ('   OFF-MODE DRAW: not the most likely command' if off else ''),
                      font=font(18, off), fill='#ff7b7b' if off else '#cbd5e1')
        write(np.asarray(canvas))
    try:
        episode, _ = policy.play(args.episode_seed, on_step)
    finally:
        for kind, w in writers.items():
            try:
                w.close()
            except Exception as error:
                if kind == 'mp4':
                    raise
                print('webm close failed:', error)
        policy.env.close()
    same = episode['success'] == expected['success'] and episode['steps'] == expected['steps']
    print(f"{os.path.basename(args.out)}: {'SUCCESS' if episode['success'] else 'FAILED'} in {episode['steps']} steps "
          f"({'matches' if same else 'DIFFERS FROM'} the held-out evaluation)")


def classify(a):
    """Failure category of one episode's per-step array (row 0 = after reset)."""
    grasp, z, xy, on_peg = a[:, 0] > .5, a[:, 1], a[:, 2], a[:, 4] > .5
    cmd, p_cmd, p_max = a[:, 5], a[:, 6], a[:, 7]
    lifted = z >= z[min(SETTLE, len(z)-1)]+LIFT    # not z[0]: the nut is still falling at reset
    held, longest, drops = int(grasp[0]), int(grasp[0]), []
    for t in range(1, len(a)):
        if grasp[t-1] and not grasp[t] and held >= HOLD and lifted[t-1] and xy[t-1] > NEAR:
            w = slice(max(1, t-3), t+1)           # commands executed up to the lost contact
            opened = cmd[w] == -1
            drops.append('opened_offmode' if (opened & (p_cmd[w] < p_max[w])).any()
                         else 'opened_by_policy' if opened.any() else 'slipped')
        held = held+1 if grasp[t] else 0
        longest = max(longest, held)
    carrying = grasp & lifted & (xy > NEAR)
    offmode_opens = int((carrying[1:] & (cmd[1:] == -1) & (p_cmd[1:] < p_max[1:])).sum())
    if on_peg[1:].any():
        category = 'on_peg_not_released'
    elif (xy[1:] < NEAR).any():
        category = 'reached_peg_not_inserted'
    elif drops:
        category = 'dropped_'+drops[0]
    elif longest < HOLD:
        category = 'never_grasped'
    else:
        category = 'grasped_no_progress'
    return category, drops, offmode_opens


def summarize(args):
    from scipy import stats
    runs = {}
    for path in sorted(glob.glob(f'{args.dir}/*.json')):
        meta = json.load(open(path))
        if 'episodes' not in meta:
            continue
        name = os.path.basename(path)[:-5]
        npz = np.load(path[:-5]+'.npz')
        meta['arrays'] = [npz[f'ep{i}'] for i in range(len(meta['episodes']))]
        runs[name] = meta
    print(f'Thresholds: grasp run >= {HOLD} steps, lifted >= {LIFT} m above the resting height (step {SETTLE}), near peg < {NEAR} m (xy)')

    print('\nReproduction check (sampled gripper vs earlier heldout.json, episode by episode):')
    for name, r in runs.items():
        if r['gripper'] != 'sample':
            continue
        ref = json.load(open(os.path.join(args.reference, os.path.basename(os.path.dirname(r['checkpoint'])),
                                          'heldout.json')))['bc' if r['arm'] == 'bc' else 'dsrl']['episodes']
        same = (len(ref) == len(r['episodes'])
                and all(a['success'] == b['success'] and a['steps'] == b['steps']
                        and a['initial_observation_sha256'] == b['initial_observation_sha256']
                        for a, b in zip(r['episodes'], ref)))
        print(f"  {name:20} {'exact' if same else 'MISMATCH'}")

    def family(name):
        return name.split('_')[0]
    categories = ['never_grasped', 'grasped_no_progress', 'dropped_opened_offmode', 'dropped_opened_by_policy',
                  'dropped_slipped', 'reached_peg_not_inserted', 'on_peg_not_released']
    pooled = {}
    for name, r in runs.items():
        key = (family(name), r['gripper'])
        p = pooled.setdefault(key, dict(n=0, success=0, cats={c: 0 for c in categories}, offmode_eps=0,
                                        drops_in_success=0, episodes=[]))
        for e, a in zip(r['episodes'], r['arrays']):
            category, drops, offmode = classify(a)
            p['n'] += 1; p['success'] += e['success']; p['offmode_eps'] += offmode > 0
            if e['success']:
                p['drops_in_success'] += bool(drops)
            else:
                p['cats'][category] += 1
        p['episodes'].append((name, r['episodes']))
    print('\nFailures by category (pooled over seeds; held-out starts 60000+):')
    header = f"  {'policy':6} {'gripper':7} {'success':>9} " + ' '.join(f'{c[:20]:>20}' for c in categories)
    print(header)
    for (fam, grip), p in sorted(pooled.items()):
        print(f"  {fam:6} {grip:7} {p['success']:>4}/{p['n']:<4} " + ' '.join(f"{p['cats'][c]:>20}" for c in categories))
    print('\n  episodes with an off-mode gripper OPEN while carrying the nut away from the peg, and')
    print('  successful episodes that recovered from a drop:')
    for (fam, grip), p in sorted(pooled.items()):
        print(f"  {fam:6} {grip:7} off-mode opens in {p['offmode_eps']}/{p['n']} episodes; "
              f"recovered drops in {p['drops_in_success']}/{p['success']} successes")

    print('\nMost-likely vs sampled gripper, same starts and noise streams (paired):')
    for fam in sorted({f for f, _ in pooled}):
        if (fam, 'sample') not in pooled or (fam, 'argmax') not in pooled:
            continue
        a = dict(pooled[(fam, 'argmax')]['episodes']); s = dict(pooled[(fam, 'sample')]['episodes'])
        A, S = [], []
        for name in sorted(s):
            other = name.replace('_sample', '_argmax')
            if other in a:
                A += a[other]; S += s[name]
        gained = sum(x['success'] and not y['success'] for x, y in zip(A, S))
        lost = sum(y['success'] and not x['success'] for x, y in zip(A, S))
        ret = np.array([x['discounted_return']-y['discounted_return'] for x, y in zip(A, S)])
        p = stats.binomtest(gained, gained+lost).pvalue if gained+lost else 1.
        print(f"  {fam:6} most-likely {sum(x['success'] for x in A)}/{len(A)} vs sampled {sum(y['success'] for y in S)}"
              f"  (gained {gained}, lost {lost}, p={p:.3g}; return {ret.mean():+.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--checkpoint', required=True)
    r.add_argument('--flow', required=True)
    r.add_argument('--arm', choices=('bc', 'dsrl'), required=True)
    r.add_argument('--gripper', choices=('sample', 'argmax'), required=True)
    r.add_argument('--episodes', type=int, default=200)
    r.add_argument('--seed', type=int, default=60000)
    r.add_argument('--out', required=True)
    s = sub.add_parser('summarize')
    s.add_argument('--dir', required=True)
    s.add_argument('--reference', required=True, help='job directory holding the runs\' heldout.json')
    v = sub.add_parser('video')
    v.add_argument('--checkpoint', required=True)
    v.add_argument('--flow', required=True)
    v.add_argument('--arm', choices=('bc', 'dsrl'), required=True)
    v.add_argument('--gripper', choices=('sample', 'argmax'), default='sample')
    v.add_argument('--episode-seed', type=int, required=True)
    v.add_argument('--label', required=True)
    v.add_argument('--fps', type=int, default=20, help='20 = real time')
    v.add_argument('--out', required=True, help='path without extension')
    args = parser.parse_args()
    dict(run=run, summarize=summarize, video=video)[args.command](args)


if __name__ == '__main__':
    main()
