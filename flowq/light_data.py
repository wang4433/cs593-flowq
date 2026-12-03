"""State-only PushT and Minari (D4RL) demonstration preparation.

Only original demonstration state/action arrays are used. Whole episodes are split
before chunking; no trajectory crosses the training/validation boundary.

  python -m flowq.light_data --config configs/pen_human_light.json      (task, chunk, dataset from a config)
  python -m flowq.light_data --task pusht --chunk 4                       (original form; pusht / pointmaze)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/light'
MINARI_ID = 'D4RL/pointmaze/umaze-v2'  # the original 'pointmaze' task, whose configs have no 'dataset' key
PUSHT_URL = 'https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def dataset_id(cfg):
    """Minari dataset of a (non-PushT) light config."""
    if cfg.get('dataset'):
        return cfg['dataset']
    if cfg['task'] == 'pointmaze':
        return MINARI_ID
    raise ValueError(f"Config for task {cfg['task']!r} needs a 'dataset' (Minari dataset id)")


def features(task, observation):
    """PushT: [agent_x, agent_y, block_x, block_y, sin, cos of angle]. Goal-conditioned Minari
    observations (dict): observation + desired_goal. Plain vector observations: as they are."""
    if task == 'pusht':
        s = np.asarray(observation, dtype=np.float64)
        return np.concatenate([s[..., :4], np.sin(s[..., 4:5]), np.cos(s[..., 4:5])], -1)
    if isinstance(observation, dict):
        if 'desired_goal' not in observation or not isinstance(observation['observation'], np.ndarray) \
                or not isinstance(observation['desired_goal'], np.ndarray):
            raise ValueError('Dict observations need array observation and desired_goal entries')
        return np.concatenate([observation['observation'], observation['desired_goal']], -1).astype(np.float64)
    return np.asarray(observation, dtype=np.float64)


def minari_dataset(dataset=MINARI_ID):
    os.environ['MINARI_DATASETS_PATH'] = str(DATA/'minari')
    import minari
    return minari.load_dataset(dataset)


def prepare(task, chunk, dataset=None):
    DATA.mkdir(parents=True, exist_ok=True)
    episodes, extra = [], {}
    if task == 'pusht':
        import zarr
        archive = DATA/'raw/pusht.zip'
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            tmp = archive.with_suffix('.part')
            urllib.request.urlretrieve(PUSHT_URL, tmp)
            tmp.replace(archive)
        with zarr.ZipStore(str(archive), mode='r') as store:
            root = zarr.open_group(store, mode='r', path='pusht/pusht_cchi_v7_replay.zarr')
            states, actions = features(task, root['data/state'][:]), root['data/action'][:]/256.-1.
            start = 0
            for end in root['meta/episode_ends'][:]:
                end = int(end)
                episodes.append((states[start:end], actions[start:end]))
                start = end
        provenance = dict(url=PUSHT_URL, archive_sha256=sha(archive))
    else:
        dataset = dataset or dataset_id(dict(task=task))
        os.environ['MINARI_DATASETS_PATH'] = str(DATA/'minari')
        import minari
        try:
            ds = minari.load_dataset(dataset)
        except FileNotFoundError:
            minari.download_dataset(dataset)
            ds = minari.load_dataset(dataset)
        for ep in ds.iterate_episodes():
            n = len(ep.actions)
            episodes.append((features(task, ep.observations)[:n], np.asarray(ep.actions)))
        # This dataset's own files (the original pointmaze manifest hashed all of data/light/minari).
        files = sorted((DATA/'minari'/dataset).rglob('*'))
        provenance = dict(dataset_id=dataset, files={str(p.relative_to(DATA)): sha(p)
                          for p in files if p.is_file()})
        meta = ds.storage.metadata
        # Episode length of the evaluation env that Task recovers (JSON env spec in the metadata).
        spec = meta.get('eval_env_spec') or meta.get('env_spec')
        spec = json.loads(spec) if isinstance(spec, str) else (spec or {})
        extra = dict(dataset_id=dataset, horizon=spec.get('max_episode_steps'),
                     reference_scores=dict(min=meta.get('ref_min_score'), max=meta.get('ref_max_score')))
    order = np.random.default_rng(123).permutation(len(episodes))
    nvalid = max(1, len(order)//10)
    splits = {'valid': order[:nvalid], 'train': order[nvalid:]}
    arrays, used = {}, {}
    for name, ids in splits.items():
        ss, aa, selected, count = [], [], [], 0
        for i in ids:
            s, a = episodes[i]
            if not len(a):
                continue
            if not np.isfinite(s).all() or not np.isfinite(a).all() or np.abs(a).max() > 1+1e-6:
                raise ValueError('Invalid demonstration coordinates')
            if len(s) != len(a):
                raise ValueError('State/action alignment mismatch')
            # Last-action padding is only at this demonstration's endpoint.
            indices = np.minimum(np.arange(len(a))[:, None]+np.arange(chunk), len(a)-1)
            ss.append(s); aa.append(np.clip(a, -1, 1)[indices].reshape(len(a), -1))
            selected.append(int(i)); count += len(a)
            if count >= (200000 if name == 'train' else 20000):
                break
        arrays[name+'_states'] = np.concatenate(ss)
        arrays[name+'_actions'] = np.concatenate(aa)
        used[name] = selected
    path = DATA/f'{task}_h{chunk}.npz'
    np.savez_compressed(path, **arrays)
    manifest = dict(task=task, chunk=chunk, split_seed=123, episodes=used,
                    source=provenance, data_sha256=sha(path),
                    shapes={k:list(v.shape) for k,v in arrays.items()}, **extra)
    path.with_suffix('.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'episodes'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', help='light config: task, chunk and dataset are read from it')
    p.add_argument('--task')
    p.add_argument('--chunk', type=int)
    p.add_argument('--dataset', help='Minari dataset id (default: the pointmaze task\'s umaze-v2)')
    a = p.parse_args()
    if a.config:
        cfg = json.loads(Path(a.config).read_text())
        task, chunk, dataset = cfg['task'], cfg['chunk'], (None if cfg['task'] == 'pusht' else dataset_id(cfg))
    else:
        if not a.task or a.chunk is None:
            p.error('give --config, or --task and --chunk')
        task, chunk, dataset = a.task, a.chunk, a.dataset
    if chunk < 1:
        p.error('chunk must be positive')
    prepare(task, chunk, dataset)
