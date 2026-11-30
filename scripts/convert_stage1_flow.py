"""Re-save a stage-1 single-step Flow BC checkpoint (flowq.runner) as a chunk-1 flowq.chunk checkpoint.

A chunk-1 ChunkFlow is the stage-1 Flow: the same parameter names and shapes (net: obs+6+1 -> 6,
gripper: obs -> 3), normalization buffers, bounded velocity and draw order (noise, then gripper).
The weights are copied unchanged and nothing is trained, so flowq.chunk_rl can steer the
single-step BC policy. The source path and hash are recorded in the checkpoint's options.

  python scripts/convert_stage1_flow.py --flow runs/bc_local/can/bc/flow.pt \
      --out runs/chunk_bc/can_stage1_h1/flow.pt
"""
import argparse
from pathlib import Path

import torch

from flowq.chunk import ChunkFlow, load, save
from flowq.data import sha256
from flowq.flow import fingerprint, freeze
from flowq.runner import load_flow


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--flow', required=True, help='stage-1 checkpoint (flowq.runner.train_bc)')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    ck = torch.load(args.flow, map_location='cpu', weights_only=False)
    cfg = ck['config']
    stage1, _ = load_flow(args.flow, cfg)
    flow = ChunkFlow(ck['obs_dim'], 1, ck['hidden'], ck.get('layers', 2), cfg.get('flow_max_velocity'))
    flow.load_state_dict(ck['flow'])  # strict: identical names and shapes
    freeze(flow)
    out.parent.mkdir(parents=True, exist_ok=True)
    source = dict(stage1_checkpoint=str(Path(args.flow).resolve()), stage1_sha256=sha256(args.flow),
                  stage1_fingerprint=fingerprint(stage1))
    save(flow, cfg, ck['manifest'], cfg['bc_updates'], out, options=dict(converted_from_stage1=source))
    reloaded, _ = load(out, cfg)
    if fingerprint(reloaded) != source['stage1_fingerprint']:
        raise RuntimeError('Converted weights differ from the stage-1 checkpoint')
    print(f'{out}: chunk-1 copy of {args.flow} (sha256 {source["stage1_sha256"][:12]}), weights identical')


if __name__ == '__main__':
    main()
