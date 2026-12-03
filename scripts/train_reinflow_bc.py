"""Pretrain a ReinFlow image ReFlow BC policy with ReinFlow's own trainer (TrainReFlowAgent).

ReinFlow released pretrained image policies only for Can, Square and Transport; this trains another task
(Lift) with ReinFlow's own recipe and code, so it matches the released ones in model family and training.
Only the launcher is ours (ReinFlow's script/run.py also needs d4rl, gdown and wandb): the YAML recipe is
used unchanged except device cuda:0, wandb off, our data path and our log directory.

  python scripts/train_reinflow_bc.py --config cfg/robomimic/pretrain/lift/pre_reflow_mlp_img.yaml \\
      --data data/reinflow/robomimic/lift-img/train.npz --out runs/reinflow_bc/lift
Writes <out>/checkpoint/state_<epoch>.pt (keys model, ema, ...); flowq.img_rl.load_bc reads its EMA weights.
Needs the cs593-img env with PYTHONPATH including shims/ (wandb stand-in) and a GPU.
"""
import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REINFLOW = (REPO.parent/'ReinFlow').resolve()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='recipe, relative to the ReinFlow checkout')
    p.add_argument('--data', required=True, help='ReinFlow train.npz')
    p.add_argument('--out', required=True, help='log directory (must not exist)')
    p.add_argument('--epochs', type=int, help='override train.n_epochs (default: the recipe)')
    a = p.parse_args()
    out, data = Path(a.out).resolve(), Path(a.data).resolve()
    if out.exists():
        raise FileExistsError(out)
    if not data.exists():
        raise FileNotFoundError(data)
    # ReinFlow's util/dirs.py requires these (REINFLOW_DIR must be the checkout it is imported from).
    os.environ.update(REINFLOW_DIR=str(REINFLOW), REINFLOW_DATA_DIR=str(data.parent.parent.parent),
                      REINFLOW_LOG_DIR=str(out.parent))
    sys.path.insert(0, str(REINFLOW))
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    OmegaConf.register_new_resolver('now', lambda pattern: time.strftime(pattern), replace=True)
    cfg = OmegaConf.load(REINFLOW/a.config)
    cfg.device = 'cuda:0'
    cfg.wandb = None
    cfg.train_dataset_path = str(data)
    cfg.logdir = str(out)
    if a.epochs:
        cfg.train.n_epochs = a.epochs
    OmegaConf.resolve(cfg)
    print(OmegaConf.to_yaml(cfg), flush=True)
    from agent.pretrain.train_reflow_agent import TrainReFlowAgent
    TrainReFlowAgent(cfg).run()


if __name__ == '__main__':
    main()
