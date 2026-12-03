"""Stand-in for wandb (not installed in cs593-img). ReinFlow's pretraining agent imports wandb at module
level but only calls it when cfg.wandb is set; scripts/train_reinflow_bc.py sets cfg.wandb = None, so no
function here is ever called. Present only on PYTHONPATH (shims/) for image jobs."""
