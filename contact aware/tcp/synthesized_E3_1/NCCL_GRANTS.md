# Native NCCL grant scheduling

OFF is reactive; AWARE uses the shared frontend control broker and verified
NCCL ring topology to issue grants. H remains fixed (1, 8, or 64).
Kmax defaults to 16. The adaptive_v1 estimator learns compute and collective
cost separately; the initial calibration grant is bounded. Validation checkpoints
also constrain grant size. DDP defaults to 128 steps and DiLoCo to 1024 steps.
E3_GRANT_MAX_OPS, E3_EVAL_STEPS, E3_NCCL_ESTIMATOR and E3_NCCL_TOPOLOGY can
be overridden. Strict ring topology verification is the default in the campaign.
See native_config.py and e3_batch_control.py for the implementation.
