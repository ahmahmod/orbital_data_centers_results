# Contact-aware communication management — E3_1

Native learning transports only: NCCL (DDP and DiLoCo) and Gloo (asynchronous Gossip).
The earlier experimental branch retains custom TCP transport code and historical results.

## Campaigns

| Launcher | Methods | Modes | Default evaluation |
|---|---|---|---|
| ddp/auto.sh | ddp | off, aware | 128 optimizer steps |
| diloco/auto.sh | diloco8, diloco64 | off, aware | 1024 optimizer steps |
| gossip/auto.sh | gossip8, gossip64 | off, aware | epoch |

Each case has a 10,800-second training budget, 100 epochs maximum, CIFAR-100,
ResNet18, four workers, and the original directed contact trace. H is fixed.
DDP communicates every step, so it has no H8/H64 variants.
Kmax defaults to 16 for native NCCL AWARE. K is a grant size, not H.
The DiLoCo validation interval permits a 16-round grant even at H=64.
Gossip has no Kmax.

## Run on Grid'5000

From this directory, in a four-GPU allocation:

```bash
E2_CONFIRM_NETWORK=1 ./setup.sh
AUTO_DRY_RUN=1 ./diloco/auto.sh
AUTO_DRY_RUN=1 ./gossip/auto.sh
AUTO_DRY_RUN=1 ./ddp/auto.sh
E2_CONFIRM_SHARED_TC=1 ./diloco/auto.sh
E2_CONFIRM_SHARED_TC=1 ./gossip/auto.sh
E2_CONFIRM_SHARED_TC=1 ./ddp/auto.sh
```

Setup defaults to CIFAR-100. Do not rerun deployment during an active experiment.
Dry runs only plan cases and validate trace/configuration; no SSH or shaping.
Actual campaigns check reservation time, SSH identity, worker/qdisc ownership,
and use distinct output directories. Successful matching runs are skipped;
failed matching runs require AUTO_RETRY_FAILED=1 to retry.
AUTO_REPETITION=R02 starts another repetition.

Examples:

```bash
AUTO_METHODS=diloco64 AUTO_MODES=aware E3_GRANT_MAX_OPS=8 E2_CONFIRM_SHARED_TC=1 ./diloco/auto.sh
AUTO_METHODS=gossip8 AUTO_MODES="off aware" E3_GLOO_MARGIN_S=2 E2_CONFIRM_SHARED_TC=1 ./gossip/auto.sh
AUTO_MODES=off TC_APPLY=0 DATASET=synthetic MAX_SECONDS=180 ./ddp/auto.sh
```

The last example is an unshaped training smoke test, requiring an actual GPU
reservation. The first two are configurable full experiments. See native_config.py
for defaults. Override E3_EVAL_STEPS, MAX_SECONDS, AUTO_RATE_SCALE and AUTO_START_BUFFER_S
as required. E2_CONFIRM_SHARED_TC=1 is only for an allocated shared interface
with selective traffic shaping. See NETWORK_MODES.md.

## Code layout

- campaign.py: shared experiment matrix, resume and preflight logic.
- native_config.py: shared configuration and method/backend defaults.
- runner.py: worker/replay startup, monitoring and cleanup.
- ddp/, diloco/: lightweight method launchers over nccl_train.py.
- e3_batch_control.py: adaptive contact-based NCCL grant scheduler.
- e3_reactive.py: reactive NCCL OFF control.
- e3_topology.py: verified native NCCL ring topology.
- e3_broker.py and e3_control.py: frontend control messages, not model transport.
- gossip/train.py and gossip/schedule.py: native Gloo trainer and peer scheduler,
  including bidirectional contact feasibility, adaptive send estimation and snapshot queue policy.
- tc_agent.py, traces/: unchanged replay trace and per-worker traffic shaping.
- analyze.py, e3_analyze.py, compare_pair.py, plot_e2_full.py: native experiment metrics.

Native NCCL/Gloo can use TCP internally; that is distinct from the removed custom
model-transfer implementation. The NCCL frontend broker is still required.
Historical results remain in the previous branch; new results are written under
each method's results directory and can be pushed normally.

## Local checks

```bash
python3 -m unittest discover -s tests -p 'test_native_campaign.py' -v
python3 -m unittest discover -s tests -p 'test_gloo_adaptive.py' -v
python3 tests/smoke_gloo_native.py
python3 -m unittest discover -s tests -v
```

The CPU Gloo smoke exercises four real local ranks but not full GPU training.
GPU/NCCL, traffic shaping and OAR cleanup require live Grid'5000 validation.

## Deployment diagnostics

`./setup.sh --check` performs strict SSH, OS/GPU/shared-path, network-route, PyTorch and dataset checks without deploying or changing network configuration. Existing reservation keys must already be enrolled. Normal setup streams Kadeploy output to the terminal and durable log, preserves independent boot/OS evidence, and reports stage timings. Defaults: E2_DEPLOY_TIMEOUT_S=2400, E2_GPU_READY_TIMEOUT_S=120, E2_DEPLOY_LIVE_OUTPUT=1, E2_DEPLOY_RETRY_FAILED_ONLY=1. Partial retries require explicit disjoint success/failure lists covering the requested hosts and verified healthy retained nodes; otherwise retry the whole allocation after confirmed failure only. A timeout is not terminal evidence. CIFAR100 is checked by torchvision's published file hashes before reuse. No traffic shaping occurs in setup.

Verified existing network mappings are reused only after live route checks (and KaVLAN membership/IP checks where applicable). A known successful but not-yet-ready deployment is monitored even if a retry flag is present. Exact image identity is not inferred solely from the OS version.


Fresh deployment uses plain `kadeploy3 -f "$OAR_NODE_FILE" -e "$ENVIRONMENT"` (compatible OAR node file aliases supported), without SSH preflight, `-k`, forced verbosity, stdbuf or kastat3 by default. Existing verified deployments and explicit adoption still verify SSH/boot/GPU. After terminal success, reservation-specific keys are renewed and pinned; no global SSH security changes. Optional E2_DEPLOY_INSTALL_KEY=1 adds -k, E2_DEPLOY_VERBOSE_LEVEL sets verbosity, E2_DEPLOY_SERVER_PREFLIGHT=1 enables a nonblocking advisory status query, and E2_DEPLOY_STATUS_ON_SILENCE=1 enables status queries during silence. Logs and pending-request safeguards remain. With no predeployment boot baseline, ambiguous exits cannot be automatically adopted solely from readiness: confirm termination and use explicit adoption. Partial retry uses a temporary subset file.


### Configurable training and Gossip validation

All native campaigns accept MAX_EPOCHS (default 100), LR_SCHEDULE_EPOCHS (default MAX_EPOCHS), WARMUP_EPOCHS (5), LEARNING_RATE (0.1), MIN_LEARNING_RATE (0.0001). The cosine decay clamps at the minimum after its schedule ends. Gossip defaults to E3_EVAL_STEPS=0 (once per epoch); positive values enable independent step checkpoints and a final checkpoint without a validation barrier. Step-based Gossip summaries use the four-rank exact-step aggregate and the latest worker timestamp; epoch-based summaries retain the historical rank-0 metric. NCCL defaults are unchanged. Configuration metadata and campaign labels distinguish epoch budget, schedule, rates and validation frequency.

```bash
MAX_EPOCHS=200 LR_SCHEDULE_EPOCHS=200 E3_EVAL_STEPS=128 E2_CONFIRM_SHARED_TC=1 ./gossip/auto.sh
MAX_EPOCHS=200 LR_SCHEDULE_EPOCHS=100 E3_EVAL_STEPS=0 E2_CONFIRM_SHARED_TC=1 ./gossip/auto.sh
```
