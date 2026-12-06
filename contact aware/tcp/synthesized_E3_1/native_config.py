"""Shared defaults and experiment identities for native E3_1."""
import os
import math

FAMILIES = {'ddp': ('ddp',), 'diloco': ('diloco8', 'diloco64'),
            'gossip': ('gossip8', 'gossip64')}
METHODS = tuple(m for methods in FAMILIES.values() for m in methods)
NCCL_PROFILE = 'E3_native_nccl_contact_v6'
GLOO_PROFILE = 'E3_native_gloo_contact_v3'
# Distinguish new DDP AWARE results without invalidating existing DiLoCo/OFF runs.
DDP_ADAPTIVE_TIMING = 'non_backward_plus_backward_nccl_v1'
BATCH_DEFAULTS = dict(E3_GRANT_MAX_OPS='16', E3_LOCAL_STEP_BUDGET_S='.25',
    E3_NCCL_ESTIMATOR='adaptive_v1', E3_COMPUTE_FACTOR='1.5',
    E3_OBSERVED_FACTOR='1.5', E3_MIN_TRANSFER_S='.5',
    E3_OBSERVED_WINDOW='32', E3_OBSERVED_MAX_AGE_S='120', E3_OBSERVED_QUANTILE='.9',
    E3_CONTACT_OPEN_GUARD_S='.25', E3_LAUNCH_GUARD_S='.25',
    E3_CONTROL_POLL_S='.05', E3_RENDEZVOUS_TIMEOUT='180')
REACTIVE_DEFAULTS = dict(E3_REACTIVE_STOP_CHECK_OPS='32', E3_REACTIVE_STOP_TIMEOUT_S='0')
GLOO_DEFAULTS = dict(E3_GLOO_POLICY='adaptive_v1', E3_GLOO_MARGIN_S='15',
    E3_GLOO_MIN_TRANSFER_S='.05', E3_GLOO_OPEN_GUARD_S='.25',
    E3_GLOO_OBSERVED_FACTOR='1.5', E3_GLOO_OBSERVED_WINDOW='32',
    E3_GLOO_OBSERVED_MAX_AGE_S='120', E3_GLOO_OBSERVED_QUANTILE='.9',
    E3_GLOO_QUEUE_POLICY='latest')


def family(method):
    return next(f for f, methods in FAMILIES.items() if method in methods)


def eval_steps(method):
    return int(os.getenv('E3_EVAL_STEPS', '0' if method.startswith('gossip') else '1024' if method.startswith('diloco') else '128'))


def training_options(env):
    epochs=int(env.get('MAX_EPOCHS','100'))
    schedule=int(env.get('LR_SCHEDULE_EPOCHS') or epochs)
    warmup=int(env.get('WARMUP_EPOCHS','5'))
    lr=float(env.get('LEARNING_RATE','0.1'))
    minimum=float(env.get('MIN_LEARNING_RATE','0.0001'))
    validate_learning(epochs,schedule,warmup,lr,minimum)
    return dict(MAX_EPOCHS=str(epochs),LR_SCHEDULE_EPOCHS=str(schedule),
                WARMUP_EPOCHS=str(warmup),LEARNING_RATE=str(lr),MIN_LEARNING_RATE=str(minimum))


def validate_learning(epochs,schedule,warmup,lr,minimum):
    if not (0 <= warmup < min(epochs,schedule)) or schedule>epochs:
        raise ValueError('Require 0 <= warmup < schedule <= max epochs')
    if not (math.isfinite(lr) and math.isfinite(minimum) and 0 <= minimum <= lr and lr>0):
        raise ValueError('Require finite 0 <= min learning rate <= positive learning rate')


def learning_metadata(epochs,schedule,warmup,lr,minimum):
    return dict(max_epochs=epochs,lr_schedule_epochs=schedule,warmup_epochs=warmup,
                lr=lr,min_lr=minimum,lr_schedule=f'warmup{warmup}_cosine{schedule}')


def env_options(defaults, env=None):
    env = os.environ if env is None else env
    return {key: env.get(key, value) for key, value in defaults.items()}


def validate_options(env):
    """Reject invalid scheduler settings before touching any GPU or qdisc."""
    def number(key, minimum, strict=False):
        value = float(env[key])
        if not math.isfinite(value) or value < minimum or (strict and value == minimum):
            raise ValueError(f'Invalid {key}={env[key]}')
        return value
    for key in ('E3_GRANT_MAX_OPS','E3_OBSERVED_WINDOW','E3_REACTIVE_STOP_CHECK_OPS','E3_GLOO_OBSERVED_WINDOW'):
        if int(env[key]) < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('E3_LOCAL_STEP_BUDGET_S','E3_OBSERVED_MAX_AGE_S','E3_CONTROL_POLL_S',
                'E3_RENDEZVOUS_TIMEOUT','E3_GLOO_OBSERVED_MAX_AGE_S'):
        number(key,0,True)
    for key in ('E3_COMPUTE_FACTOR','E3_OBSERVED_FACTOR','E3_GLOO_OBSERVED_FACTOR'):
        number(key,1)
    for key in ('E3_OBSERVED_QUANTILE','E3_GLOO_OBSERVED_QUANTILE'):
        if number(key,0,True)>1:raise ValueError(f'{key} must be <= 1')
    for key in ('E3_MIN_TRANSFER_S','E3_CONTACT_OPEN_GUARD_S','E3_LAUNCH_GUARD_S',
                'E3_REACTIVE_STOP_TIMEOUT_S','E3_GLOO_MARGIN_S','E3_GLOO_MIN_TRANSFER_S','E3_GLOO_OPEN_GUARD_S'):
        number(key,0)
    if env['E3_NCCL_ESTIMATOR'] not in ('adaptive_v1','legacy'):
        raise ValueError('E3_NCCL_ESTIMATOR must be adaptive_v1 or legacy')
    if env['E3_GLOO_POLICY'] not in ('adaptive_v1','legacy'):
        raise ValueError('E3_GLOO_POLICY must be adaptive_v1 or legacy')
    if env['E3_GLOO_QUEUE_POLICY'] not in ('latest','fifo'):
        raise ValueError('E3_GLOO_QUEUE_POLICY must be latest or fifo')
