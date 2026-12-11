"""Optional adaptive contact-aware control extensions for DiLoCo (E3_2).

Two independent mechanisms, each enabled by an environment flag:

* ``E3_ADAPTIVE_H=1`` -- contact-driven H ("train through outages"). When the
  AWARE grant coordinator finds no admissible ring contact now, the four ranks
  agree to keep running local steps instead of idling, and re-check at a later
  global-sync point that is aligned to the predicted contact start. The number
  of local steps since the last global synchronization is capped by
  ``E3_ADAPTIVE_H_MAX_STEPS``. AWARE only (needs the contact plan).

* ``E3_HIERARCHICAL=1`` -- plane-aware two-level DiLoCo. Ranks in the same
  orbital plane whose links are continuously available in the replayed contact
  plan average their models every H local steps over a dedicated NCCL
  sub-communicator (intra-plane, never gated). The four-rank DiLoCo outer
  update over the intermittent inter-plane ring runs every
  ``E3_HIER_GLOBAL_H`` local steps and keeps using the existing contact grants.
  Applies to AWARE runs; ``E3_HIERARCHICAL_IN_OFF=1`` also applies it to OFF as
  an ablation ("hierarchy without contact awareness").

With both flags at 0 the AWARE implementation is unchanged.
This module has no Torch dependency so campaign/dry-run planning stays offline.
"""
import csv
import math
import os
import re
from collections import defaultdict
from pathlib import Path

DEFAULTS = dict(
    E3_ADAPTIVE_H='0', E3_ADAPTIVE_H_MAX_STEPS='', E3_ADAPTIVE_H_MIN_DEFER_S='5',
    E3_HIERARCHICAL='0', E3_HIERARCHICAL_IN_OFF='0', E3_HIER_GROUPS='auto',
    E3_HIER_GLOBAL_H='', E3_HIER_INTRA_OUTER_LR='1', E3_HIER_INTRA_MOMENTUM='0')

# Linux tcp_model_timeout(): RTO doubles from TCP_RTO_MIN (200 ms) up to
# TCP_RTO_MAX (120 s); ilog2(120000/200)=9 doublings before the linear phase.
_RTO_MIN_S, _RTO_MAX_S, _LINEAR_THRESHOLD = .2, 120., 9
COMM_TIMEOUT_MARGIN_S = 300


def _flag(env, key):
    value = str(env.get(key, DEFAULTS[key]))
    if value not in ('0', '1'):
        raise ValueError(f'{key} must be 0 or 1')
    return value == '1'


def method_h(method):
    return int(''.join(c for c in str(method) if c.isdigit()) or '1')


def env_options(env=None):
    env = os.environ if env is None else env
    return {k: str(env.get(k, v)) for k, v in DEFAULTS.items()}


# --------------------------------------------------------------------------
# Contact-plan helpers (offline; read the exact replay CSV)
# --------------------------------------------------------------------------
def read_edges(trace):
    edges = defaultdict(list)
    with Path(trace).open(newline='') as fp:
        for r in csv.DictReader(fp):
            edges[r['src'], r['dst']].append((float(r['t_start_s']), float(r['t_end_s']),
                                              int(r['available']) == 1 and float(r['rate_bps']) > 0))
    for segments in edges.values():
        segments.sort()
    return edges


def ring_edges(sats):
    out = []
    for i, a in enumerate(sats):
        b = sats[(i + 1) % len(sats)]
        out.extend(((a, b), (b, a)))
    return out


def contact_windows(edges, required, duration):
    """Maximal [start, end) intervals in [0, duration] where all edges are up."""
    bounds = sorted({0., float(duration)} | {t for e in required for s in edges[e] for t in s[:2]
                                              if 0. < t < duration})
    result = []
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2
        if all(any(s <= mid < t and up for s, t, up in edges[e]) for e in required):
            if result and abs(result[-1][1] - a) < 1e-6:
                result[-1] = (result[-1][0], b)
            else:
                result.append((a, b))
    return result


def outage_windows(windows, duration):
    gaps, cursor = [], 0.
    for a, b in windows:
        if a > cursor + 1e-6:
            gaps.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < duration - 1e-6:
        gaps.append((cursor, float(duration)))
    return gaps


def max_ring_outage(trace, sats, duration):
    edges = read_edges(trace)
    gaps = outage_windows(contact_windows(edges, ring_edges(sats), duration), duration)
    return max((b - a for a, b in gaps), default=0.)


def recommended_comm_timeout(trace, sats, duration, minimum):
    """Collective/Gloo timeout that outlasts the longest ring outage."""
    return max(int(minimum), int(math.ceil(max_ring_outage(trace, sats, duration) + COMM_TIMEOUT_MARGIN_S)))


def kernel_tcp_timeout_s(retries2):
    n = int(retries2)
    if n <= _LINEAR_THRESHOLD:
        return ((2 << n) - 1) * _RTO_MIN_S
    return ((2 << _LINEAR_THRESHOLD) - 1) * _RTO_MIN_S + (n - _LINEAR_THRESHOLD) * _RTO_MAX_S


def tcp_retries2_for(timeout_s, slack_s=120.):
    """Smallest net.ipv4.tcp_retries2 whose kernel give-up time exceeds timeout."""
    n = 1
    while kernel_tcp_timeout_s(n) < float(timeout_s) + slack_s:
        n += 1
    return n


def resolve_tcp_retries2(value, comm_timeout_s):
    value = str(value or 'keep').strip()
    if value == 'keep':
        return None
    if value == 'auto':
        return tcp_retries2_for(comm_timeout_s)
    if not re.fullmatch(r'[0-9]+', value) or not 3 <= int(value) <= 255:
        raise ValueError('E3_TCP_RETRIES2 must be keep, auto or an integer 3..255')
    return int(value)


def _plane(sat):
    m = re.fullmatch(r'SAT-(\d+)-\d+', sat)
    return m.group(1) if m else None


def always_connected(edges, a, b, duration):
    for e in ((a, b), (b, a)):
        windows = contact_windows(edges, [e], duration)
        if len(windows) != 1 or windows[0][0] > 1e-6 or windows[0][1] < duration - 1e-6:
            return False
    return True


def resolve_groups(spec, trace, sats, duration):
    """Return [[r0,r1],[r2,r3]]: rank pairs with continuously available links."""
    edges = read_edges(trace)
    spec = (spec or 'auto').strip()
    if spec != 'auto':
        try:
            groups = [sorted(int(x) for x in part.split(',')) for part in spec.split(';')]
        except ValueError:
            raise ValueError('E3_HIER_GROUPS must be auto or like "0,1;2,3"') from None
        candidates = [groups]
    else:
        by_plane = defaultdict(list)
        for rank, sat in enumerate(sats):
            by_plane[_plane(sat)].append(rank)
        candidates = []
        if None not in by_plane and sorted(len(v) for v in by_plane.values()) == [2, 2]:
            candidates.append(sorted(sorted(v) for v in by_plane.values()))
        candidates += [[[0, 1], [2, 3]], [[0, 2], [1, 3]], [[0, 3], [1, 2]]]
    for groups in candidates:
        if sorted(r for g in groups for r in g) != [0, 1, 2, 3] or any(len(g) < 2 for g in groups):
            if spec != 'auto':
                raise ValueError('E3_HIER_GROUPS must partition ranks 0..3 into groups of >=2')
            continue
        if all(always_connected(edges, sats[a], sats[b], duration)
               for g in groups for i, a in enumerate(g) for b in g[i + 1:]):
            return sorted(groups)
        if spec != 'auto':
            raise ValueError(f'E3_HIER_GROUPS={spec}: intra-group links are not continuously '
                             'available in the replayed contact plan')
    raise ValueError('No partition of the four ranks into continuously connected planes; '
                     'hierarchical mode needs always-available intra-plane links')


def format_groups(groups):
    return ';'.join(','.join(map(str, g)) for g in groups)


def lcm(a, b):
    return a * b // math.gcd(a, b)


# --------------------------------------------------------------------------
# Effective per-run configuration
# --------------------------------------------------------------------------
def resolve(env, method, mode, trace, sats, duration, eval_steps):
    """Effective extension settings for one (method, mode) case.

    Returns ``None`` when no extension applies to this case (the unchanged
    baseline), else a JSON-serializable dict used for worker environment,
    run identity and analysis.
    """
    opts = env_options(env)
    adaptive = _flag(opts, 'E3_ADAPTIVE_H')
    hier = _flag(opts, 'E3_HIERARCHICAL')
    hier_off = _flag(opts, 'E3_HIERARCHICAL_IN_OFF')
    diloco = str(method).startswith('diloco')
    if not diloco:
        # Neither mechanism is defined for synchronous DDP or asynchronous Gossip.
        return None
    use_adaptive = adaptive and diloco and mode == 'aware'
    use_hier = diloco and ((hier and mode == 'aware') or (hier_off and mode == 'off'))
    if not (use_adaptive or use_hier):
        return None
    h = method_h(method)
    raw_global = opts['E3_HIER_GLOBAL_H'].strip()
    global_h = int(raw_global) if raw_global else 8 * h
    if use_hier and (global_h <= h or global_h % h):
        raise ValueError(f'E3_HIER_GLOBAL_H={global_h} must be a multiple of H={h} and larger than H')
    sync_h = global_h if use_hier else h
    out = dict(version='adaptive_contact_control_v1', method_h=h, global_sync_h=sync_h,
               validation_every_steps=lcm(int(eval_steps), sync_h),
               validation_model='global_anchor', adaptive_h=None, hierarchical=None)
    if use_adaptive:
        raw_cap = opts['E3_ADAPTIVE_H_MAX_STEPS'].strip()
        # Default cap: 512 local steps, but at least four global-sync blocks.
        cap = int(raw_cap) if raw_cap else max(512, 4 * sync_h)
        min_defer = float(opts['E3_ADAPTIVE_H_MIN_DEFER_S'])
        if cap < 2 * sync_h:
            raise ValueError(f'E3_ADAPTIVE_H_MAX_STEPS must be >= 2*global sync H ({2 * sync_h})')
        if not math.isfinite(min_defer) or min_defer < 0:
            raise ValueError('E3_ADAPTIVE_H_MIN_DEFER_S must be a nonnegative number')
        out['adaptive_h'] = dict(max_local_steps=cap, min_defer_s=min_defer,
                                 policy='defer_to_predicted_contact_start')
    if use_hier:
        lr = float(opts['E3_HIER_INTRA_OUTER_LR'])
        mom = float(opts['E3_HIER_INTRA_MOMENTUM'])
        if not (0 < lr <= 1) or not (0 <= mom < 1):
            raise ValueError('E3_HIER_INTRA_OUTER_LR must be in (0,1], E3_HIER_INTRA_MOMENTUM in [0,1)')
        groups = resolve_groups(opts['E3_HIER_GROUPS'], trace, sats, duration)
        out['hierarchical'] = dict(groups=groups, intra_h=h, global_h=global_h,
                                   intra_outer_lr=lr, intra_momentum=mom,
                                   group_spec=opts['E3_HIER_GROUPS'],
                                   intra_links='continuously_available_in_trace')
    return out


def worker_env(cfg):
    """Environment passed to each trainer; empty dict keeps baseline behavior."""
    if not cfg:
        return {'E3_EXT_ENABLED': '0'}
    env = {'E3_EXT_ENABLED': '1', 'E3_EXT_GLOBAL_H': str(cfg['global_sync_h']),
           'E3_EXT_VALIDATION_EVERY': str(cfg['validation_every_steps'])}
    a, h = cfg.get('adaptive_h'), cfg.get('hierarchical')
    env['E3_EXT_ADAPTIVE'] = '1' if a else '0'
    if a:
        env.update(E3_EXT_ADAPTIVE_MAX_STEPS=str(a['max_local_steps']),
                   E3_ADAPTIVE_H_MIN_DEFER_S=str(a['min_defer_s']))
    env['E3_EXT_HIER'] = '1' if h else '0'
    if h:
        env.update(E3_EXT_HIER_GROUPS=format_groups(h['groups']),
                   E3_EXT_HIER_INTRA_LR=str(h['intra_outer_lr']),
                   E3_EXT_HIER_INTRA_MOMENTUM=str(h['intra_momentum']))
    return env


def from_worker_env(env=None):
    """Parse the trainer-side settings written by ``worker_env``."""
    env = os.environ if env is None else env
    if env.get('E3_EXT_ENABLED', '0') != '1':
        return None
    cfg = dict(global_h=int(env['E3_EXT_GLOBAL_H']),
               validation_every=int(env['E3_EXT_VALIDATION_EVERY']),
               adaptive=env.get('E3_EXT_ADAPTIVE') == '1',
               hierarchical=env.get('E3_EXT_HIER') == '1')
    if cfg['adaptive']:
        cfg['max_local_steps'] = int(env['E3_EXT_ADAPTIVE_MAX_STEPS'])
    if cfg['hierarchical']:
        cfg['groups'] = [[int(x) for x in g.split(',')] for g in env['E3_EXT_HIER_GROUPS'].split(';')]
        cfg['intra_lr'] = float(env['E3_EXT_HIER_INTRA_LR'])
        cfg['intra_momentum'] = float(env['E3_EXT_HIER_INTRA_MOMENTUM'])
    return cfg


def label(cfg):
    if not cfg:
        return ''
    parts = []
    if cfg.get('adaptive_h'):
        parts.append(f"AH{cfg['adaptive_h']['max_local_steps']}")
    if cfg.get('hierarchical'):
        parts.append(f"HIER{cfg['hierarchical']['global_h']}")
    return '_' + '_'.join(parts)
