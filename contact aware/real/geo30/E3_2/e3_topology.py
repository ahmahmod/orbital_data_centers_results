"""Verify NCCL channel union including reverse TCP ACK paths."""
import math
import re
import time
from pathlib import Path

_CHANNEL=re.compile(r'NCCL INFO Channel\s+(\d+)/(\d+)\s*:\s*((?:\d+\s*)+)$')
_CONNECTION=re.compile(r'NCCL INFO Channel\s+(\d+)/\d+\s*:\s*(\d+)\[\d+\]\s*->\s*(\d+)\[\d+\]\s*\[(send|receive)\]\s+via\s+NET/Socket(?:/\S+)?\s*$')

def all_edges(world=4):
    return [(i,j) for i in range(world) for j in range(world) if i!=j]

def _parse(logs,world=4,verify_connections=False):
    if len(logs)!=world or any(not log or 'NCCL INFO' not in log for log in logs):
        return None,'missing or empty NCCL rank logs'
    channels={}
    totals=set()
    observed=set()
    for rank,log in enumerate(logs):
        for line in log.splitlines():
            line=line.strip()
            m=_CHANNEL.search(line)
            if m:
                idx,total=int(m[1]),int(m[2])
                order=list(map(int,m[3].split()))
                if total<1 or not 0<=idx<total or sorted(order)!=list(range(world)):
                    return None,'invalid channel order or count'
                directed=frozenset((a,order[(i+1)%world]) for i,a in enumerate(order))
                if idx in channels and channels[idx]!=directed:
                    return None,'inconsistent channel order'
                channels[idx]=directed
                totals.add(total)
            m=_CONNECTION.search(line)
            if m:
                ch,a,b,kind=int(m[1]),int(m[2]),int(m[3]),m[4]
                if (kind=='send' and a!=rank) or (kind=='receive' and b!=rank):
                    return None,'connection record does not match rank'
                observed.add((ch,a,b,kind))
    if len(totals)!=1:
        return None,'missing or inconsistent channel count'
    total=next(iter(totals))
    if set(channels)!=set(range(total)):
        return None,'incomplete channel table'
    if verify_connections:
        expected={(ch,a,b,kind) for ch,edges in channels.items()
                  for a,b in edges for kind in ('send','receive')}
        if observed-expected:
            return None,'socket connections disagree with channel table'
        if expected-observed:
            return None,'incomplete socket send/receive records'
    directed=set().union(*channels.values())
    return sorted(directed | {(b,a) for a,b in directed}),'verified'

def _global_log(output,rank):
    """NCCL log of the four-rank communicator only.

    Hierarchical DiLoCo creates two-rank plane sub-communicators after the
    global probe; the trainer records the log size before creating them.
    """
    raw=(output/f'nccl_rank{rank}.log').read_bytes()
    marker=output/f'nccl_global_log_offset_rank{rank}.json'
    if marker.is_file():
        import json
        try:raw=raw[:int(json.loads(marker.read_text())['bytes'])]
        except (ValueError,KeyError,TypeError):pass
    return raw.decode(errors='replace')

def ring_edges(logs,world=4):
    """Parse channel orders, permitting complementary rank logs."""
    return _parse(logs,world)[0]

def resolve_topology(output,policy,world=4,*,timeout_s=0,poll_s=.5,
                     check_alive=None,verify_connections=False):
    """Retry before replay; strict policy never silently falls back."""
    if policy not in ('ring_auto','ring_strict','full_mesh'):
        raise ValueError('invalid topology policy')
    if not math.isfinite(timeout_s) or timeout_s<0 or not math.isfinite(poll_s) or poll_s<=0:
        raise ValueError('invalid NCCL topology timeout or poll interval')
    started=time.monotonic()
    attempts=0
    while True:
        if check_alive:check_alive()
        attempts+=1
        logs=[]
        for rank in range(world):
            try:logs.append(_global_log(Path(output),rank))
            except OSError:logs.append('')
        detected,reason=_parse(logs,world,verify_connections or policy=='ring_strict')
        remaining=timeout_s-(time.monotonic()-started)
        if detected or policy=='full_mesh' or remaining<=0:break
        time.sleep(min(poll_s,remaining))
    if policy=='ring_strict' and detected is None:
        raise RuntimeError(f'NCCL ring verification failed after {attempts} attempts: {reason}; inspect nccl_rank*.log')
    use_ring=policy!='full_mesh' and detected is not None
    return dict(requested=policy,effective='verified_ring_union' if use_ring else 'full_mesh',
        fallback=policy=='ring_auto' and detected is None,algorithm='Ring',
        detected_edges=detected,required_edges=detected if use_ring else all_edges(world),
        verification_reason=reason,verification_attempts=attempts,
        verification_elapsed_s=time.monotonic()-started,
        socket_connections_checked=verify_connections or policy=='ring_strict')
