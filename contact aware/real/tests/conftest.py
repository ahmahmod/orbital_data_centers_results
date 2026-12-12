"""pytest defaults: legacy E3_1 unit tests write SAT-DEMO-00{1..4} traces.

E3_2 runs always receive E3_WORKER_SATS from runner.py; this only restores
the synthetic names those older CPU tests assume when nothing else is set.
"""
import os

os.environ.setdefault('E3_WORKER_SATS', ','.join(f'SAT-DEMO-{i:03d}' for i in range(1, 5)))
