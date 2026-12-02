#!/usr/bin/env python3
"""Four CPU ranks, actual Gloo ring sends under the native scheduler.

No CUDA, tc, SSH, model training, or Grid'5000 reservation is used.
"""
import datetime
import os
from pathlib import Path
import tempfile
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_gloo_adaptive import make_trace, module


def worker(rank,root,mode):
    os.environ.update(E3_GLOO_POLICY='adaptive_v1',E3_GLOO_MARGIN_S='.1',
        E3_GLOO_OPEN_GUARD_S='0',E3_GLOO_QUEUE_POLICY='latest')
    folder=Path(root)
    dist.init_process_group('gloo',init_method='file://'+str(folder/'rendezvous'),rank=rank,world_size=4,
        timeout=datetime.timedelta(seconds=15))
    try:
        stamp=torch.tensor([time.time()],dtype=torch.float64)
        dist.broadcast(stamp,0)
        scheduler=module.ContactScheduler(folder/'trace.csv',stamp.item(),60,rank,'gossip8',folder,mode=mode)
        try:
            peer=(rank+1)%4;left=(rank-1)%4
            for i in range(3):
                buf=torch.empty(16);payload=torch.full((16,),float(rank+i))
                req=dist.irecv(buf,src=left)
                ok,cid=scheduler.gate('peer',(i+1)*8,64,peer=peer,version=(i+1)*8,created_unix=time.time())
                assert ok and scheduler.begin_send(cid,(i+1)*8,time.time())
                tick=time.monotonic();dist.send(payload,dst=peer)
                scheduler.observe_send(cid,time.monotonic()-tick)
                scheduler.complete(cid,(i+1)*8,bytes_=64,peer=peer,version=(i+1)*8)
                req.wait();assert torch.all(buf==left+i).item()
            assert len(scheduler.samples)==(3 if mode=='aware' else 0)
        finally:scheduler.close()
    finally:dist.destroy_process_group()


if __name__=='__main__':
    torch.set_num_threads(1)
    for mode in ('off','aware'):
        with tempfile.TemporaryDirectory() as root:
            make_trace(Path(root)/'trace.csv',reverse_outage=0)
            mp.start_processes(worker,args=(root,mode),nprocs=4,join=True,start_method='fork')
            print(f'PASS: four-rank CPU Gloo {mode}, 12 ring sends')
