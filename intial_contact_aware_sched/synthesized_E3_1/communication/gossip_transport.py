"""Asynchronous model snapshots over the v2 contact-aware frame transport."""
import json
import queue
import select
import threading
import time
from pathlib import Path
import numpy as np
from .transport import RingTransport, Job, HEADER, DATA

class GossipTransport(RingTransport):
    def __init__(self,*args,num_params,**kwargs):
        super().__init__(*args,**kwargs)
        self.n=int(num_params)
        self.inbox=queue.Queue(maxsize=2)
        self.events=queue.Queue()
        self.normal_shutdown=False
        self.training_done=False
        self.active=threading.Event()
        self.last_received=-1
        self.last_submitted=-1

    def activate(self):
        self.active.set()

    def all_training_done(self):
        for rank in range(self.world):
            try:
                marker=json.loads((Path(self.scheduler.output)/f'e3_gossip_training_done_rank{rank}.json').read_text())
                if marker.get('run_id')!=self.run_id or marker.get('rank')!=rank:return False
            except (OSError,ValueError,TypeError):return False
        return True

    def _normal_cancel(self,exc):
        if self.normal_shutdown or time.time()>=self.end:return True
        if self.training_done and isinstance(exc,(ConnectionError,BrokenPipeError,ConnectionResetError)):
            # An independently finished peer may have observed all teardown
            # markers before this host's NFS metadata becomes visible.
            deadline=time.monotonic()+65
            while time.monotonic()<deadline and not self.cancelled.is_set():
                if self.all_training_done():return True
                self.cancelled.wait(.25)
            return self.normal_shutdown or time.time()>=self.end
        return False

    def _check(self,last_progress,startup_deadline=None):
        if startup_deadline is None and time.time()>=self.end:
            raise InterruptedError('Gossip observation horizon reached')
        super()._check(last_progress,startup_deadline)

    def submit(self,version,array,created):
        if self.failure is not None:raise RuntimeError('Gossip transport failed') from self.failure
        if self.cancelled.is_set() or time.time()>=self.end:return False
        if array.dtype!=np.float32 or not array.flags.c_contiguous or array.size!=self.n:
            raise ValueError('Expected contiguous FP32 model snapshot')
        if version<=self.last_submitted:raise ValueError('Non-monotonic snapshot version')
        job=Job(int(version),2,0,0,array)
        job.created=float(created)
        try:self.txq.put_nowait(job)
        except queue.Full:return False
        self.last_submitted=version
        return True

    def _wait_slot(self,n,job):
        # No post-horizon drain for asynchronous learning: unfinished
        # snapshots are discarded at shutdown, never applied partially.
        ready=time.monotonic()
        while not self.cancelled.is_set():
            now=time.time()
            if now>=self.end:raise InterruptedError('Gossip horizon reached')
            if self.mode=='off':return 0.,None,False
            slot=self.tx_plan.next_credit_slot(now-self.start,n)
            if slot and self.start+slot[0]<=now+1e-6:
                return time.monotonic()-ready,self.start+slot[1],False
            target=min(self.end,self.start+slot[0]) if slot else self.end
            self.cancelled.wait(min(.1,max(.001,target-now)))
        raise InterruptedError('Gossip shutdown')

    def _await_rx_slot(self,n,job):
        # The sender schedules admission. RX must consume bytes immediately.
        return 0.

    def _worker(self,direction):
        while not self.active.wait(.1):
            if self.cancelled.is_set():return
        while not self.cancelled.is_set() and time.time()<self.end:
            job=None
            cid=None
            try:
                if direction=='tx':
                    try:job=self.txq.get(timeout=.1)
                    except queue.Empty:continue
                    if time.time()>=self.end:break
                    cid=f'{self.rank}-gossip-{job.step}'
                    self.scheduler.record(comm_id=cid,current_step=job.step,scope='peer',
                        peer_rank=self.next,sender_model_version=job.step,
                        message_created_unix=job.created,comm_ready_unix=job.created,
                        comm_start_unix=time.time(),logical_bytes=job.array.nbytes,
                        scheduler_action='start',communication_status='started')
                    self._transfer('tx',job)
                    self.scheduler.record(comm_id=cid,current_step=job.step,scope='peer',
                        peer_rank=self.next,sender_model_version=job.step,
                        comm_complete_unix=time.time(),logical_bytes=job.array.nbytes,
                        defer_duration_s=job.wait_s,scheduler_action='complete',
                        communication_status='completed')
                    self.events.put(('comm_complete',job.step,job.array.nbytes,'tcp_gossip'))
                else:
                    # An idle peer is normal; apply no timeout to waiting
                    # for the first header byte. Once a frame begins, normal
                    # v2 socket progress rules apply.
                    readable,_,_=select.select([self.rx_sock],[],[],.1)
                    if not readable:continue
                    header=self._recv(self.rx_sock,HEADER.size)
                    magic,version,phase,round_,chunk,off,n=HEADER.unpack(header)
                    if (magic!=DATA or phase!=2 or round_!=0 or chunk!=0 or off!=0
                            or n!=min(self.frame_bytes,self.n*4) or version<=self.last_received):
                        raise RuntimeError('Invalid Gossip snapshot header')
                    job=Job(version,2,0,0,np.empty(self.n,dtype=np.float32))
                    job.first_header=header
                    self._transfer('rx',job)
                    self.last_received=version
                    item=(version,job.array)
                    try:self.inbox.put_nowait(item)
                    except queue.Full:
                        try:
                            old=self.inbox.get_nowait()
                            self.events.put(('inbox_drop',old[0],0,'stale_snapshot_dropped'))
                        except queue.Empty:pass
                        self.inbox.put_nowait(item)
            except Exception as exc:
                normal=self._normal_cancel(exc)
                if cid is not None:
                    self.scheduler.record(comm_id=cid,current_step=job.step,scope='peer',
                        peer_rank=self.next,sender_model_version=job.step,
                        scheduler_action='failure',communication_status='cancelled' if normal else 'failed',
                        logical_bytes=job.array.nbytes,note=repr(exc))
                if normal:return
                self.failure=exc
                self.events.put(('comm_error',job.step if job else 0,0,repr(exc)))
                print(f'[GOSSIP FAILURE r{self.rank}] direction={direction} error={exc!r}',flush=True)
                self.cancelled.set()
                self._shutdown_sockets()
                return

    def close(self):
        self.normal_shutdown=True
        self.active.set()
        super().close()
