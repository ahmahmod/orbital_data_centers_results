# E2_FULL_METRICS_V1
#!/usr/bin/env python3
"""E3_1 asynchronous TCP Gossip; no collective after startup."""
import argparse,csv,datetime,json,os,pathlib,random,time,traceback,threading,queue
import torch
import torch.distributed as dist
import socket
import sys
from pathlib import Path
from e2_metrics import STEP_FIELDS, VALIDATION_FIELDS, writer, sync_cuda, evaluate_local, ResourceSampler, close_loaders
from torchvision import models
from e1_training import add_training_arguments, validate_training_args, loaders, lr_at
from e3_schedule import ContactScheduler
from communication.gossip_transport import GossipTransport
from e3_startup import publish_ready, await_start, publish_failure

def emit(writer,rank,event,step,**extra):
    writer.writerow(dict(rank=rank,event=event,step=step,unix_s=time.time(),**extra))

def flatten_model(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

@torch.no_grad()
def set_model(model,vector):
    offset=0
    for p in model.parameters():
        n=p.numel();p.copy_(vector[offset:offset+n].reshape(p.shape));offset+=n

def evaluate(model,loader,device):
    model.eval();n=0;correct=0
    with torch.no_grad():
        for x,y in loader:
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            pred=model(x).argmax(1);n+=len(y);correct+=(pred==y).sum().item()
    model.train()
    return correct/max(n,1)


def main(methods=('gossip8','gossip64')):
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=methods,required=True)
    p.add_argument('--rank',type=int,required=True);p.add_argument('--world',type=int,default=4)
    p.add_argument('--master',required=True);p.add_argument('--port',type=int,default=29527)
    p.add_argument('--start',type=float,required=True);p.add_argument('--duration',type=int,default=3600)
    p.add_argument('--data-root',required=True);p.add_argument('--output',required=True)
    add_training_arguments(p)
    p.add_argument('--outer-lr',type=float,default=0.3);p.add_argument('--outer-momentum',type=float,default=.9)
    p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--log-every',type=int,default=20)
    p.add_argument('--eval-interval-s',type=float,default=float(os.getenv('E2_EVAL_INTERVAL_S','300')))
    p.add_argument('--resource-interval-s',type=float,default=float(os.getenv('E2_RESOURCE_INTERVAL_S','2')))
    p.add_argument('--comm-timeout',type=int,default=900,help='Reactive TCP no-progress timeout in seconds')
    p.add_argument('--dataset',choices=['cifar100','synthetic'],default='cifar100')
    p.add_argument('--eval-steps',type=int,default=int(os.getenv('E3_EVAL_STEPS','128')))
    a=p.parse_args()
    validate_training_args(a)
    h=int(''.join(c for c in a.method if c.isdigit()) or '1')
    if a.eval_steps<1 or a.eval_steps%h:raise ValueError('eval-steps must be a positive multiple of H')
    if a.world != 4:raise ValueError('E3 ring requires four ranks')
    if a.comm_timeout<=0:raise ValueError('comm-timeout must be positive')
    if not (0 < a.outer_lr <= 1):raise ValueError('outer-lr must be in (0, 1]')
    if not (0 <= a.outer_momentum < 1):raise ValueError('outer-momentum must be in [0, 1)')
    if a.eval_every<1:raise ValueError('--eval-every must be positive')
    os.environ['MASTER_ADDR']=a.master;os.environ['MASTER_PORT']=str(a.port)
    torch.manual_seed(a.seed);random.seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark=True
    rank=a.rank;device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda':raise RuntimeError('E2 requires real CUDA GPU on each node')
    torch.cuda.set_device(0)
    output=pathlib.Path(a.output);output.mkdir(parents=True,exist_ok=True)
    eventfile=(output/f'e2_events_rank{rank}.csv').open('w',newline='',buffering=1)
    ev=csv.DictWriter(eventfile,fieldnames=['rank','event','step','unix_s','method','logical_bytes','peer','detail'])
    ev.writeheader()
    schedule_mode=os.environ.get('E3_SCHEDULE_MODE','off')
    if schedule_mode not in ('off','aware'):
        raise ValueError('schedule mode off|aware')
    scheduler=ContactScheduler(os.environ['E3_TRACE'],a.start,a.duration,rank,a.method,output,
        mode=schedule_mode,margin=float(os.getenv('E3_RING_MARGIN_S','.5')),
        factor=float(os.getenv('E3_RING_FACTOR','2')),
        min_transfer=float(os.getenv('E3_RING_MIN_TRANSFER_S','.02')),
        run_id=os.environ.get('E3_RUN_ID',''),rate_scale=float(os.getenv('E3_RATE_SCALE','1')))
    if rank==0:print(f'[E3] mode={schedule_mode}; transport=decentralized_tcp_ring',flush=True)
    event_lock=threading.Lock()
    def log(event,step,bytes=0,peer='',detail=''):
        with event_lock:
            ev.writerow(dict(rank=rank,event=event,step=step,unix_s=time.time(),method=a.method,logical_bytes=bytes,peer=peer,detail=detail))
    progress,prog=writer(output/f'steps_rank{rank}.csv',STEP_FIELDS)
    valfile,valwriter=writer(output/f'validation_rank{rank}.csv',VALIDATION_FIELDS)
    iface=os.getenv('NCCL_SOCKET_IFNAME','') or os.getenv('E2_NET_IFACE','')
    resources=ResourceSampler(output,rank,iface,a.start,a.resource_interval_s) if iface else None
    next_validation=a.start + a.eval_interval_s if a.eval_interval_s>0 else float('inf')
    model=models.resnet18(num_classes=100)
    model.conv1=torch.nn.Conv2d(3,64,kernel_size=3,stride=1,padding=1,bias=False)
    model.maxpool=torch.nn.Identity()
    model=model.to(device)
    opt=torch.optim.SGD(model.parameters(),lr=a.lr,momentum=a.momentum,weight_decay=a.weight_decay)
    criterion=torch.nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    amp=not a.no_amp
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    loader,testloader,sampler,train_n,val_n=loaders(a,rank,a.world)
    epoch=0
    sampler.set_epoch(epoch)
    data_iter=iter(loader)
    # Gloo is used ONLY before replay to establish identical initial weights.
    # No torch.distributed process group remains active during training.
    dist.init_process_group(backend='gloo',init_method='env://',world_size=a.world,rank=rank,
                            timeout=datetime.timedelta(seconds=a.comm_timeout))
    try:
        with torch.no_grad():
            for tensor in model.state_dict().values():
                host_tensor=tensor.detach().cpu().contiguous()
                dist.broadcast(host_tensor,src=0)
                tensor.copy_(host_tensor.to(device))
        dist.barrier()
    finally:
        dist.destroy_process_group()
    ring=GossipTransport(rank,json.loads(os.environ['E3_RING_PEERS']),
        int(os.getenv('E3_RING_PORT',str(a.port+1))),os.environ.get('E3_RUN_ID',''),scheduler,
        frame_bytes=int(os.getenv('E3_RING_FRAME_BYTES','1048576')),
        margin=float(os.getenv('E3_RING_MARGIN_S','.5')),
        factor=float(os.getenv('E3_RING_FACTOR','2')),
        open_guard=float(os.getenv('E3_RING_OPEN_GUARD_S','.25')),
        min_transfer=float(os.getenv('E3_RING_MIN_TRANSFER_S','.02')),
        connect_timeout=float(os.getenv('E3_RING_CONNECT_TIMEOUT_S','180')),
        io_timeout=a.comm_timeout,
        drain_guard=float(os.getenv('E3_RING_DRAIN_GUARD_S','2')),
        drain_timeout=float(os.getenv('E3_RING_DRAIN_TIMEOUT_S','240')),
        max_inflight=int(os.getenv('E3_RING_MAX_INFLIGHT','32')),
        num_params=sum(p.numel() for p in model.parameters()))
    ring.connect()
    print(f'[Rank {rank}] Ring TX->{ring.next} RX<-{ring.prev} connected; '
          f'mode={schedule_mode}; frame_bytes={ring.frame_bytes}',flush=True)

    # Initial model broadcast and both socket connections finish before replay.
    validation_model=model
    initial_metrics=evaluate_local(validation_model,testloader,device,torch,amp=amp)
    initial_stamp=time.time()
    startup_run_id=os.environ.get('E3_RUN_ID','')
    if startup_run_id:
        publish_ready(output,rank,startup_run_id)
        log('worker_ready',0,detail='startup_barrier_ready')
        new_start=await_start(output,startup_run_id,
             timeout_s=float(os.environ.get('E3_STARTUP_READY_TIMEOUT','1800')))
        old_start=a.start
        a.start=new_start
        scheduler.start=new_start
        scheduler.end=new_start+a.duration
        ring.set_epoch(new_start,a.duration)
        next_validation=new_start+a.eval_interval_s if a.eval_interval_s>0 else float('inf')
        log('shared_start_received',0,detail=f'old={old_start:.6f};new={new_start:.6f}')
    else:
        log('worker_ready',0,detail='legacy_fixed_start_no_run_id')
    while time.time()<a.start:time.sleep(min(.05,a.start-time.time()))
    ring.activate()
    if resources:
        resources.start=a.start
        resources.start_sampling()
    start=time.time();step=0;local_samples=0
    comm_events=0;comm_bytes=0;comm_seconds=0.0;comm_max=0.0;comm_failures=0
    sync_every=int(''.join(c for c in a.method if c.isdigit()) or '1')
    submitted=0
    applied=0
    skipped=0
    outer_round=0
    last_validated=-1
    def validate_checkpoint(kind,metrics=None,evaluated=None):
        nonlocal last_validated
        acc,v_loss,n,v_sec=metrics if metrics is not None else evaluate_local(
            validation_model,testloader,device,torch,amp=amp)
        stamp=time.time() if evaluated is None else evaluated
        # Initial model was measured before readiness; place it at trace t=0.
        recorded=a.start if kind=='initial' else stamp
        rec=dict(experiment='E3_1',method=a.method,rank=rank,
            epoch=step/len(loader),completed_epochs=step//len(loader),
            step=step,unix_time_s=recorded,elapsed_s=recorded-a.start,
            val_loss=v_loss,val_accuracy=acc,val_samples=n,val_s=v_sec,
            local_samples=local_samples,global_samples_approx=local_samples*a.world,
            validation_kind=kind,evaluated_unix_s=stamp,outer_round=outer_round,
            within_horizon=int(recorded<=scheduler.end))
        valwriter.writerow(rec)
        if rank==0:
            with (output/'validation.csv').open('a',newline='') as legacy:
                lw=csv.writer(legacy)
                if legacy.tell()==0:lw.writerow(['unix_s','elapsed_s','step','accuracy','method','val_accuracy','val_loss'])
                lw.writerow([recorded,recorded-a.start,step,acc,a.method,acc,v_loss])
        last_validated=step
    def communicate(step,send=True):
        nonlocal submitted,applied,skipped
        while True:
            try:kind,version,payload,detail=ring.events.get_nowait()
            except queue.Empty:break
            log(kind,version,payload,ring.next,detail)
        if ring.failure is not None:raise RuntimeError('Gossip transport failed') from ring.failure
        if time.time()>=scheduler.end:return
        while True:
            try:version,weights=ring.inbox.get_nowait()
            except queue.Empty:break
            own=flatten_model(model)
            set_model(model,.5*own+.5*torch.from_numpy(weights).to(device))
            applied+=1
            log('model_apply',step,detail=f'gossip_from_rank={ring.prev};received_version={version};step_difference={step-version}')
        if send and step%sync_every==0 and time.time()<scheduler.end:
            # Preserve the old Gloo policy: one queued snapshot, skip new if busy.
            if ring.txq.full():
                skipped+=1;log('comm_skipped_busy',step,0,ring.next,'outbox_full')
                return
            created=time.time()
            payload=flatten_model(model).to(device='cpu',dtype=torch.float32).contiguous().numpy()
            if ring.submit(step,payload,created):
                submitted+=1;log('comm_ready',step,payload.nbytes,ring.next,'tcp_gossip')
            else:
                skipped+=1;log('comm_skipped_busy',step,0,ring.next,'outbox_full_or_horizon')

    try:
        validate_checkpoint('initial',initial_metrics,initial_stamp)
        reason='epochs_completed'
        while step<a.epochs*len(loader) and time.time()<scheduler.end:
            wait_start=time.perf_counter()
            try:x,y=next(data_iter)
            except StopIteration:
                epoch+=1
                log('epoch_finished',step,detail=f'epoch={epoch}')
                sampler.set_epoch(epoch)
                data_iter=iter(loader)
                x,y=next(data_iter)
            step_t0=time.perf_counter();batch_wait=step_t0-wait_start
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            sync_cuda(torch);t_h2d=time.perf_counter()
            current_lr=lr_at(epoch,a)
            for group in opt.param_groups:group['lr']=current_lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
                logits=model(x);loss=criterion(logits,y)
            sync_cuda(torch);t_forward=time.perf_counter()
            scaler.scale(loss).backward()
            sync_cuda(torch);t_backward=time.perf_counter()
            scaler.step(opt);scaler.update();sync_cuda(torch);t_optimizer=time.perf_counter()
            step+=1;local_samples+=len(y)
            log('local_optimizer_step',step)
            communicate(step)
            sync_cuda(torch);step_end=time.perf_counter();now=time.time()
            prog.writerow(dict(experiment='E3_1',host=socket.gethostname(),rank=rank,local_rank=0,
                epoch=epoch+1,step=step,unix_s=now,unix_time_s=now,elapsed_s=now-a.start,
                loss=float(loss.detach()),lr=current_lr,local_samples=local_samples,
                global_samples_approx=local_samples*a.world,batch_samples=len(y),
                step_s=step_end-step_t0,batch_wait_s=batch_wait,h2d_s=t_h2d-step_t0,
                forward_s=t_forward-t_h2d,backward_with_comm_s=t_backward-t_forward,
                optimizer_s=t_optimizer-t_backward,other_s=step_end-t_optimizer,
                collectives=0,collective_bytes_logical=0,collective_failures=0,
                gpu_memory_allocated_mb=torch.cuda.memory_allocated(device)/(1024**2),
                samples_per_s=len(y)/max(step_end-step_t0,1e-9),step_wall_s=step_end-wait_start))
            if step%a.eval_steps==0 and now<scheduler.end:
                validate_checkpoint('periodic')
            if rank==0 and (step==1 or step%a.log_every==0):
                print(f'[{a.method.upper()}] Step={step} Loss={loss.item():.4f} Elapsed={now-a.start:.1f}s '
                      f'submitted={submitted} applied={applied} skipped={skipped}',flush=True)
        if step<a.epochs*len(loader):reason='wall_budget'
        # Freeze the final training model. Keep RX alive until all peers finish,
        # without applying further snapshots or performing extra SGD.
        if last_validated!=step:validate_checkpoint('final')
        log('run_finished',step,detail=reason)
        from e3_startup import atomic_json
        ring.training_done=True
        atomic_json(output/f'e3_gossip_training_done_rank{rank}.json',
            dict(run_id=os.environ.get('E3_RUN_ID',''),rank=rank,step=step,reason=reason))
        deadline=time.monotonic()+max(65.,scheduler.end-time.time()+65.)
        while not ring.all_training_done():
            from e3_startup import failure_status
            if failure_status(output,os.environ.get('E3_RUN_ID','')):
                raise RuntimeError('Gossip peer reported failure before teardown')
            if ring.failure is not None:raise RuntimeError('Gossip transport failed') from ring.failure
            if time.monotonic()>deadline:raise TimeoutError('Gossip teardown readiness timeout')
            time.sleep(.5)
        ring.close()
        # Drain event records after background threads stop, without model updates.
        while True:
            try:kind,version,payload,detail=ring.events.get_nowait()
            except queue.Empty:break
            log(kind,version,payload,ring.next,detail)
        if ring.failure is not None:raise RuntimeError('Gossip transport failed') from ring.failure
        print(f'[Rank {rank}] Training finished at step={step}; epochs_completed={step//len(loader)}; reason={reason}',flush=True)
    except Exception:
        log('run_failed',step,detail=traceback.format_exc()[-1500:])
        if os.environ.get('E3_RUN_ID'):
            publish_failure(output,rank,os.environ['E3_RUN_ID'],traceback.format_exc()[-1500:])
        raise
    finally:
        if resources:resources.close()
        ring.close()
        scheduler.close()
        eventfile.close();progress.close();valfile.close()
        close_loaders(loader,testloader)
    from e3_startup import atomic_json
    atomic_json(output/f'e3_trainer_done_rank{rank}.json',dict(
        run_id=os.environ.get('E3_RUN_ID',''),rank=rank,step=step,
        completed_epochs=step//len(loader),reason=reason,finished_unix=time.time(),
        submitted_snapshots=submitted,applied_snapshots=applied,skipped_snapshots=skipped))
if __name__=='__main__':main()
