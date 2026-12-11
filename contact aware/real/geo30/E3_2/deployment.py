"""Recover ambiguous Kadeploy exits without submitting duplicate deployments."""
import concurrent.futures
import codecs
import errno
import pty
import selectors
import fcntl
import json
import os
import pathlib
import re
import shlex
import subprocess
import tempfile
import time
from remote import ROOT, hosts, ssh, refresh_deployed_keys, repair_verified_keys, reservation_known_hosts
from e3_startup import atomic_json

def identity(environment,nodes):
    job=os.environ.get('OAR_JOB_ID')
    if not job:raise RuntimeError('Missing OAR_JOB_ID')
    return dict(job=job,environment=environment,nodes=nodes)

def load(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def probe(host,*,enroll=False):
    """Preserve boot/OS evidence even when NVIDIA or NFS is not ready."""
    result=dict(ssh_ok=False,gpu_ok=False,shared_ok=False,errors={})
    try:
        raw=ssh(host,"cat /proc/sys/kernel/random/boot_id; . /etc/os-release; printf '%s:%s\\n' \"$ID\" \"$VERSION_ID\"",timeout=25,enroll=enroll)
        result['ssh_ok']=True
        lines=raw.splitlines()
        if len(lines)!=2 or not re.fullmatch(r'[0-9a-f-]{36}',lines[0]):
            raise RuntimeError('Unexpected boot/OS output: '+raw)
        result.update(boot=lines[0],os=lines[1])
    except Exception as exc:
        result['errors']['ssh_or_os']=str(exc)
        result['error']=str(exc)
        return result
    for name,cmd in [('gpu','nvidia-smi -L'),('shared','test -r '+shlex.quote(str(ROOT/'runner.py'))+' && echo available')]:
        try:
            raw=ssh(host,cmd,timeout=25)
            if name=='gpu':
                if not any('GPU ' in l for l in raw.splitlines()):raise RuntimeError('No GPU listed: '+raw)
                result['gpu']=raw.splitlines()
            result[name+'_ok']=True
        except Exception as exc:result['errors'][name]=str(exc)
    if result['errors']:result['error']='; '.join(result['errors'].values())
    return result

def failure_kind(message):
    msg=message.lower()
    if 'host identification has changed' in msg or 'host key verification failed' in msg:
        return 'ssh_host_key'
    if 'nvidia-smi' in msg and ('command not found' in msg or 'not found' in msg or 'couldn' in msg):
        return 'gpu_runtime'
    if 'permission denied' in msg:return 'ssh_auth'
    if 'timed out' in msg or re.search(r'\b(?:readtimeout|timeoutexpired|timeout expired)\b',msg):return 'timeout'
    return 'not_ready'

def report(result):
    for node,v in result.items():
        print(f"{node}: SSH={v.get('ssh_ok',False)} boot={v.get('boot','unknown')} OS={v.get('os','unknown')} GPU={v.get('gpu_ok',False)} shared={v.get('shared_ok',False)}",flush=True)
        for stage,error in v.get('errors',{}).items():
            print(f'  {stage}: {failure_kind(error)}: {error}',flush=True)

def check_key_errors(result):
    affected=[h for h,v in result.items() if failure_kind(v.get('error',''))=='ssh_host_key']
    if affected:
        raise RuntimeError('SSH host-key verification failed for '+', '.join(affected)+
            '. No redeployment or automatic key replacement. Verify fingerprints independently; '
            'then use E2_ADOPT_DEPLOYMENT=1 E2_SSH_VERIFIED_FINGERPRINTS=/path/to/verified.json ./setup.sh '
            '(with E2_CONFIRM_NETWORK=1). Reservation key file: '+str(reservation_known_hosts()))

def confirmed_failure(log,rc):
    if rc is None:return False
    lines=[line.strip() for line in log.splitlines()]
    terminal=any(re.fullmatch(r'Deployment #D-[0-9a-fA-F-]+ done',line) for line in lines)
    failed=any(re.match(r'^The deployment failed on nodes(?:\s|:|$)',line) for line in lines)
    return terminal and failed

def failed_subset(log,nodes):
    """Only trust explicit, disjoint success/failure lists covering the request."""
    groups={'failed':set(),'success':set()}
    lookup={alias:n for n in nodes for alias in (n,n.split('.')[0])}
    group=None
    for line in log.splitlines():
        if re.match(r'^\s*The deployment failed on nodes(?:\s|:|$)',line):group='failed'
        elif re.match(r'^\s*The deployment succeeded on nodes(?:\s|:|$)',line):group='success'
        elif line and not line[0].isspace() and not any(re.match(r'^'+re.escape(alias)+r'(?:\s|:|$)',line) for alias in lookup):group=None
        if group:
            for alias in re.findall(r'[A-Za-z0-9][A-Za-z0-9.-]*',line):
                if alias in lookup:groups[group].add(lookup[alias])
    if groups['success'] & groups['failed'] or groups['success']|groups['failed']!=set(nodes):
        return None
    return sorted(groups['failed']) or None

def server_status():
    """Bounded read-only diagnostic; never interpret an empty list as proof of safety."""
    try:
        p=subprocess.run(['kastat3'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                         text=True,timeout=positive_env('E2_DEPLOY_STATUS_TIMEOUT_S',30))
        return p.returncode==0, f'kastat3 exit={p.returncode}\n{p.stdout.strip()[-6000:]}'
    except (OSError,subprocess.TimeoutExpired) as exc:
        return False,f'kastat3 unavailable or unresponsive: {exc}'

def check_server():
    ok,detail=server_status()
    print(detail,flush=True)
    if not ok:print('WARNING: kastat3 unavailable; this does not establish that deployment is unavailable.',flush=True)

def deployment_command(environment,nodefile):
    """Match the successful plain Grid5000 invocation by default."""
    command=['kadeploy3','-f',str(nodefile),'-e',environment]
    if os.getenv('E2_DEPLOY_INSTALL_KEY','0')=='1':command.append('-k')
    verbose=os.getenv('E2_DEPLOY_VERBOSE_LEVEL','')
    if verbose:
        value=int(verbose)
        if not 0<=value<=5:raise ValueError('E2_DEPLOY_VERBOSE_LEVEL must be 0..5')
        command.extend(['--verbose-level',str(value)])
    return command

def allocation_nodefile(nodes):
    # Prefer the same OAR variable as the successful manual command.
    for name in ('OAR_NODE_FILE','OAR_NODEFILE','OAR_FILE_NODES'):
        path=os.getenv(name)
        if path and pathlib.Path(path).is_file():
            if sorted(set(pathlib.Path(path).read_text().split()))==sorted(nodes):
                return path
    raise RuntimeError('No OAR node file matches the current allocation')

def run_deployment(command,logfile,timeout,live=True):
    """Use a terminal for client progress; retain output and bounded heartbeats."""
    started=time.monotonic()
    silence=positive_env('E2_DEPLOY_SILENCE_S',120)
    heartbeat=positive_env('E2_DEPLOY_HEARTBEAT_S',30)
    last_output=started
    next_heartbeat=started+heartbeat
    last_diagnostic=started
    diagnostics=logfile.with_suffix('.diagnostics.log')
    decoder=codecs.getincrementaldecoder('utf-8')(errors='replace')
    master,slave=pty.openpty()
    proc=None
    status_pool=None
    status_future=None
    def message(msg):
        print(msg,flush=True)
        with diagnostics.open('a') as diag:diag.write(msg+'\n')
    try:
        with logfile.open('wb') as out, selectors.DefaultSelector() as selector:
            proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=slave,stderr=slave)
            os.close(slave);slave=None
            selector.register(master,selectors.EVENT_READ)
            def drain(wait):
                nonlocal last_output
                if not selector.get_map():return
                for _,_ in selector.select(wait):
                    try:chunk=os.read(master,65536)
                    except OSError as exc:
                        if exc.errno!=errno.EIO:raise
                        chunk=b''
                    if not chunk:
                        selector.unregister(master)
                        continue
                    out.write(chunk);out.flush()
                    last_output=time.monotonic()
                    if live:print(decoder.decode(chunk),end='',flush=True)
            while proc.poll() is None and time.monotonic()-started<timeout:
                drain(.5)
                if not selector.get_map():time.sleep(.1)
                now=time.monotonic()
                if now>=next_heartbeat:
                    message(f'Kadeploy running: PID={proc.pid}, elapsed={now-started:.0f}/{timeout}s, last output={now-last_output:.0f}s ago; log={logfile}')
                    next_heartbeat=now+heartbeat
                if status_future is not None and status_future.done():
                    _,detail=status_future.result()
                    message(detail);status_future=None
                if now-last_output>=silence and now-last_diagnostic>=silence:
                    last_diagnostic=now
                    message('Kadeploy silent; request may still be active. Not restarting.')
                    if os.getenv('E2_DEPLOY_STATUS_ON_SILENCE','1')=='1' and status_future is None:
                        if status_pool is None:status_pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
                        status_future=status_pool.submit(server_status)
            rc=proc.poll()
            if rc is None:
                message('Kadeploy client deadline reached; server outcome is uncertain.')
                proc.kill();proc.wait()
            # Drain buffered final output, but never wait indefinitely for descendants.
            drain_deadline=time.monotonic()+2
            while selector.get_map() and time.monotonic()<drain_deadline:drain(.1)
            if live:print(decoder.decode(b'',final=True),end='',flush=True)
    finally:
        if proc is not None and proc.poll() is None:proc.kill();proc.wait()
        if slave is not None:os.close(slave)
        os.close(master)
        if status_pool is not None:status_pool.shutdown(wait=False,cancel_futures=True)
    log=logfile.read_text(errors='replace')
    if not live:print(log[-6000:],flush=True)
    print(f'Kadeploy client elapsed: {time.monotonic()-started:.1f}s; exit={rc}',flush=True)
    return rc,log

def positive_env(name,default,minimum=1):
    value=int(os.getenv(name,str(default)))
    if value<minimum:raise ValueError(f'{name} must be >= {minimum}')
    return value

def probes(nodes,*,enroll=False):
    # Enrollment is sequential to avoid concurrent writes to the key file.
    if enroll:return {h:probe(h,enroll=True) for h in nodes}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(nodes,pool.map(probe,nodes)))

def ready(result,environment):
    version=re.search(r'debian(?:nvlegacy)?(\d+)',environment)
    return bool(result) and all('boot' in v and v.get('gpu_ok',False) and v.get('shared_ok',False) and (not version or v.get('os')=='debian:'+version[1]) for v in result.values())

def same_boot(a,b):
    return bool(b) and set(a)==set(b) and all(v.get('boot') and a.get(n,{}).get('boot')==v['boot'] for n,v in b.items())

def deploy(environment,nodes,force=False,adopt=False,retry=False):
    logdir=ROOT/'setup_logs';logdir.mkdir(exist_ok=True)
    with (logdir/'deployment.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another deployment helper is active')
        return _deploy(environment,nodes,force,adopt,retry)

def _deploy(environment,nodes,force=False,adopt=False,retry=False):
    key=identity(environment,nodes)
    logdir=ROOT/'setup_logs';logdir.mkdir(exist_ok=True)
    state=logdir/f'deployment_{key["job"]}.json'
    old=load(state)
    if old and any(old.get(k)!=v for k,v in key.items()):
        if not force:raise RuntimeError('Deployment record differs from requested nodes/image; explicitly use E2_REDEPLOY=1 after checking no active deployment')
        old={}
    max_attempts=positive_env('E2_DEPLOY_MAX_ATTEMPTS',2)
    retry_delay=positive_env('E2_DEPLOY_RETRY_DELAY_S',30,0)
    recovery_s=positive_env('E2_DEPLOY_RECOVERY_S',120,0)
    # Fresh reservations deliberately perform no remote SSH/key preflight.
    # Only existing verified records or explicit adoption need live checks.
    if adopt and old.get('status')=='pending' and not retry and not old.get('server_success'):
        raise RuntimeError('Pending deployment: verify server request ended before adopting with E2_RETRY_DEPLOY=1')
    verified_keys=os.getenv('E2_SSH_VERIFIED_FINGERPRINTS')
    if verified_keys:
        if not adopt or force:
            raise RuntimeError('Verified key repair requires adoption, not redeployment')
        repair_verified_keys(pathlib.Path(verified_keys),nodes)
    current={}
    if adopt or (old.get('status')=='verified' and not force):
        current=probes(nodes,enroll=True)
        report(current)
    timeout=positive_env('E2_DEPLOY_TIMEOUT_S',2400)
    gpu_timeout=positive_env('E2_GPU_READY_TIMEOUT_S',120,0)
    if old.get('status')=='verified' and not force and same_boot(old.get('boot',{}),current) and not ready(current,environment):
        deadline=time.monotonic()+gpu_timeout
        while time.monotonic()<deadline and not ready(current,environment):
            time.sleep(min(5,max(0,deadline-time.monotonic())))
            current=probes(nodes)
        report(current)
    if old.get('status')=='verified' and not force and ready(current,environment) and same_boot(old.get('boot',{}),current):
        print('Reusing verified deployment for current reservation',flush=True)
        return current
    if adopt:
        if not ready(current,environment):
            check_key_errors(current)
            raise RuntimeError('Cannot adopt: all four nodes must pass OS/GPU/shared-path probe; see readiness report above')
        guard_idle(nodes)
        print('Explicitly adopting existing deployment; exact image identity is user-confirmed',flush=True)
        atomic_json(state,dict(**key,status='verified',boot=current,source='explicit_adoption'))
        return current
    pending=old.get('status')=='pending'
    stamp=ROOT/'.deployment_job'
    if not old and not force and not retry and stamp.is_file() and stamp.read_text().strip()==key['job']:
        raise RuntimeError('Legacy deployment stamp exists for current job. Verify nodes, then use E2_ADOPT_DEPLOYMENT=1 to migrate without reinstalling.')
    if pending and (not retry or old.get('server_success')):
        print('Previous Kadeploy request may still be active; monitoring, not redeploying',flush=True)
    else:
        if old.get('status')=='verified' and not force:
            check_key_errors(current)
            if same_boot(old.get('boot',{}),current):raise RuntimeError('Verified boot IDs unchanged but GPU/shared runtime is not ready; investigate drivers or filesystem, do not redeploy automatically')
            raise RuntimeError('Verified deployment boot identity changed; inspect nodes, then explicitly adopt or redeploy')
        if pending and retry:
            print('Explicit retry: user confirms previous deployment ended',flush=True)
        if hosts()!=nodes:raise RuntimeError('Allocation changed')
        # No SSH before deployment on fresh nodes. Explicit redeployment of a
        # previously verified reservation still requires an idle check.
        if force and old.get('status')=='verified':guard_idle(nodes)
        before=old.get('before',{})
        targets=list(nodes)
        for attempt in range(1,max_attempts+1):
            if hosts()!=nodes:raise RuntimeError('Allocation changed before deployment attempt')
            if os.getenv('E2_DEPLOY_SERVER_PREFLIGHT','0')=='1':check_server()
            logfile=logdir/f'kadeploy_{key["job"]}_{time.time_ns()}.log'
            atomic_json(state,dict(**key,status='pending',before=before,requested=time.time(),
                                   attempt=attempt,logfile=str(logfile),targets=targets))
            old=load(state)
            with tempfile.NamedTemporaryFile(mode='w') as nf:
                nf.write('\n'.join(targets)+'\n');nf.flush()
                nodefile=allocation_nodefile(nodes) if targets==nodes else nf.name
                command=deployment_command(environment,nodefile)
                print('Deploying: '+shlex.join(command)+'; log: '+str(logfile),flush=True)
                rc,log=run_deployment(command,logfile,timeout,os.getenv('E2_DEPLOY_LIVE_OUTPUT','1')=='1')
            if hosts()!=nodes:raise RuntimeError('Allocation changed during deployment')
            if confirmed_failure(log,rc):
                atomic_json(state,dict(**key,status='failed',before=before,attempt=attempt,
                                       logfile=str(logfile),reason='server_confirmed_failure'))
                print(f'Confirmed server-side deployment failure (attempt {attempt}/{max_attempts})',flush=True)
                if attempt==max_attempts:
                    raise RuntimeError(f'Kadeploy failed after {attempt} attempts; inspect {logfile}; consider another cluster or contact Grid5000 support')
                time.sleep(retry_delay)
                failed=failed_subset(log,targets)
                # Renew only nodes for which a terminal deployment was requested.
                refresh_deployed_keys(targets)
                current=probes(nodes,enroll=True)
                report(current)
                guard_idle([n for n in nodes if 'boot' in current[n]])
                if failed and os.getenv('E2_DEPLOY_RETRY_FAILED_ONLY','1')=='1':
                    good=[n for n in nodes if n not in failed]
                    if good and ready({n:current[n] for n in good},environment):
                        targets=failed
                    else:targets=list(nodes)
                else:targets=list(nodes)
                print('Retry targets:',targets,flush=True)
                continue
            if rc==0 and not re.search(r'^\s*The deployment failed on nodes',log,re.M):
                # Persist terminal success before refreshing the requested key slots.
                old['server_success']=True;atomic_json(state,old)
                # A terminal successful deployment can legitimately change keys.
                refresh_deployed_keys(targets)
                current=probes(nodes,enroll=True)
                if ready(current,environment):
                    atomic_json(state,dict(**key,status='verified',boot=current,source='kadeploy_success'))
                    return current
                # A successful command can precede SSH/GPU readiness.
            else:
                print(f'Kadeploy exit={rc}; request outcome uncertain, checking nodes before any retry',flush=True)
            break
    deadline=time.monotonic()+max(recovery_s,gpu_timeout if old.get('server_success') else 0)
    while True:
        if hosts()!=nodes:raise RuntimeError('Allocation changed during recovery')
        current=probes(nodes,enroll=bool(old.get('server_success')))
        before=old.get('before',{})
        changed=all(before.get(n,{}).get('boot') and before[n]['boot']!=current[n].get('boot') for n in nodes)
        if ready(current,environment) and (old.get('server_success') or changed):
            # For an ambiguous response, require a second stable readiness probe.
            time.sleep(10)
            again=probes(nodes)
            if ready(again,environment) and same_boot(current,again):
                atomic_json(state,dict(**key,status='verified',boot=again,source='recovered_boot_and_runtime'))
                print('Recovered deployment after readiness verification',flush=True)
                return again
        report(current)
        check_key_errors(current)
        if time.monotonic()>=deadline:break
        time.sleep(15)
    raise RuntimeError('Deployment remains unverified. Inspect setup_logs and kastat3. If all nodes are correctly deployed and no deployment is active, use E2_ADOPT_DEPLOYMENT=1; if previous deployment ended unsuccessfully, use E2_RETRY_DEPLOY=1. No automatic duplicate request submitted.')

def guard_idle(nodes):
    # Reject active experiment workers or owned traffic shaping before setup.
    for h in nodes:
        result=ssh(h,"ps -eo comm=,args= | awk '$1 ~ /^python/ && $0 ~ /synthesized_E3_1\\/.*\\.py/ {print}'; tc qdisc show | grep -E '^qdisc htb 1: .*root' || true; find /run -maxdepth 1 -name 'e2_tc_*.json' -print",timeout=25)
        if result.strip():raise RuntimeError(f'{h}: active worker or residual traffic control: {result}; inspect cleanup.sh')
