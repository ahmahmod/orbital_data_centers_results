"""Recover ambiguous Kadeploy exits without submitting duplicate deployments."""
import concurrent.futures
import fcntl
import json
import os
import pathlib
import re
import shlex
import subprocess
import tempfile
import time
from remote import ROOT, hosts, ssh, refresh_deployed_keys
from e3_startup import atomic_json

def identity(environment,nodes):
    job=os.environ.get('OAR_JOB_ID')
    if not job:raise RuntimeError('Missing OAR_JOB_ID')
    return dict(job=job,environment=environment,nodes=nodes)

def load(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def probe(host,*,enroll=False):
    """Read-only readiness and boot identity. No claim of exact image name."""
    try:
        raw=ssh(host,"set -e; cat /proc/sys/kernel/random/boot_id; . /etc/os-release; printf '%s:%s\\n' \"$ID\" \"$VERSION_ID\"; nvidia-smi -L; test -r "+shlex.quote(str(ROOT/'runner.py')),timeout=25,enroll=enroll)
        lines=raw.splitlines()
        if len(lines)<3 or not re.fullmatch(r'[0-9a-f-]{36}',lines[0]) or not any('GPU ' in l for l in lines[2:]):
            raise RuntimeError('Unexpected boot/GPU output: '+raw)
        return dict(boot=lines[0],os=lines[1],gpu=lines[2:])
    except Exception as exc:return dict(error=str(exc))

def failure_kind(message):
    msg=message.lower()
    if 'host identification has changed' in msg or 'host key verification failed' in msg:
        return 'ssh_host_key'
    if 'nvidia-smi' in msg and ('command not found' in msg or 'not found' in msg or 'couldn' in msg):
        return 'gpu_runtime'
    if 'permission denied' in msg:return 'ssh_auth'
    if 'timed out' in msg or 'timeout' in msg:return 'timeout'
    return 'not_ready'

def report(result):
    for node,value in result.items():
        if 'boot' in value:
            print(f"{node}: OS={value['os']}; GPU={'; '.join(value['gpu'])}",flush=True)
        else:
            print(f"{node}: {failure_kind(value.get('error',''))}",flush=True)

def confirmed_failure(log,rc):
    # A local timeout or transport exception is not a terminal server response.
    if rc is None:return False
    lines=[line.strip() for line in log.splitlines()]
    terminal=any(re.fullmatch(r'Deployment #D-[0-9a-fA-F-]+ done',line) for line in lines)
    failed='The deployment failed on nodes' in lines
    return terminal and failed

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
    return bool(result) and all('boot' in v and (not version or v['os']=='debian:'+version[1]) for v in result.values())

def same_boot(a,b):
    return all(a.get(n,{}).get('boot')==v.get('boot') for n,v in b.items())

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
    current=probes(nodes,enroll=True)
    report(current)
    if old.get('status')=='verified' and not force and ready(current,environment) and same_boot(old.get('boot',{}),current):
        print('Reusing verified deployment for current reservation',flush=True)
        return current
    if adopt:
        if old.get('status')=='pending' and not retry:
            raise RuntimeError('Pending deployment: verify server request ended before adopting with E2_RETRY_DEPLOY=1')
        guard_idle(nodes)
        if not ready(current,environment):raise RuntimeError('Cannot adopt: all four nodes must pass OS/GPU/shared-path probe: '+str(current))
        print('Explicitly adopting existing deployment; exact image identity is user-confirmed',flush=True)
        atomic_json(state,dict(**key,status='verified',boot=current,source='explicit_adoption'))
        return current
    pending=old.get('status')=='pending'
    stamp=ROOT/'.deployment_job'
    if not old and not force and not retry and stamp.is_file() and stamp.read_text().strip()==key['job']:
        raise RuntimeError('Legacy deployment stamp exists for current job. Verify nodes, then use E2_ADOPT_DEPLOYMENT=1 to migrate without reinstalling.')
    if pending and not retry:
        print('Previous Kadeploy request may still be active; monitoring, not redeploying',flush=True)
    else:
        if old.get('status')=='verified' and not force:
            raise RuntimeError('Verified deployment boot identity changed; inspect nodes, then explicitly adopt or redeploy')
        if pending and retry:print('Explicit retry: user confirms previous deployment ended',flush=True)
        if hosts()!=nodes:raise RuntimeError('Allocation changed')
        guard_idle([n for n in nodes if 'boot' in current[n]])
        before=current
        for attempt in range(1,max_attempts+1):
            if hosts()!=nodes:raise RuntimeError('Allocation changed before deployment attempt')
            logfile=logdir/f'kadeploy_{key["job"]}_{time.time_ns()}.log'
            atomic_json(state,dict(**key,status='pending',before=before,requested=time.time(),
                                   attempt=attempt,logfile=str(logfile)))
            old=load(state)
            command=['kadeploy3','-e',environment,'-k','-f']
            with tempfile.NamedTemporaryFile(mode='w') as nf:
                nf.write('\n'.join(nodes)+'\n');nf.flush()
                command.append(nf.name)
                print('Deploying '+environment+'; log: '+str(logfile),flush=True)
                # Direct stdout to a durable log; stream with tail -f in a second shell.
                with logfile.open('w') as out:
                    with subprocess.Popen(command,stdout=out,stderr=subprocess.STDOUT) as proc:
                        deadline=time.monotonic()+int(os.getenv('E2_DEPLOY_TIMEOUT_S','2400'))
                        while proc.poll() is None and time.monotonic()<deadline:
                            print(f'Kadeploy still running; see {logfile}',flush=True)
                            try:proc.wait(timeout=30)
                            except subprocess.TimeoutExpired:pass
                        rc=proc.poll()
                        if rc is None:
                            proc.kill();proc.wait()
                log=logfile.read_text(errors='replace')
                print(log[-6000:],flush=True)
            if confirmed_failure(log,rc):
                atomic_json(state,dict(**key,status='failed',before=before,attempt=attempt,
                                       logfile=str(logfile),reason='server_confirmed_failure'))
                print(f'Confirmed server-side deployment failure (attempt {attempt}/{max_attempts})',flush=True)
                if attempt==max_attempts:
                    raise RuntimeError(f'Kadeploy failed after {attempt} attempts; inspect {logfile}; consider another cluster or contact Grid5000 support')
                time.sleep(retry_delay)
                refresh_deployed_keys(nodes)
                current=probes(nodes,enroll=True)
                report(current)
                guard_idle([n for n in nodes if 'boot' in current[n]])
                before=current
                continue
            if rc==0:
                # A terminal successful deployment can legitimately change keys.
                refresh_deployed_keys(nodes)
                current=probes(nodes,enroll=True)
                if ready(current,environment):
                    atomic_json(state,dict(**key,status='verified',boot=current,source='kadeploy_success'))
                    return current
                # A successful command can precede SSH/GPU readiness.
                old['server_success']=True;atomic_json(state,old)
            else:
                print(f'Kadeploy exit={rc}; request outcome uncertain, checking nodes before any retry',flush=True)
            break
    deadline=time.monotonic()+recovery_s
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
        if old.get('server_success') and any(failure_kind(v.get('error',''))=='ssh_host_key' for v in current.values()):
            raise RuntimeError('Deployment completed but SSH host keys need verification. Verify the allocated node fingerprints, update only those known_hosts entries, then rerun setup (no redeploy).')
        if time.monotonic()>=deadline:break
        time.sleep(15)
    raise RuntimeError('Deployment remains unverified. Inspect setup_logs and kastat3. If all nodes are correctly deployed and no deployment is active, use E2_ADOPT_DEPLOYMENT=1; if previous deployment ended unsuccessfully, use E2_RETRY_DEPLOY=1. No automatic duplicate request submitted.')

def guard_idle(nodes):
    # Reject active experiment workers or owned traffic shaping before setup.
    for h in nodes:
        result=ssh(h,"ps -eo comm=,args= | awk '$1 ~ /^python/ && $0 ~ /synthesized_E3_1\\/.*(tc_agent|ring_train|nccl_train|gossip_tcp_train|\\/train)\\.py/ {print}'; tc qdisc show | grep -E '^qdisc htb 1: .*root' || true; find /run -maxdepth 1 -name 'e2_tc_*.json' -print",timeout=25)
        if result.strip():raise RuntimeError(f'{h}: active worker or residual traffic control: {result}; inspect cleanup.sh')
