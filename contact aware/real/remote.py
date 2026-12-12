"""Four-host Grid'5000 deploy-mode helpers. No oarsh: deployed nodes use ssh root."""
import json,os,pathlib,re,shlex,subprocess,tempfile,shutil
ROOT=pathlib.Path(__file__).resolve().parent

def run(argv, timeout=60, check=True):
    p=subprocess.run(argv, stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=timeout)
    if check and p.returncode:raise RuntimeError(f'{shlex.join(map(str,argv))}: {p.returncode}: {p.stderr.strip()} {p.stdout.strip()}')
    return p.stdout.strip()

def hosts():
    nf=os.getenv('OAR_NODE_FILE') or os.getenv('OAR_NODEFILE') or os.getenv('OAR_FILE_NODES')
    if not nf or not pathlib.Path(nf).is_file():raise RuntimeError('Run inside active OAR allocation')
    a=sorted(set(pathlib.Path(nf).read_text().split()))
    if len(a)!=4:raise RuntimeError(f'Expected exactly four physical hosts; got {a}')
    sites={site(h) for h in a}
    if len(sites)!=1:raise RuntimeError('kavlan-local requires one site')
    return a

def site(h):
    parts=h.split('.')
    if len(parts)<3:raise RuntimeError('Need site-qualified hostnames: '+h)
    return parts[1]

def profile(h):
    site_name=site(h)
    short=h.split('.')[0]
    found=[]
    for x in json.loads((ROOT/'sites.json').read_text()).get(site_name,[]):
        if short.startswith(x['cluster']+'-'):found.append(x)
    if len(found)!=1:raise RuntimeError(f'No safe NIC profile for {h}; add verified profile to sites.json')
    return found[0]

def data_nic(h):return profile(h)['iface']
def port_ref(h):return f"{h.split('.')[0]}-{profile(h)['eth']}.{site(h)}.grid5000.fr"

def reservation_known_hosts():
    job=os.getenv('OAR_JOB_ID','')
    if not re.fullmatch(r'[0-9]+',job):
        raise RuntimeError('Valid OAR_JOB_ID required for reservation SSH')
    allocated=hosts()
    # Separate site/job/node-set scope; never edit personal known_hosts.
    import hashlib
    digest=hashlib.sha256(('\n'.join(allocated)).encode()).hexdigest()[:16]
    directory=pathlib.Path.home()/'.ssh'/'e3-reservations'
    directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    path=directory/f'{site(allocated[0])}-{job}-{digest}.known_hosts'
    fd=os.open(path,os.O_CREAT|os.O_APPEND|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    os.close(fd)
    return path

def ssh_options(h,*,enroll=False):
    if h not in hosts():raise RuntimeError('SSH host outside current allocation: '+h)
    path=reservation_known_hosts()
    return ['-o','BatchMode=yes','-o','ConnectTimeout=10',
            '-o',f'UserKnownHostsFile={path}','-o','GlobalKnownHostsFile=/dev/null',
            '-o','StrictHostKeyChecking='+('accept-new' if enroll else 'yes'),
            '-o','UpdateHostKeys=no']

def refresh_deployed_keys(nodes):
    """Only call after a terminal Kadeploy response, within current allocation.

    New keys are TOFU, not independently authenticated. Never use during training.
    """
    if not nodes or len(set(nodes))!=len(nodes) or not set(nodes)<=set(hosts()):raise RuntimeError('Invalid allocated SSH key renewal targets')
    path=reservation_known_hosts()
    for h in nodes:
        run(['ssh-keygen','-f',str(path),'-R',h],timeout=10)
        run(['ssh-keygen','-f',str(path),'-R',h.split('.')[0]],timeout=10)
    print(f'Renewed reservation SSH key slots: {path}',flush=True)

def repair_verified_keys(fingerprints_path,nodes):
    """Replace only allocated host keys matching independently verified fingerprints."""
    if sorted(nodes)!=hosts():raise RuntimeError('Allocation changed before key repair')
    expected=json.loads(fingerprints_path.read_text())
    if not isinstance(expected,dict) or not expected or not set(expected)<=set(nodes):
        raise RuntimeError('Fingerprint JSON must map allocated FQDNs to SHA256 fingerprints')
    if any(not isinstance(v,str) or not re.fullmatch(r'SHA256:[A-Za-z0-9+/]{43}',v) for v in expected.values()):
        raise RuntimeError('Invalid SHA256 fingerprint in verification file')
    path=reservation_known_hosts()
    # Scan is discovery only; matching independently verified fingerprints is mandatory.
    with tempfile.TemporaryDirectory(prefix='.repair-',dir=path.parent) as tmp:
        tmp=pathlib.Path(tmp)
        stage=tmp/'known_hosts'
        shutil.copyfile(path,stage);stage.chmod(0o600)
        for h,fingerprint in sorted(expected.items()):
            raw=run(['ssh-keyscan','-T','5','-t','ed25519',h],timeout=15)
            candidates=[line for line in raw.splitlines() if line.split()[:2]==[h,'ssh-ed25519']]
            if len(set(candidates))!=1:raise RuntimeError('Expected exactly one ED25519 key for '+h)
            candidate=tmp/'candidate'
            candidate.write_text(candidates[0]+'\n')
            actual=run(['ssh-keygen','-E','sha256','-lf',str(candidate)],timeout=10).split()[1]
            if actual!=fingerprint:raise RuntimeError(f'{h}: verified fingerprint mismatch ({actual}); no keys changed')
            for alias in (h,h.split('.')[0]):
                run(['ssh-keygen','-f',str(stage),'-R',alias],timeout=10)
            with stage.open('a') as out:out.write(candidates[0]+'\n')
        if sorted(nodes)!=hosts():raise RuntimeError('Allocation changed during key repair')
        # Preserve the old reservation file for audit/recovery.
        with tempfile.NamedTemporaryFile(prefix=path.name+'.backup-',dir=path.parent,delete=False) as backup:
            backup.write(path.read_bytes())
        os.replace(stage,path)
    print('Repaired verified reservation keys: '+', '.join(sorted(expected)),flush=True)

def ssh(h,command,timeout=60,*,enroll=False):
    if os.getenv('E2_REMOTE_MODE','deploy')=='deploy':
        return run(['ssh',*ssh_options(h,enroll=enroll),f'root@{h}',command],timeout)
    return run(['oarsh',h,command],timeout)

def privileged(h,command,timeout=120):
    if os.getenv('E2_REMOTE_MODE','deploy')=='deploy':return ssh(h,command,timeout)
    wrapped=('if command -v sudo-g5k >/dev/null 2>&1; then sudo-g5k '+command+
             '; elif sudo -n true >/dev/null 2>&1; then sudo -n '+command+
             '; else echo "No sudo-g5k or sudo -n" >&2; exit 9; fi')
    return ssh(h,wrapped,timeout)

def remote_argv(h,command):
    if os.getenv('E2_REMOTE_MODE','deploy')=='deploy':return ['ssh',*ssh_options(h),f'root@{h}',command]
    return ['oarsh',h,command]

def read_state():
    x=json.loads((ROOT/'kavlan_state.json').read_text())
    if str(x.get('oar_job_id'))!=str(os.getenv('OAR_JOB_ID')):raise RuntimeError('KaVLAN state is for another reservation; run bootstrap.sh')
    if not os.getenv('OAR_JOB_ID') or sorted(n['host'] for n in x['nodes'])!=hosts():raise RuntimeError('KaVLAN state hosts differ from OAR allocation')
    return x

def route_guard(host,iface,peer=None,src=None):
    q=shlex.quote
    ssh(host,f'ip link show dev {q(iface)} >/dev/null')
    rt=ssh(host,'ip -4 route show default')
    if 'dev '+iface in rt:raise RuntimeError(f'{host}: {iface} carries default management route')
    # Route to management frontend/SSH peer, not merely the default route.
    conn=ssh(host,'if [ -n "${SSH_CONNECTION:-}" ]; then ip -4 route get "${SSH_CONNECTION%% *}"; fi')
    if re.search(r'\bdev\s+'+re.escape(iface)+r'\b',conn):raise RuntimeError(f'{host}: experimental NIC used for SSH')
    if peer:
        rt=ssh(host,f'ip -4 route get {q(peer)}')
        if not re.search(r'\bdev\s+'+re.escape(iface)+r'\b',rt) or not re.search(r'\bsrc\s+'+re.escape(src)+r'\b',rt):
            raise RuntimeError(f'{host}->{peer} route bypasses experimental NIC: {rt}')
    return True
