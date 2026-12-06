"""Read-only sampled TCP telemetry for the native NCCL trainer."""
import argparse,csv,json,os,re,shutil,socket,subprocess,tempfile,threading,time
from pathlib import Path
COUNTERS=('bytes_sent','bytes_retrans','bytes_acked','bytes_received','data_segs_out','segs_out','total_retrans')
STATES=('rto','backoff','cwnd','ssthresh','mss','unacked','lost','notsent','rtt','delivery_rate','timer')
FIELDS=('rank','sample','unix_s','monotonic_s','query_s','local','peer','cookie','inode','scope')+COUNTERS+STATES

def config(env=None,enabled=True):
    e=os.environ if env is None else env
    flag=e.get('E3_TCP_MONITOR','1' if enabled else '0')
    ms=int(e.get('E3_TCP_SAMPLE_INTERVAL_MS','100'))
    ns=int(e.get('E3_TCP_NSTAT_INTERVAL_MS','1000'))
    if flag not in ('0','1') or not 50<=ms<=5000 or not 100<=ns<=10000:
        raise ValueError('Invalid TCP monitor flag/interval')
    return dict(enabled=flag=='1' and enabled,sample_ms=ms,nstat_ms=ns,backend='ss_v1')

def command(args):
    return subprocess.check_output(args,text=True,stderr=subprocess.PIPE,timeout=4)
def endpoint(s):
    host,port=s.rsplit(':',1)
    return host.strip('[]').removeprefix('::ffff:'),port
def parse_ss(raw,pid,peers,master_port):
    result=[]
    for line in raw.splitlines():
        p=line.split()
        if p and p[0]=='tcp':p=p[1:]
        if p and p[0] in ('ESTAB','ESTABLISHED'):p=p[1:]
        if len(p)<4 or not p[0].isdigit():continue
        local,peer=p[2:4]
        try:lh,lp=endpoint(local);ph,pp=endpoint(peer)
        except ValueError:continue
        if ph not in peers or not re.search(r'\bpid='+str(pid)+r'\b',line):continue
        if str(master_port) in (lp,pp):continue
        row=dict(local=local,peer=peer,scope='trainer_peer_candidate')
        for k,pattern in [('cookie',r'\bsk:([0-9a-fA-F]+)'),('inode',r'\bino:(\d+)')]:
            m=re.search(pattern,line);row[k]=m.group(1) if m else ''
        for k in COUNTERS+STATES:
            m=re.search(r'(?:^|\s)'+re.escape(k)+r':([^\s]+)',line)
            if m:row[k]=m.group(1)
        m=re.search(r'\bretrans:(\d+)/(\d+)',line)
        row['total_retrans']=int(m.group(2)) if m else 0
        # Modern iproute2 omits zero-valued counters; preflight verifies byte support.
        for k in ('backoff','unacked','notsent','lost','bytes_retrans'):row.setdefault(k,0)
        m=re.search(r'\btimer:\(([^)]*)\)',line)
        if m:row['timer']=m.group(1)
        m=re.search(r'\bdelivery_rate\s+(\S+)',line)
        if m:row['delivery_rate']=m.group(1)
        if 'rtt' in row:row['rtt']=row['rtt'].split('/')[0]
        result.append(row)
    return result

class Monitor:
    def __init__(self,output,rank,pid,peers,master_port,cfg):
        self.output=Path(output)/'tcp_monitor'
        self.rank=rank;self.pid=pid;self.peers=set(peers);self.port=master_port;self.cfg=cfg
        self.local=Path(tempfile.mkdtemp(prefix='e3-tcp-'))
        self.stop=threading.Event()
        self.status=dict(rank=rank,samples=0,rows=0,empty=0,errors=[],max_query_s=0.,max_gap_s=0.,complete=False)
        self.last=None;self.thread=None
        self.fp=(self.local/f'socket_stats_rank{rank}.csv').open('w',newline='')
        self.w=csv.DictWriter(self.fp,fieldnames=FIELDS);self.w.writeheader()
        self.nf=(self.local/f'nstat_rank{rank}.csv').open('w',newline='')
        self.nw=csv.writer(self.nf);self.nw.writerow(['unix_s','counter','value'])
    def error(self,e):
        if len(self.status['errors'])<20:self.status['errors'].append(str(e))
        self.status['error_count']=self.status.get('error_count',0)+1
    def sample(self):
        t=time.time();m=time.monotonic()
        try:
            raw=command(['ss','-tinpoeOH','state','established'])
            q=time.monotonic()-m
            rows=parse_ss(raw,self.pid,self.peers,self.port)
            self.status['samples']+=1
            self.status['max_query_s']=max(self.status['max_query_s'],q)
            if self.last is not None:self.status['max_gap_s']=max(self.status['max_gap_s'],m-self.last)
            self.last=m
            if not rows:self.status['empty']+=1
            for row in rows:self.w.writerow(dict(row,rank=self.rank,sample=self.status['samples'],unix_s=t+q/2,monotonic_s=m+q/2,query_s=q))
            self.status['rows']+=len(rows)
            self.fp.flush()
            return rows
        except Exception as e:self.error(e);return []
    def nstat(self):
        try:
            t=time.time()
            for line in command(['nstat','-az']).splitlines():
                p=line.split()
                if len(p)>=2 and p[0].startswith('Tcp') and p[1].isdigit():self.nw.writerow([t,p[0],p[1]])
            self.nf.flush()
        except Exception as e:self.error('nstat: '+str(e))
    def loop(self):
        deadline=time.monotonic();next_ns=deadline
        while not self.stop.is_set():
            self.sample()
            if time.monotonic()>=next_ns:
                self.nstat();next_ns=time.monotonic()+self.cfg['nstat_ms']/1000
            deadline+=self.cfg['sample_ms']/1000
            if deadline<time.monotonic():deadline=time.monotonic()
            self.stop.wait(max(0,deadline-time.monotonic()))
    def start(self):
        rows=self.sample()
        if not rows:
            self.close()
            raise RuntimeError('No owned peer sockets after NCCL initialization; verify ss and NET/Socket')
        self.thread=threading.Thread(target=self.loop,daemon=True,name='tcp-monitor')
        self.thread.start()
    def close(self):
        self.stop.set()
        if self.thread:self.thread.join(12)
        if self.thread and self.thread.is_alive():raise RuntimeError('TCP monitor failed to stop: '+str(self.local))
        self.sample();self.nstat()
        self.fp.close();self.nf.close()
        self.status['complete']=bool(self.status['rows'] and not self.status.get('error_count'))
        self.status['scope']='owned established peer sockets excluding master port; NCCL bootstrap/control candidates may remain'
        self.status['local_path']=str(self.local)
        self.output.mkdir(parents=True,exist_ok=True)
        for f in self.local.iterdir():
            dst=self.output/f.name;tmp=dst.with_suffix('.tmp')
            shutil.copyfile(f,tmp);os.replace(tmp,dst)
        dst=self.output/f'monitor_status_rank{self.rank}.json'
        tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(self.status,indent=2));os.replace(tmp,dst)
        shutil.rmtree(self.local)
        if not self.status['complete']:raise RuntimeError('TCP monitoring incomplete: '+str(self.status))

def smoke():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0));listener.listen()
        with socket.create_connection(listener.getsockname()) as client:
            conn,_=listener.accept()
            with conn,tempfile.TemporaryDirectory() as d:
                mon=Monitor(d,0,os.getpid(),{'127.0.0.1'},0,config())
                mon.start()
                client.sendall(b'x'*65536)
                received=0
                while received<65536:received+=len(conn.recv(65536))
                time.sleep(.5);mon.close()
                with open(Path(d)/'tcp_monitor/socket_stats_rank0.csv') as f:rows=list(csv.DictReader(f))
                assert max(int(x['bytes_acked'] or 0) for x in rows)>=65536,'Missing ACK byte progress'
                assert all(x['cwnd'] and x['rto'] for x in rows),'Missing TCP state'
                print('PASS: ss ownership, byte progress, RTO/cwnd, nstat and CSV export')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--test',action='store_true');a=ap.parse_args()
    if not a.test:ap.error('Use --test; training starts the monitor automatically')
    smoke()
