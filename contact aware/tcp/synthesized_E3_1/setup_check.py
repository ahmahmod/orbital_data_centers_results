"""Read-only setup verification: no deployment, network changes or downloads."""
import argparse
import shlex
from deployment import probes, ready, report
from remote import ROOT, hosts, ssh, read_state, route_guard
from network_select import validate_shared_routes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--environment',required=True)
    p.add_argument('--dataset',choices=['synthetic','cifar100'],required=True)
    a=p.parse_args()
    nodes=hosts()
    result=probes(nodes)
    report(result)
    ok=ready(result,a.environment)
    try:
        state=read_state()
        if state['network_mode']=='selective_tc':validate_shared_routes(state['nodes'])
        elif state['network_mode']=='kavlan':
            for n in state['nodes']:
                for peer in state['nodes']:
                    if n!=peer:route_guard(n['host'],n['iface'],peer['ip'],n['ip'])
        else:raise RuntimeError('unknown network mode')
        print('Network: PASS')
    except Exception as exc:
        print('Network: FAIL',exc);ok=False
    py=shlex.quote(str(ROOT.parents[1]/'.venv/bin/python'))
    for node in nodes:
        try:
            print(node,ssh(node,py+" -c 'import sys,torch,torchvision,matplotlib; assert sys.version_info[:2]==(3,13); assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0))'",timeout=30))
        except Exception as exc:
            print(node,'PyTorch: FAIL',exc);ok=False
    if a.dataset=='cifar100':
        try:print(ssh(nodes[0],py+' '+shlex.quote(str(ROOT/'download_cifar.py'))+' --check',timeout=120))
        except Exception as exc:print('Dataset: FAIL',exc);ok=False
    print('SETUP CHECK:', 'PASS' if ok else 'NOT READY')
    return 0 if ok else 1

if __name__=='__main__':raise SystemExit(main())
