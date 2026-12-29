#!/usr/bin/env python3
"""RunQ research edition. Read ACCESS.md before a new run."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
sys.dont_write_bytecode=True
from workflow.core import ROOT, CONFIGS, verify_runtime, verify_table, executable, check, require_host

def run_name(name):
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name):
        raise argparse.ArgumentTypeError('Use a short run ID: letters, digits, underscore, hyphen.')
    return name

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='command',required=True)
    sub.add_parser('verify',help='stream SHA-256 of all packaged inputs including the model')
    build=sub.add_parser('build',help='compile C only, without weights or inference')
    build.add_argument('--config',choices=(*CONFIGS,'all'),default='all')
    for name in ['preflight','demo','articles']:
        p=sub.add_parser(name,help={'preflight':'verify tokenizer IDs without inference',
            'demo':'run a short C prompt','articles':'rerun a paired article or the full set'}[name])
        p.add_argument('--config',choices=(*CONFIGS,'all'),default='all' if name=='preflight' else 'static_kv10')
        p.add_argument('--threads',type=int,default=4)
        if name!='preflight':
            p.add_argument('--name',type=run_name,default='first-'+name)
        if name=='demo':
            p.add_argument('--prompt',default='What is two plus three? Reply with a single digit.')
            p.add_argument('--tokens',type=int,default=8)
        else:
            p.add_argument('--question',default='q002',help='q001 to q101 excluding q092, or all')
        if name=='articles':
            p.add_argument('--confirm-batch',action='store_true')
    p=sub.add_parser('replay',help='recompute from saved records; does not run inference')
    p.add_argument('--step',type=int,choices=range(1,29))
    p=sub.add_parser('stages',help='execute archived C checkpoints')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--step',type=int,choices=range(0,29))
    group.add_argument('--through',type=int,choices=range(1,29),default=28)
    p.add_argument('--bank',choices=['short','calibration','validation'],default='short')
    p.add_argument('--case',default='1',help='1..20 for short prompts; all for the batch')
    p.add_argument('--name',type=run_name,default='first-stages')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--confirm-batch',action='store_true')
    p.add_argument('--build-only',action='store_true')
    p=sub.add_parser('pipeline',help='explicit, resumable C runs of the selected path with all prompt banks')
    p.add_argument('--confirm-batch',action='store_true',required=True)
    p.add_argument('--name',type=run_name,required=True)
    p.add_argument('--threads',type=int,default=4)
    a=ap.parse_args()
    if a.command not in ('verify','replay'):
        require_host()
    if a.command=='verify':
        manifest=ROOT/'SOURCE_FILES.sha256'
        if manifest.exists():
            table={name:h for h,name in (line.split('  ',1) for line in manifest.read_text().splitlines())}
            verify_runtime()
            verify_table(table)
            print('Verified',len(table),'repository files in addition to runtime files.')
        else:
            verify_runtime()
    elif a.command=='build':
        for config in CONFIGS if a.config=='all' else (a.config,):
            print(executable(config))
    elif a.command=='replay':
        from workflow.replay import replay
        replay(a.step)
    elif a.command=='pipeline':
        from workflow.stages import run
        from workflow.replay import replay
        replay(None)
        # The two numerical banks use preselected grids; original decisions stay immutable.
        for bank in ('calibration','validation','short'):
            run(argparse.Namespace(**vars(a),bank=bank,step=None,case='all',build_only=False,
                                   through=28 if bank=='short' else 27))
    elif a.command=='stages':
        from workflow.stages import run
        run(a)
    else:
        from workflow.decoder import bench
        if a.command=='demo':
            check(0<a.tokens<=512,'demo token budget: 1..512')
        bench(a)

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit('Stopped: '+str(exc))
