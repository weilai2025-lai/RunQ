#!/usr/bin/env python3
"""Optional successor-run FPGA mapping. A Yosys result alone is NOT sign-off."""
from datetime import datetime,timezone
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
from collections import Counter

HERE=Path(__file__).resolve().parent
TOPS=('runq_wq_row','runq_rsqrt_table','runq_kv_page')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--top',choices=(*TOPS,'all'),default='all')
    ap.add_argument('--bits',type=int,choices=(8,10),default=10)
    args=ap.parse_args()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    dest=HERE.parent/'work'/'synthesis'/stamp
    dest.mkdir(parents=True)
    for top in TOPS if args.top=='all' else [args.top]:
        folder=dest/top
        folder.mkdir()
        sources=[] if top=='runq_kv_page' else ['runq_tile.sv']
        sources.append(top+'.sv')
        # Copy just the HDL under review. All synthesis output stays under work/.
        for name in sources:(folder/name).write_bytes((HERE/name).read_bytes())
        script='read_verilog -sv '+' '.join(sources)+'\n'
        if top=='runq_kv_page':script+=f'chparam -set B {args.bits} {top}\n'
        script+=f'hierarchy -check -top {top}\nsynth_xilinx -family xc7 -top {top} -flatten\n'
        script+='check -assert\nstat\nwrite_json netlist.json\n'
        (folder/'map.ys').write_text(script)
        print('Output:',folder,flush=True)
        with (folder/'yosys.log').open('x') as out:
            subprocess.run(['yosys','-s','map.ys'],cwd=folder,stdout=out,stderr=subprocess.STDOUT,check=True)
        cells=json.loads((folder/'netlist.json').read_text())['modules'][top]['cells']
        names=Counter(cell['type'] for cell in cells.values())
        blocks={k:n for k,n in names.items() if k.startswith(('RAMB18','RAMB36'))}
        report={'top':top,'target':'xc7','memory_cells':blocks,'cell_counts':names,
                'bits':args.bits if top=='runq_kv_page' else None,
                'limit':'Technology mapping only. Inspect primitive ports, numerical results and STA separately.'}
        (folder/'mapping.json').write_text(json.dumps(report,indent=2)+'\n')
        if not blocks:sys.exit('No block RAM found in '+top+'. Mapping is unresolved; inspect the log.')
        print('Block RAM inventory:',blocks)

if __name__=='__main__':
    try:main()
    except (OSError,subprocess.SubprocessError) as e:sys.exit(str(e))
