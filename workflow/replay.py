"""Read-only reconstruction. This code never imports the C runner or launches a process."""
from collections import Counter
from statistics import mean
from .core import read, CONFIGS

def compare(a,b):
    """Use paired question IDs, not the difference between two unpaired totals."""
    before={row['id']:row for row in a}
    result={'regained':[],'lost':[]}
    for row in b:
        old=before[row['id']]['rating']!='fail'
        new=row['rating']!='fail'
        if old!=new:
            result['regained' if new else 'lost'].append(row['number'])
    return result

def explain(label,rows,anchor,parent=None):
    counts=Counter(row['rating'] for row in rows)
    print(' ',label,'core',counts['pass']+counts['warning'],'of',len(rows),
          'pass / warning / fail',*(counts[k] for k in ('pass','warning','fail')))
    if parent is not None:
        print('    vs adjacent:',compare(parent,rows))
    print('    vs original:',compare(anchor,rows))

def wo():
    # Same-input projection error, NOT the difference between two decoders.
    data=read('workflow/evidence/e14/coefficients.json')['candidates']
    limits=read('workflow/evidence/e14/method.json')['selection']
    checks=read('workflow/evidence/e14/selection.json')['range_checks']
    for branch,records in data.items():
        selected=None
        for candidate in sorted(records,key=lambda v:v['bits']):
            n=sum(r['count'] for r in candidate['rows'])
            avg=sum(r['count']*r['mean_abs_error'] for r in candidate['rows'])/n
            peak=max(r['max_abs_error'] for r in candidate['rows'])
            eligible=(avg<=limits['mean_same_input_abs_error'] and peak<=limits['max_same_input_abs_error']
                      and candidate['overflow']<=limits['max_wo_overflows']
                      and candidate['nonzero_to_zero']<=limits['max_nonzero_scale_rounded_to_zero'])
            ranged=next((v['passed'] for v in checks[branch] if v['bits']==candidate['bits']),None)
            if eligible and ranged and selected is None:
                selected=candidate['bits']
            print(' ',branch,candidate['bits'],f'mean {avg:.4g} max {peak:.4g}', 'eligible',eligible,
                  'range',ranged if ranged is not None else 'not in range shortlist')
        print('   narrowest supported by both records:',selected)

def final_short():
    bank=read('workflow/short/final.json')['cases']
    print('  First turns including the matched budget supplement:')
    for b in ['static','direct24']:
        previous=bank[b+'_kv8']
        for w in [8,10,12,16]:
            c=b+'_kv'+str(w)
            explain(c,bank[c],bank['origin'],previous if w!=8 else None)
    print('  Design choice: keep KV8 as control and KV10 for the shared improvement.')
    print('  This was a human cost/quality decision, not a rule that picks the highest score.')

def final_articles():
    # Published totals, never a new evaluation or a text-based reassessment.
    for c, row in read('articles/recorded_summary.json')['by_configuration'].items():
        print(' ',c,'choice',row['mc_right'],'/ 40; F1',row['answer_f1_percent'],
              '/ 100; recorded short labels',row['content'])

def replay(step):
    stages=read('workflow/stages.json')['plans']
    decisions=read('workflow/decisions.json')
    files=read('workflow/evidence/index.json')
    print('ARCHIVE ONLY | stored labels, no inference, no changed decision')
    cases={k:read(p['review'])['cases'] for k,p in stages.items()}
    for i in ([step] if step else range(1,29)):
        info=decisions[i-1]
        print('\nE%02d'%i,info['title'][0],'\n ',info['decision'][0])
        if i==14: wo()
        if i==27: final_short()
        elif i==28: final_articles()
        else:
            for name,p in stages.items():
                if p['step']==i:explain(name,cases[name],cases['e00'],cases[p['parent']])
        print('  Evidence:',', '.join(f['file'] for f in files[str(i)]))
