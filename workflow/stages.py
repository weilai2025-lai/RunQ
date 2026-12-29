"""New C runs against selected historical parameters. Never re-label a new answer."""
import argparse
import hashlib
import os
import platform
import re
import subprocess
from datetime import datetime,timezone
from .core import (ROOT, WORK, MODEL, BIND, file, read, save, check, digest, hash_obj,
                   compile_c, clean_env, verify_runtime, verify_table, toolchain)

def build(tag, kernel):
    out=WORK/'bin'/tag
    inputs=kernel['files']
    verify_table(inputs)
    if out.is_file() and out.with_suffix('.json').is_file():
        info=read(out.with_suffix('.json'))
        if (info['inputs']==inputs and info['host']==platform.platform()
            and info.get('toolchain')==toolchain() and info['sha256']==digest(out)):
            return out
    return compile_c(ROOT/kernel['source'],tag,extra=['-DRUNQ_MAX_SEQ_LEN=4096'],inputs=inputs)

def clean_response(stdout,prompt):
    # Frozen development code extracted text up to a printed turn boundary.
    text=stdout.strip()
    if prompt in text:
        text=text.split(prompt,1)[-1].strip()
    if text.startswith('Assistant:'):
        text=text[len('Assistant:'):].strip()
    for marker in ['\nUser:','\nQuestion:','<|eot_id|>','<|end_of_text|>']:
        text=text.split(marker,1)[0].strip()
    return text

def saved_cases(plan):
    return read(plan['review'])['cases']

def width_plan(code):
    if code=='origin':
        return 'e00','extend_origin'
    branch,bits=code.split('_kv')
    if bits=='8':
        return 'e26_'+branch,'extend_'+branch+'-26'
    return 'e27_'+code,'extend_'+branch+'-27'

def execute(a,reg,code,plan,tag,exe,prompt,i,ref,extended=False,numeric=False):
    name=code+('_extended' if extended else '')
    run=WORK/'stages'/a.name/a.bank/name/f'{i:02}'
    run.mkdir(parents=True,exist_ok=True)
    opts=dict(plan['args'])
    opts['-i']=prompt
    if extended:
        opts['-n']=str(ref['prompt_tokens']-1+ref['max_new'])
    if numeric:
        opts.update({'-m':'kvprofile','-n':'4096'})
        for k in ['-t','-p','-s','-y']:
            opts.pop(k,None)
    args=[str(exe),str(file(MODEL))]
    for k,v in opts.items():
        args.extend([k,v])
    signature=hash_obj([BIND['sha256'],reg['extra_assets'],read(exe.with_suffix('.json')),plan,opts,
                        a.threads,ref.get('text_sha256'),numeric,extended])
    marker=run/'complete.json'
    if marker.exists():
        done=read(marker)
        check(done['binding']==signature and
              all(digest(run/done['attempt']/k)==v for k,v in done['files'].items()),
              f'Changed settings or results: {run}. Choose a different --name.')
        print('Checked',name,i,done.get('same_text',done.get('logits_hash')),flush=True)
        return done
    job=run/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    job.mkdir()
    env=clean_env(a.threads)
    env.update({k:v.replace('@JOB@',str(job)) for k,v in plan['env'].items()})
    env.update(VECLIB_MAXIMUM_THREADS='1')
    if numeric:
        env.update(plan.get('numeric_env',{}))
        for key in plan.get('probes',[]):
            env.setdefault(key,str(job/(key+'.json')))
    save(job/'invocation.json',dict(argv=args,env=env,binding=signature))
    with (job/'out.txt').open('xb') as out,(job/'err.txt').open('xb') as err:
        child=subprocess.run(args,input=b'\n',stdout=out,stderr=err,env=env,cwd=ROOT)
    check(child.returncode==0,f'Exit {child.returncode} in {job}; inspect err.txt')
    stdout=(job/'out.txt').read_text(errors='replace')
    result={'binding':signature,'attempt':job.name,'index':i,'kernel':tag,
            'files':{p.name:digest(p) for p in job.iterdir() if p.is_file()}}
    if numeric:
        m=re.search(r'KVPROFILE tokens=(\d+) processed=(\d+) logits_hash=(\d+)',stdout)
        check(m and int(m[1])==int(m[2])>0,(name,'partial input',stdout[-160:]))
        result.update(tokens=int(m[1]),logits_hash=m[3])
    else:
        if extended:
            seq=re.findall(r'^BUDGET_TOKEN (\d+) (\d+) (-?\d+)',(job/'err.txt').read_text(),re.M)
            check(seq and int(seq[-1][1]) in (128009,128001) and len(seq)<=ref['max_new'],'no natural stop')
            check(stdout.startswith('Assistant: ') and stdout.endswith('\n'),'unexpected output framing')
            answer=stdout[len('Assistant: '):-1]
        else:
            answer=clean_response(stdout,prompt)
        result.update(response=answer,same_text=answer==ref['text'],
                      review='New run. No inherited human rating.')
    save(job/'result.json',result)
    (job/'result.json').rename(marker)
    print(name,i,('logits '+result['logits_hash'] if numeric else 'matches saved text: '+str(result['same_text'])),flush=True)
    return result

def run(a):
    reg=read('workflow/stages.json')
    numeric=a.bank!='short'
    if a.step==28:
        check(not numeric,'E28 uses the article set. Use articles --question q002.')
    if not a.build_only and (a.step is None or a.case=='all'):
        check(a.confirm_batch,'Multi-stage or multi-prompt run: add --confirm-batch after reviewing the manual.')
    verify_runtime()
    verify_table(reg['extra_assets'])
    questions=read('workflow/short/prompts.json') if not numeric else read('workflow/short/numerical.json')[a.bank]
    if a.step==28 and a.case!='all':
        check(1<=int(a.case)<=101 and int(a.case)!=92,'Select a paired article ID.')
    elif a.case!='all':
        check(1<=int(a.case)<=len(questions),'case outside bank')
    indices=range(1,len(questions)+1) if a.case=='all' else [int(a.case)]
    plans=reg['plans']
    selected={key:v for key,v in plans.items() if (a.step is None and v['step']<=a.through) or v['step']==a.step}
    def run_one(key,plan,tag,refs,extended=False):
        exe=build(tag,reg['kernels'][tag])
        if a.build_only:
            return
        for i in indices:
            if extended and i not in reg['extended_questions']:
                continue
            prompt=questions[i-1]['text' if numeric else 'en']
            ref=refs[i-1] if not numeric else {}
            execute(a,reg,key,plan,tag,exe,prompt,i,ref,extended,numeric)
    for key,plan in selected.items():
        tag=plan['numeric_kernel'] if numeric else plan['kernel']
        run_one(key,plan,tag,saved_cases(plan))
    if (a.step==27 or (a.step is None and a.through>=27)) and not numeric:
        for c,refs in read('workflow/short/final.json')['cases'].items():
            key,tag=width_plan(c)
            if a.step==27 and (key=='e00' or key.startswith('e26_')):
                run_one(key,plans[key],plans[key]['kernel'],saved_cases(plans[key]))
            run_one(c,plans[key],tag,refs,True)
    if (a.step==28 or (a.step is None and a.through>=28)) and not numeric:
        if a.build_only:
            from .core import CONFIGS, executable
            for config in CONFIGS:
                executable(config)
        else:
            from .decoder import bench
            q='all' if a.case=='all' else f'q{int(a.case):03}'
            bench(argparse.Namespace(command='articles',config='all',question=q,threads=a.threads,
                                     name=a.name,confirm_batch=a.confirm_batch))
