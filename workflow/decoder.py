"""Controller for the archived long-context C decoder, not a Python approximation."""
import hashlib
import subprocess
import tempfile
from datetime import datetime,timezone
from pathlib import Path

from .core import (ROOT, WORK, CONFIGS, BIND, MODEL, check, file, read, save, digest,
                   hash_obj, clean_env, executable, verify_runtime)
from .metrics import qa_f1_score,parse_quality

def score(q, text):
    if q['dataset']=='quality':
        label=parse_quality(text,q['options'])
        return {'choice':label,'score':float(label==q['gold_label'])}
    return {'score':max(qa_f1_score(text,a) for a in q['answers'])}

def invocation(c,prompt,job,budget,threads):
    cfg=read('decoder/configs/'+c+'.json')
    args=[str(executable(c)),str(file(MODEL))]
    for key,value in cfg['arguments'].items():
        args+=[key,value]
    env=clean_env(threads)
    env.update({k:v.replace('@JOB@',str(job)).replace('@PROMPT@',str(prompt))
                for k,v in cfg['environment'].items()})
    env['RUNQ_LONG_MAX_NEW_TOKENS']=str(budget)
    if c=='origin':
        env['ORIGIN_TIMES']=str(job/'steps.txt')
    else:
        env.update(RUNQ_ACCEL_THREADS=str(threads),RUNQ_ACCEL_PROFILE='1')
    return args,env

def preflight(args,env,job,q):
    # Only the header and tokenizer are read; no model forward call.
    p=subprocess.run(args,cwd=ROOT,env=dict(env,RUNQ_LONG_PREFLIGHT='1'),
                     capture_output=True,timeout=120)
    check(p.returncode==0,p.stderr.decode(errors='replace')[-700:])
    state=read(job/'progress.json')
    check(state['phase']=='preflight_passed','tokenizer preflight')
    if q:
        check(state['prompt_tokens']==q['full_input_tokens'] and
              hash_obj(state['prompt_ids'])==q['input_ids_sha256'],q['question_id']+' prompt IDs')
    return state

def frozen_prompts():
    qs=read('articles/questions.json')
    roster=read('articles/roster.json')
    check(qs.keys()==roster.keys() and all(all(qs[i].get(k)==v for k,v in r.items())
          for i,r in roster.items()),'Article selection changed. See ACCESS.md.')
    for k,q in qs.items():
        check(digest(ROOT/'articles/inputs'/f'{k}.txt')==q['prompt_sha256'],k+' prompt digest')
    return qs

def select(a):
    cfgs=CONFIGS if a.config=='all' else (a.config,)
    if a.command=='demo':
        return cfgs,{'demo':None}
    qs=frozen_prompts()
    if a.question=='all':
        return cfgs,qs
    check(a.question in qs,'Choose a roster ID, e.g. q002. q092 is not in the paired set.')
    return cfgs,{a.question:qs[a.question]}

def bench(a):
    verify_runtime()
    cfgs,questions=select(a)
    WORK.mkdir(exist_ok=True)
    if a.command=='preflight':
        done=0
        with tempfile.TemporaryDirectory(dir=WORK) as temp:
            for k,q in questions.items():
                for c in cfgs:
                    job=Path(temp)
                    prompt=ROOT/'articles/inputs'/f'{k}.txt'
                    args,env=invocation(c,prompt,job,q['max_new_tokens'],a.threads)
                    preflight(args,env,job,q)
                    done+=1
                if done%50==0 or len(questions)==1:
                    print(k,q['full_input_tokens'],'tokens;',done,'matched',flush=True)
        print('Input ID checks:',done,'(tokenization only)')
        return
    if len(questions)>1:
        check(a.confirm_batch,'Batch inference may take days. Review the plan, then use --confirm-batch.')
    jobs=WORK/'runs'/a.name
    refs={(r['question_id'],r['config_id']):r for r in read('articles/outcomes.json')}
    for k,q in questions.items():
        for c in cfgs:
            parent=jobs/k/c
            parent.mkdir(parents=True,exist_ok=True)
            budget=q['max_new_tokens'] if q else a.tokens
            if q:
                prompt=ROOT/'articles/inputs'/f'{k}.txt'
            else:
                prompt=parent/'prompt.txt'
                text=a.prompt
                check(0<len(text.encode())<8192 and '\x00' not in text,'demo expects a short UTF-8 prompt')
                if not prompt.exists():
                    prompt.write_text(text,encoding='utf8')
                check(prompt.read_text()==text,'new prompt: choose a new --name')
            exe=executable(c)
            stamp=hash_obj({'binding':BIND,'compiler_build':read(exe.with_suffix('.json')),
                           'prompt':digest(prompt),'config':c,'budget':budget,'threads':a.threads})
            marker=parent/'complete.json'
            if marker.exists():
                status=read(marker)
                check(status['binding']==stamp,'settings changed; choose a new --name')
                check(all(digest(parent/status['attempt']/f)==h for f,h in status['files'].items()),
                      'result changed; use a new --name')
                print('Verified saved run:',k,c,flush=True)
                continue
            # A stopped attempt is retained, never appended to or counted as complete.
            job=parent/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
            job.mkdir()
            args,env=invocation(c,prompt,job,budget,a.threads)
            check(Path(args[0])==exe,c)
            tokenized=preflight(args,env,job,q)
            save(job/'invocation.json',dict(argv=args,environment=env,binding=stamp))
            print(k,c,tokenized['prompt_tokens'],'input tokens, budget',budget,'->',job.relative_to(ROOT),flush=True)
            with (job/'stdout.txt').open('xb') as out,(job/'stderr.txt').open('xb') as err:
                ret=subprocess.run(args,cwd=ROOT,env=env,stdout=out,stderr=err)
            check(ret.returncode==0,f'Exit {ret.returncode}; check {job}/stderr.txt')
            state=read(job/'progress.json')
            check(state['phase']=='finished' and state['prompt_ids']==tokenized['prompt_ids'] and
                  state['prompt_tokens_processed']==state['prompt_tokens'] and
                  state['generated_tokens']==len(state['generated_ids']) and
                  state['forward_calls']==state['prompt_tokens']+state['generated_tokens']-1,
                  f'Incomplete token accounting: {job}')
            raw=(job/'stdout.txt').read_bytes()
            txt=raw.decode(errors='replace')
            result=dict(binding=stamp,attempt=job.name,stop=state['stop_reason'],
                        generated_ids=state['generated_ids'],files={p.name:digest(p) for p in job.glob('*') if p.is_file()})
            if q:
                check(state['stop_reason'] in ('end_of_turn','end_of_text') and txt.strip(),
                      'No natural completion. Keep this attempt separate: '+str(job))
                result.update(score(q,txt),same_text=hashlib.sha256(txt.encode()).hexdigest()==refs[k,c]['raw_sha256'],
                              review='unreviewed; do not inherit stored judgments')
            else:
                print(txt)
            tmp=job/'result.json'
            save(tmp,result)
            tmp.rename(marker)
            print(k,c,result['stop'],len(state['generated_ids']),'tokens',
                  'same text: '+str(result['same_text']) if q else '(bounded demonstration)',flush=True)
