"""Only files under work/ are outputs. Bind every run to local data, never to cwd."""
import hashlib
from functools import lru_cache
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work'
CONFIGS = ('origin', 'static_kv8', 'static_kv10', 'direct24_kv8', 'direct24_kv10')
MODEL = 'model/llama3_2_3b_instruct_q8.bin'
BIND = json.loads((ROOT/'decoder/bindings.json').read_bytes())

def check(ok, why):
    if not ok:
        raise ValueError(str(why))

def file(name):
    if name==MODEL and 'RUNQ_CHECKPOINT' in os.environ:
        return Path(os.environ['RUNQ_CHECKPOINT']).resolve()
    return ROOT/name

def read(p):
    return json.loads(file(p).read_bytes())

def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')

def digest(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        while block:=f.read(2**20):
            h.update(block)
        return h.hexdigest()

def hash_obj(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def verify_table(table):
    for name,expected in table.items():
        path=file(name)
        check(path.is_file(),f'Missing: {name}. See ACCESS.md and prepare.py for authorized assets.')
        check(digest(path)==expected,'SHA-256 mismatch: '+name)

def verify_runtime(model=True):
    files={**BIND['sha256'],**BIND['source_sha256']}
    if not model:
        files.pop(MODEL)
    files.update({'decoder/configs/'+c+'.json':BIND['config_sha256'][c] for c in CONFIGS})
    verify_table(files)
    print('Verified',len(files),'runtime inputs'+(' including checkpoint.' if model else ' (excluding checkpoint).'),flush=True)

def require_host():
    check(sys.platform=='darwin' and platform.machine()=='arm64',
          'RunQ C requires native arm64 macOS on Apple Silicon (not x86 or Rosetta). '
          'The handbook and saved records do not require this hardware.')

@lru_cache(maxsize=1)
def cc():
    require_host()
    is_mac=sys.platform=='darwin'
    compiler=os.getenv('CC')
    if is_mac and not compiler:
        # Ask Homebrew for its own prefix. A stock Apple compiler is also valid.
        if shutil.which('brew'):
            prefix=subprocess.run(['brew','--prefix','llvm'],capture_output=True,text=True)
            clang=Path(prefix.stdout.strip())/'bin/clang'
            if prefix.returncode==0 and prefix.stdout.strip() and clang.is_file():
                compiler=str(clang)
    compiler=compiler or 'cc'
    compiler=shutil.which(compiler)
    check(compiler,'C compiler not found; see docs/index.html.')
    flags=['-std=c11','-O3']
    if is_mac and 'opt/llvm' in compiler and shutil.which('xcrun'):
        ld=subprocess.run(['xcrun','--find','ld'],capture_output=True,text=True)
        if ld.returncode==0 and ld.stdout.strip():
            flags+=['--ld-path='+ld.stdout.strip()]
    prefix=os.getenv('PCRE_PREFIX','')
    tool=None if prefix else shutil.which('pcre-config')
    if tool:
        libs=shlex.split(subprocess.check_output([tool,'--cflags','--libs'],text=True))
    else:
        libs=([f'-I{prefix}/include',f'-L{prefix}/lib'] if prefix else [])+['-lpcre']
    return [compiler,*flags], [*libs,'-lm']

def compile_c(src, tag, accelerated=False, origin=False, extra=(), inputs=None):
    out=WORK/'bin'/tag
    out.parent.mkdir(parents=True,exist_ok=True)
    compiler,libraries=cc()
    flags=[*compiler,*extra]
    libs=list(libraries)
    if accelerated:
        flags+=['-pthread','-mcpu=native','-DRUNQ_ACCEL_NEON_DOT32=1']
    if origin and os.getenv('RUNQ_SERIAL')!='1':
        if 'opt/llvm' in flags[0]:
            flags+=['-fopenmp']
            if sys.platform=='darwin':
                flags+=['-Wl,-rpath,'+str(Path(flags[0]).parents[1]/'lib')]
    cmd=[*flags,str(src),'-o',str(out),*libs]
    print('Building',tag,flush=True)
    subprocess.run(cmd,check=True)
    info={'argv':cmd,'toolchain':toolchain(),'compiler':subprocess.check_output([flags[0],'--version'],text=True),
          'host':platform.platform(),'sha256':digest(out),'inputs':inputs}
    out.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    return out

@lru_cache(maxsize=1)
def toolchain():
    compiler,libs=cc()
    return [*compiler,*libs,os.getenv('RUNQ_SERIAL','0'),platform.machine()]

@lru_cache(maxsize=len(CONFIGS))
def executable(config):
    """Compile this edition only. A sibling edition never supplies a local header."""
    check(config in CONFIGS,'unknown configuration')
    exe=WORK/'bin'/config
    inputs={k:v for k,v in BIND['source_sha256'].items()
            if k.startswith('decoder/src/'+config+'/')}
    verify_table(inputs)
    if exe.is_file() and exe.with_suffix('.json').exists():
        record=read(exe.with_suffix('.json'))
        if (record['inputs']==inputs and record['sha256']==digest(exe)
            and record['host']==platform.platform() and record.get('toolchain')==toolchain()):
            return exe
    return compile_c(ROOT/'decoder/src'/config/'source.c',config,config!='origin',config=='origin',
                     ['-DRUNQ_MAX_SEQ_LEN=8192'],inputs)

def clean_env(threads):
    check(1<=threads<=64,'--threads must be within 1..64')
    return {'PATH':os.environ.get('PATH','/usr/bin:/bin'),'LC_ALL':'C',
            'OMP_NUM_THREADS':str(threads),'OMP_DYNAMIC':'FALSE'}
