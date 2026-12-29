#!/usr/bin/env python3
"""Install separately authorized files. No model import, inference, or remote writes."""
import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import tempfile
import urllib.request
import zipfile
from contextlib import contextmanager, ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = json.loads((ROOT/'assets/required.json').read_bytes())
ROSTER = json.loads((ROOT/'articles/roster.json').read_bytes())
BLOCK = 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(BLOCK), b''):
            h.update(chunk)
    return h.hexdigest()


def target(relative):
    p = ROOT/relative
    require(ROOT in p.resolve().parents and not p.is_symlink(), 'Unsafe destination: '+relative)
    return p


def save_stream(relative, src, size, expected):
    """Bounded, no-overwrite installation. Nothing is extracted by name from a ZIP."""
    path = target(relative)
    if path.exists():
        require(path.stat().st_size == size and digest(path) == expected,
                'Different file already exists: '+relative)
        print('Already present:', relative)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.local-') as scratch:
        temp = Path(scratch)/'new'
        h = hashlib.sha256()
        n = 0
        with temp.open('xb') as out:
            while True:
                data = src.read(BLOCK)
                if not data:
                    break
                n += len(data)
                require(n <= size, 'Unexpected file size: '+relative)
                h.update(data)
                out.write(data)
        require(n == size and h.hexdigest() == expected, 'Unexpected bytes: '+relative)
        os.link(temp, path)
    print('Installed:', relative)


@contextmanager
def authorized(source):
    """Accept a root directory or an existing handover ZIP with one common prefix."""
    if source.is_dir():
        yield lambda name: (source/name).open('rb')
    else:
        with zipfile.ZipFile(source) as z:
            key = next(iter(REQUIRED))
            parts = [s[:-len(key)] for s in z.namelist() if s == key or s.endswith('/'+key)]
            require(len(parts) == 1, 'Expected a single copy of the project checkpoint in this ZIP.')
            yield lambda name: z.open(parts[0]+name, 'r')


def import_assets(open_file):
    for name, info in REQUIRED.items():
        with open_file(name) as src:
            save_stream(name, src, info['bytes'], info['sha256'])


class Parts:
    """Read consecutive ZIP members as one stream; a part boundary is not EOF."""
    def __init__(self, streams):
        self.pending = iter(streams)
        self.current = next(self.pending, None)

    def read(self, size):
        while self.current:
            block = self.current.read(size)
            if block:
                return block
            self.current = next(self.pending, None)
        return b''


def release_archive(archive, directory, base):
    name = archive['name']
    require(re.fullmatch(r'[\w.-]+\.zip', name), 'Invalid archive name')
    path = directory/name
    if base:
        print('Downloading:', name, flush=True)
        with urllib.request.urlopen(base+name, timeout=120) as response, path.open('xb') as dst:
            require(response.geturl().startswith('https://'), 'HTTPS required.')
            n = 0
            for block in iter(lambda: response.read(BLOCK), b''):
                n += len(block)
                require(n <= archive['bytes'], 'Unexpected archive size: '+name)
                dst.write(block)
                if n % (128*BLOCK) == 0:
                    print(f'  {n/2**20:.0f} / {archive["bytes"]/2**20:.0f} MiB', flush=True)
    require(path.stat().st_size == archive['bytes'] and digest(path) == archive['sha256'],
            'Archive verification failed: '+name+'; download a fresh copy.')
    return path


def install_release(folder):
    """Pin the download to this source revision. Never expand arbitrary ZIP entries."""
    manifest = json.loads((ROOT/'assets/release.json').read_bytes())
    base = manifest['base_url']
    require(base == 'https://github.com/weilai2025-lai/RunQ/releases/download/v1.0.0/',
            'Unexpected download endpoint.')
    model = 'model/llama3_2_3b_instruct_q8.bin'
    missing = []
    for name, info in REQUIRED.items():
        path = target(name)
        if path.exists():
            require(path.stat().st_size == info['bytes'] and digest(path) == info['sha256'],
                    'Different file already exists: '+name)
            print('Already present:', name)
        else:
            missing.append(name)
    if not missing:
        return
    with ExitStack() as stack:
        if folder is None:
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory(
                dir=ROOT, prefix='.local-release-')))
        else:
            directory = folder.expanduser().resolve()
            base = None
        parts = {name: [name] if name != model else [name+'.part1', name+'.part2']
                 for name in missing}
        needed = {item for names in parts.values() for item in names}
        sources = {}
        for archive in manifest['archives']:
            wanted = needed.intersection(archive['members'])
            if not wanted:
                continue
            path = release_archive(archive, directory, base)
            bundle = stack.enter_context(zipfile.ZipFile(path))
            for member in wanted:
                require(bundle.namelist().count(member) == 1 and member not in sources,
                        'Missing or duplicate member: '+member)
                sources[member] = bundle
        require(needed == sources.keys(), 'Incomplete release manifest.')
        for name in missing:
            with ExitStack() as opened:
                stream = Parts(opened.enter_context(sources[m].open(m)) for m in parts[name])
                save_stream(name, stream, REQUIRED[name]['bytes'], REQUIRED[name]['sha256'])


def import_hub(a):
    require(re.fullmatch(r'[0-9a-f]{40}', a.revision), 'Specify the full authorized commit ID.')
    require(re.fullmatch(r'[\w.-]+/[\w.-]+', a.repo), 'Expected an owner/name model repository.')
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ValueError('Install huggingface_hub and authenticate separately. See ACCESS.md.') from e

    def fetch(name):
        path = hf_hub_download(repo_id=a.repo, filename=name, revision=a.revision,
                                repo_type='model', token=True)
        return Path(path).open('rb')
    import_assets(fetch)


def prompt_for(entry, text):
    if entry['dataset'] == 'quality':
        choices = '\n'.join(f'{i}. {s}' for i, s in enumerate(entry['options'], 1))
        return ('Read the article and answer the multiple-choice question using the article. '
                'Respond with only the number of the best option: 1, 2, 3, or 4.\n\n'
                f"Article:\n{text}\n\nQuestion: {entry['question']}\n\nOptions:\n{choices}\n\nAnswer:")
    return ('Read the following text and answer briefly.\n\n'+text+
            '\n\nNow, answer the following question based on the above text, only give me the answer '
            'and do not output any other words.\n\nQuestion: '+entry['question']+'\nAnswer:')


def extract_official(quality, longbench):
    lookup = {(r['dataset'], r['official_id']): k for k, r in ROSTER.items()}
    records = {}
    prompts = {}

    def keep(dataset, uid, context, question, options, gold, answers):
        k = lookup.get((dataset, uid))
        if not k:
            return
        require(k not in records, 'Ambiguous article: '+k)
        require(hashlib.sha256(context.encode()).hexdigest() == ROSTER[k]['context_sha256'],
                'Different article edition for '+k)
        row = dict(ROSTER[k], question=question, options=options, gold_label=gold, answers=answers)
        records[k] = row
        prompts[k] = prompt_for(row, context).encode()

    with quality.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                article = json.loads(line)
                for j, q in enumerate(article['questions']):
                    uid = q.get('question_unique_id', f"{article['set_unique_id']}-{j}")
                    keep('quality', uid, article['article'], q['question'], q['options'],
                         int(q['gold_label']), [])
    with longbench.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                keep('multifieldqa_en', q['_id'], q['context'], q['input'], [], None, q['answers'])
    return records, prompts


def install_articles(records, prompts):
    require(records.keys() == prompts.keys() == ROSTER.keys(),
            'Required article or question missing. Use QuALITY dev and LongBench v1, not v2.')
    result = {}
    for k, r in ROSTER.items():
        require(all(records[k].get(field) == value for field, value in r.items()), 'Roster mismatch: '+k)
        require(hashlib.sha256(prompts[k]).hexdigest() == r['prompt_sha256'],
                'Prompt mismatch: '+k+'. Do not trim spaces or change the template.')
        row = records[k]
        if r['dataset'] == 'quality':
            require(len(row['options']) == 4 and row['gold_label'] in [1,2,3,4], 'Bad label: '+k)
            result[k] = dict(r, options=row['options'], gold_label=row['gold_label'])
        else:
            require(isinstance(row['answers'], list) and row['answers'], 'No answers: '+k)
            result[k] = dict(r, answers=row['answers'])
    from io import BytesIO
    for k, data in prompts.items():
        save_stream('articles/inputs/'+k+'.txt', BytesIO(data), len(data), ROSTER[k]['prompt_sha256'])
    data = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2).encode()
    save_stream('articles/questions.json', BytesIO(data), len(data), hashlib.sha256(data).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    release = sub.add_parser('release', help='install the seven RunQ Q8 files from GitHub Releases')
    release.add_argument('--accept-llama-license', required=True, action='store_true',
                         help='confirm review and acceptance of the Llama 3.2 license and use policy in notices/')
    release.add_argument('--from-dir', type=Path, help='offline: use the original ZIPs in this directory')
    local = sub.add_parser('local', help='use the authorized folder or ZIP; only copy listed assets')
    local.add_argument('source', type=Path)
    local.add_argument('--articles', action='store_true', help='also import prompts and keys from a complete private kit')
    hf = sub.add_parser('hub', help='fetch only the seven pinned assets of an authorized release')
    hf.add_argument('--repo', required=True)
    hf.add_argument('--revision', required=True)
    data = sub.add_parser('articles', help='construct prompts from authorized, unmodified JSONL files')
    data.add_argument('--quality', type=Path, required=True)
    data.add_argument('--longbench', type=Path, required=True)
    a = ap.parse_args()
    if a.action == 'release':
        install_release(a.from_dir)
    elif a.action == 'hub':
        import_hub(a)
    elif a.action == 'articles':
        install_articles(*extract_official(a.quality, a.longbench))
    else:
        with authorized(a.source.expanduser()) as src:
            import_assets(src)
            if a.articles:
                with src('articles/questions.json') as h:
                    metadata = json.loads(h.read(4*BLOCK))
                inputs = {}
                for k in ROSTER:
                    with src(f'articles/inputs/{k}.txt') as h:
                        inputs[k] = h.read(BLOCK)
                install_articles(metadata, inputs)
    print('Prepared local inputs only. No inference was started.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, http.client.HTTPException) as exc:
        sys.exit('Stopped: '+str(exc))
