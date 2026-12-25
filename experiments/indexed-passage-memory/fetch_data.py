"""Download pinned QuAIL source files. Existing files are never overwritten."""
import argparse
from pathlib import Path
import urllib.request
REVISION = 'e2b0705a2099f44b60fad0bad5a947913b181bbd'
BASE = f'https://raw.githubusercontent.com/text-machine-lab/quail/{REVISION}/'
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ('train.jsonl', 'dev.jsonl', 'LICENSE.md'):
        dest = args.output/name
        if dest.exists():
            print(f'Kept {dest}')
            continue
        url = BASE + (name if name == 'LICENSE.md' else 'quail_v1.3/json/'+name)
        with urllib.request.urlopen(url, timeout=90) as response:
            payload = response.read()
        with dest.open('xb') as stream:
            stream.write(payload)
        print(dest, len(payload))
