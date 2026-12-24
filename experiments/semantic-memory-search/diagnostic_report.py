"""Print generation scores and per-layer/head diagnostic means (standard library)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def report(path):
    print(f'\n{path}')
    payload = json.loads((path/'summary.json' if path.is_dir() else path).read_text())
    summary = payload.get('summary', payload)
    for key, value in summary.items():
        print(f'{key}: {value["correct"]}/{value["examples"]} '
              f'EM={value["exact_match"]:.4f} invalid={value["invalid"]}')
    for a, b in [('memory', 'shuffled'), ('oracle', 'oracle_shuffled')]:
        if a+'/all' in summary and b+'/all' in summary:
            gap = summary[a+'/all']['exact_match']-summary[b+'/all']['exact_match']
            print(f'{a} minus {b}: {gap:+.4f}')
    if path.is_dir():
        filename = path/'diagnostics.jsonl'
        if not filename.exists():
            return
        with filename.open() as stream:
            measurements = aggregate(json.loads(line) for line in stream)
    else:
        measurements = aggregate(payload.get('diagnostics', []))
    if measurements:
        print('Teacher-forced measurements; each query contributes equally per head.')
        for key, values in sorted(measurements.items()):
            print(key, ' '.join(f'{name}={mean(items):.5f}' for name, items in values.items()))


def aggregate(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for reader in row['readers']:
            for head, mass in enumerate(reader['gold_mass']):
                g = groups[(row['condition'], reader['layer'], head)]
                g['gold_prompt'].append(mass[0])
                g['gold_answer_positions'].append(mean(mass))
                g['chance'].append(row['chance_mass'])
                g['top1'].append(mean(int(i == row['target_record']) for i in reader['top_record'][head]))
                g['gate'].append(reader['gate'])
                g['update_ratio'].append(mean(reader['update_to_residual']))
    return groups


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    for path in parser.parse_args().paths:
        report(path)
