#!/usr/bin/env python3
"""Create a safe descriptive CSV summary from existing Step19 run_result.json files.

This does not train/evaluate or open any original test data. For one-regime replays,
comparisons with the absent 'uniform' baseline are left blank (never fabricated).
"""
import argparse
import csv
import json
from pathlib import Path


def summarize(root: Path, output: Path):
    rows = []
    for p in sorted(root.glob('*/seed_*/*/run_result.json')):
        record = json.loads(p.read_text(encoding='utf-8'))
        lang = p.parents[2].name
        seed = int(p.parents[1].name.removeprefix('seed_'))
        method = p.parent.name
        score = record.get('dev_macro_f1')
        if score is None:
            score = record.get('best_dev_macro_f1')
        rows.append({'language': lang, 'seed': seed, 'regime': method,
                     'dev_macro_f1': score, 'minus_uniform': ''})
    if not rows:
        raise SystemExit('No development run_result.json files found; no output written')
    lookup = {(x['language'], x['seed'], x['regime']): x for x in rows}
    for row in rows:
        baseline = lookup.get((row['language'], row['seed'], 'uniform'))
        if baseline is not None and row['dev_macro_f1'] is not None and baseline['dev_macro_f1'] is not None:
            row['minus_uniform'] = float(row['dev_macro_f1']) - float(baseline['dev_macro_f1'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['language', 'seed', 'regime', 'dev_macro_f1', 'minus_uniform'])
        writer.writeheader(); writer.writerows(rows)
    print('Existing development run summaries:', len(rows), '->', output)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    summarize(a.run_root, a.out)
