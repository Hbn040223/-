"""Summarize paired latency and native platform results without saving any image identifiers."""
import argparse
import json
from pathlib import Path

import numpy as np


def statistics(values):
    a = np.asarray(values)
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.percentile(a,95)),
                worst=float(a.max()), over100=int(np.sum(a>100)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('diagnosis', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    pairs = [json.loads(s) for s in args.pairs.read_text().splitlines()]
    platform = json.loads((args.input/'pred/inference.json').read_bytes())
    rows = platform['images']
    predicted = json.loads((args.input/'pred/pred.json').read_bytes())
    diagnosis = json.loads(args.diagnosis.read_bytes())
    if len(rows) != 1760 or len(pairs) != len(rows) or len(predicted) != len(rows):
        raise ValueError('Incomplete run')
    if not platform['state_unchanged'] or (args.output/'reasoning.log').read_text().splitlines()[-1] != 'reasoning close success':
        raise ValueError('Failed platform check')
    for i, row in enumerate(rows):
        if row['image'] != f'{i:04d}.png':
            raise ValueError('Image order changed')
        json.loads((args.output/f'{i:04d}.json').read_bytes())
        if not (args.input/'pred'/predicted['test/'+row['image']]['anomaly_map']).is_file():
            raise ValueError('Missing map')

    def group(indices):
        result = dict(n=len(indices))
        for mode in ('triton','pipeline'):
            result[mode] = statistics([pairs[i][mode] for i in indices])
        result['platform'] = statistics([rows[i]['milliseconds'] for i in indices])
        result['decode'] = statistics([rows[i]['decode_ms'] for i in indices])
        result['max_heat_delta'] = max(pairs[i]['heat'] for i in indices)
        result['max_score_delta'] = max(pairs[i]['score'] for i in indices)
        result['changed_contours'] = sum(not pairs[i]['contours'] for i in indices)
        return result

    summary = group(range(len(rows)))
    summary.update(diagnosis['macro'])
    summary['peak_cuda_allocated_mb'] = max(row['cuda_peak_allocated_mb'] for row in rows)
    summary['products'] = {}
    for cat, metrics in diagnosis['products'].items():
        data = group([i for i,p in enumerate(pairs) if p['category']==cat])
        summary['products'][cat] = {**data, **metrics}
    if sum(p['n'] for p in summary['products'].values()) != len(rows):
        raise ValueError('Category mismatch')
    args.report.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print({key:value for key,value in summary.items() if key!='products'})


if __name__ == '__main__':
    main()
