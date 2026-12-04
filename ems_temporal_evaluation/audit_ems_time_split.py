import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def require(condition, message):
    if not condition:
        raise SystemExit(message)


parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('pairs', type=Path)
parser.add_argument('--freeze', type=Path, help='New directory for frozen audit files')
args = parser.parse_args()
val_start = pd.Timestamp('2023-01-01')
test_start = pd.Timestamp('2024-01-01')
dates = ['prev_survey_date', 'survey_date']
ids = ['prev_survey_id', 'survey_id']
keys = ['r_q_name', *dates, 'prev_survey_type', 'survey_type',
        'delta_va_p0', 'delta_days', 'coverage', 'prev_coverage']

meta = pd.read_csv(args.data / 'meta.csv', encoding='utf-8-sig', parse_dates=dates)
pairs = pd.read_csv(args.pairs, encoding='utf-8-sig', parse_dates=dates,
                    dtype={column: 'string' for column in ids})
lengths = np.load(args.data / 'L_seq.npy', allow_pickle=False)
rates = np.load(args.data / 'y_raw.npy', allow_pickle=False)
require(len(meta) == len(pairs) == len(lengths) == len(rates) == 5957,
        'Unexpected archive size. Check the 90-day input and pair table versions.')
require(np.array_equal(meta['idx'].to_numpy(), np.arange(len(meta))),
        'Metadata idx does not match array rows.')
require(np.array_equal(meta['seq_len_actual'].to_numpy(), lengths),
        'Metadata sequence lengths do not match L_seq.npy.')

rows = meta.merge(pairs[keys + ids], on=keys, how='left', validate='one_to_one',
                  indicator=True)
require(rows['_merge'].eq('both').all(), 'Missing pair-table rows.')
for column in ids:
    rows[column] = rows[column].str.strip()
    require(rows[column].fillna('').ne('').all(), f'Missing event ID in {column}.')
rows['rate'] = rates[rows['idx'].to_numpy()]

# Each ID identifies a survey across all spatial units and in either endpoint role.
events = pd.concat([rows[[event, day]].set_axis(['event', 'date'], axis=1)
                    for event, day in zip(ids, dates)], ignore_index=True)
require(events['date'].notna().all(), 'Missing survey date.')
require(events.groupby('event')['date'].nunique().le(1).all(),
        'A survey ID maps to multiple dates. Check ID identity before freezing.')

valid = rows.loc[lengths[rows['idx'].to_numpy()] > 0].copy()
require(len(valid) == 5920, 'Unexpected number of nonempty windows.')
start, end = valid[dates[0]], valid[dates[1]]
require((end > start).all() and ((end - start).dt.days == valid['delta_days']).all(),
        'Invalid survey interval or delta_days.')
require(np.allclose(valid['rate'], valid['delta_va_p0'] / valid['delta_days'],
                    rtol=1e-6, atol=1e-8), 'y_raw does not match rate from metadata.')

groups = {
    'train': valid.loc[end < val_start],
    'val': valid.loc[(start >= val_start) & (end < test_start)],
    'test': valid.loc[start >= test_start],
}
indices = {name: sorted(group['idx'].astype(int).tolist()) for name, group in groups.items()}
require(all(indices.values()), 'A time partition is empty.')
survey_sets = {name: set(group[ids[0]]) | set(group[ids[1]])
               for name, group in groups.items()}
date_sets = {name: set(group[dates[0]]) | set(group[dates[1]])
             for name, group in groups.items()}
for left, right in combinations(groups, 2):
    overlap = survey_sets[left] & survey_sets[right]
    same_day = date_sets[left] & date_sets[right]
    require(not (set(indices[left]) & set(indices[right])), 'Shared row indices.')
    print(f'{left}/{right}: shared survey IDs={len(overlap)}, shared dates={len(same_day)}')
    require(not overlap and not same_day, f'Survey overlap: {sorted(overlap)[:10]}')

used = set().union(*map(set, indices.values()))
crossing = valid.loc[~valid['idx'].isin(used)]
train_units = set(groups['train']['r_q_name'])
rate_p99 = groups['train']['rate'].quantile(.99)
volume_p99 = groups['train']['delta_va_p0'].quantile(.99)
print(f'Train P99: rate={rate_p99:.2f} yd^3/day, volume={volume_p99:.2f} yd^3')
summary = []
for name, group in groups.items():
    rate = group['rate']
    volume = group['delta_va_p0']
    unseen = sorted(set(group['r_q_name']) - train_units)
    require(not unseen, f'Units absent from training in {name}: {unseen}')
    summary.append({
        'split': name, 'n': len(group), 'zeros': int(rate.eq(0).sum()),
        'zero_pct': 100 * rate.eq(0).mean(), 'units': group['r_q_name'].nunique(),
        'first_endpoint': group[dates[0]].min().date(),
        'last_endpoint': group[dates[1]].max().date(),
        'rate_p95': rate.quantile(.95), 'rate_p99': rate.quantile(.99),
        'rate_max': rate.max(), 'rate_ge_train_p99': int(rate.ge(rate_p99).sum()),
        'volume_p99': volume.quantile(.99), 'volume_max': volume.max(),
        'volume_ge_train_p99': int(volume.ge(volume_p99).sum()),
    })
report = pd.DataFrame(summary)
print(report.to_string(index=False, float_format=lambda value: f'{value:.2f}'))
print(f'Empty windows={len(rows) - len(valid)}; boundary-crossing pairs={len(crossing)}')

if args.freeze:
    args.freeze.mkdir(parents=True, exist_ok=False)
    manifest = {
        'validation_start': str(val_start.date()), 'test_start': str(test_start.date()),
        'train_rate_p99_yd3_per_day': float(rate_p99),
        'train_volume_p99_yd3': float(volume_p99),
        'sha256': {label: hashlib.sha256(path.read_bytes()).hexdigest()
                   for label, path in {
                       'meta.csv': args.data / 'meta.csv',
                       'L_seq.npy': args.data / 'L_seq.npy',
                       'y_raw.npy': args.data / 'y_raw.npy',
                       'pairs': args.pairs,
                   }.items()},
    }
    (args.freeze / 'split_indices.json').write_text(json.dumps(indices, indent=2) + '\n')
    (args.freeze / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    report.to_csv(args.freeze / 'split_audit.csv', index=False)
    crossing[['idx', 'r_q_name', *dates, *ids, 'rate', 'delta_va_p0']].to_csv(
        args.freeze / 'boundary_crossing.csv', index=False)
