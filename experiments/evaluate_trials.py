"""Evaluate new field measurements without mixing them with the development logs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, mean, stdev

from summarize_results import ROOT, ratio, split, wilson

METHODS = ('full_ik', 'act_lite', 'hybrid')
POSITIONS = ('left', 'center', 'right')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [{k: v.strip() for k, v in row.items()} for row in csv.DictReader(f)]


def check(ok, row):
    if not ok:
        raise ValueError(f'Check missing, inconsistent or duplicate values in {row}')


def unique(rows, keys):
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in keys)
        check(all(key) and key not in seen, row)
        seen.add(key)


def bit(r, k):
    check(r[k] in ('0', '1'), r)
    return int(r[k])


def rate(k, n):
    return {'success': k, 'n': n, 'pct': ratio(k, n), 'wilson95': wilson(k, n)}


def policy(rows):
    unique(rows, ['trial'])
    unique(rows, ['position', 'repeat', 'assigned'])
    completed = []
    for r in rows:
        check(r['position'] in POSITIONS and r['repeat'] in '1 2 3 4 5'.split()
              and r['assigned'] in METHODS, r)
        if not any(r.get(f) for f in ('executed', 'model', 'lifted', 'placed', 'elapsed_s', 'lift_cmd_s', 'act_ran')):
            continue
        check(r['executed'] in (*METHODS, 'failed'), r)
        check(r['assigned'] == 'full_ik' or bool(r['model']), r)
        check(bit(r, 'placed') <= bit(r, 'lifted'), r)
        check(r['executed'] != 'failed' or r['lifted'] == '0', r)
        for field in ('elapsed_s', 'lift_cmd_s'):
            if r.get(field):
                t = float(r[field])
                check(math.isfinite(t) and t > 0, r)
        if r.get('lift_cmd_s') and r['elapsed_s']:
            check(float(r['lift_cmd_s']) <= float(r['elapsed_s']), r)
        if r.get('act_ran'):
            ran = bit(r,'act_ran')
            check(r['executed'] not in ('act_lite','hybrid') or ran==1, r)
        check(r['executed'] in (r['assigned'], 'full_ik', 'failed'), r)
        completed.append(r)

    def group(items):
        n = len(items)
        times = [float(x['elapsed_s']) for x in items if x['elapsed_s']]
        matched = [x for x in items if x['executed']==x['assigned']]
        fallback = [x for x in items if x['assigned']!='full_ik' and x['executed']=='full_ik']
        command = [float(x['lift_cmd_s']) for x in matched if x.get('lift_cmd_s')]
        return dict(policy_lift=rate(sum(bit(x,'lifted') for x in matched), n),
                    policy_placement=rate(sum(bit(x,'placed') for x in matched), n),
                    switched_to_ik=len(fallback), switched_lift=sum(bit(x,'lifted') for x in fallback),
                    switched_placement=sum(bit(x,'placed') for x in fallback),
                    execution_failed=sum(x['executed']=='failed' for x in items),
                    act_ran=sum(x.get('act_ran')=='1' for x in items),
                    act_ran_recorded=sum(x.get('act_ran') in ('0','1') for x in items),
                    lift_cmd_n=len(command),
                    lift_cmd_mean_s=round(mean(command),3) if command else None,
                    lift_cmd_sd_s=round(stdev(command),3) if len(command)>1 else None,
                    lift=rate(sum(bit(x,'lifted') for x in items), n),
                    placement=rate(sum(bit(x,'placed') for x in items), n),
                    changed_or_failed=sum(x['executed'] != x['assigned'] for x in items),
                    measured=len(times), median_s=median(times) if times else None)
    return dict(recorded=len(completed), planned=45,
                assigned={k:group(v) for k,v in split(completed,'assigned').items()},
                matched_only={k:group(v) for k,v in split(
                    [x for x in completed if x['executed']==x['assigned']], 'assigned').items()})


def verify(rows):
    unique(rows, ['game','attempt'])
    labels = {'TP':0, 'TN':0, 'FP':0, 'FN':0}
    missing = failed = 0
    for r in rows:
        check(r['object'] and r['system'] in ('0','1','NA'), r)
        h = bit(r, 'human')
        if not bit(r,'motion'):
            failed += 1
        elif r['system'] == 'NA':
            missing += 1
        else:
            s = int(r['system'])
            labels[('T' if h == s else 'F') + ('P' if s else 'N')] += 1
    n = sum(labels.values())
    return dict(recorded=len(rows), games=len(split(rows,'game')), planned_games=3,
                paired=n, motion_failure=failed, missing=missing, **labels,
                agreement_pct=ratio(labels['TP']+labels['TN'], n),
                precision_pct=ratio(labels['TP'],labels['TP']+labels['FP']),
                recall_pct=ratio(labels['TP'],labels['TP']+labels['FN']))


def retry(rows):
    unique(rows, ['game'])
    unique(rows, ['position', 'repeat'])
    n = first = final = adjusted = recovered = 0
    for r in rows:
        check(r['position'] in POSITIONS and r['repeat'] in '1 2 3 4 5'.split(), r)
        if not any(r[k] for k in ('first_success', 'adjusted', 'final_success')):
            continue
        a, b, c = [bit(r,k) for k in ('first_success','adjusted','final_success')]
        check(a <= c and a+b <= 1, r)
        n += 1
        first += a
        final += c
        adjusted += b
        recovered += b*c
    return dict(recorded=n, planned=15, first=rate(first,n), final=rate(final,n),
                after_first_failure=rate(final-first,n-first),
                among_adjusted=rate(recovered,adjusted))


def evaluate(root):
    p = root/'04_policy_evaluation'
    v = root/'05_visual_failure_recovery'
    result = dict(policy=policy(read(p/'policy_trials.csv')),
                  verification=verify(read(v/'verification.csv')),
                  retry=retry(read(v/'retry.csv')))
    for group in result.values():
        group['status'] = 'observed' if group['recorded'] else 'pending'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2))
