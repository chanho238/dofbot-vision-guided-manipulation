"""Reconstruct pose, failure and plan counts using exact attempt IDs."""
import csv
from collections import Counter
from pathlib import Path


def derive(raw, details, selected):
    real = {x['attempt']:x for x in raw if x['sim']=='0' and x['stopped']=='0'}
    by_id = {x['attempt']:x for x in details}
    if len(by_id)!=len(details) or real.keys()!=by_id.keys():
        raise ValueError('Missing, duplicate or unrelated detail IDs')
    failures = Counter()
    poses = {}
    for key,x in real.items():
        d = by_id[key]
        if bool(d['motion_failure']) != (x['motion']=='0'):
            raise ValueError('Failure reason does not match motion '+key)
        if d['motion_failure']:
            failures[d['motion_failure']] += 1
        if x['day'].startswith('2026-12'):
            label = x['object'],d['pose']
            a = poses.setdefault(label,[0,0])
            a[0] += 1
            a[1] += int(x['motion'])
    excluded = {('carton','standing'),('black_bag','any')}
    plans = {}
    history = []
    for x in selected:
        d = by_id[x['attempt']]
        label = x['object'], d['pose'], d['plan']
        a = plans.setdefault(label,[0]*5)
        a[0] += 1
        a[1] += int(x['motion'])
        a[2] += int(x['verdict'] in ('remained','pushed','suspected_empty'))
        a[3] += int(x['verdict']=='missing')
        a[4] += int(x['verdict'] in ('source_empty','target_seen'))
        if x['run'] in ('R043','R044'):
            history.append([x['run'],x['attempt'],*label,x['motion'],x['verdict']])
    return {
        'pose_motion':[['object','pose','attempts','motion','included_in_ten']]+
            [[*k,*v,int(k not in excluded)] for k,v in sorted(poses.items())],
        'motion_failures':[['stage','count']]+[list(x) for x in failures.most_common()],
        'plan_outcomes':[['object','pose','plan','attempts','motion','rejected','missing','accepted']]+
            [[*k,*v] for k,v in sorted(plans.items())],
        'two_runs':[['run','attempt','object','pose','plan','motion','verdict']]+history,
    }


def write_tables(out, tables):
    for name, data in tables.items():
        with (Path(out)/(name+'.csv')).open('w', encoding='utf-8', newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(data)
