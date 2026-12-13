"""Rebuild the December audit and controller diagnostics. Standard library only."""
import argparse
import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUCCESS = {'source_empty', 'target_seen'}
REJECT = {'remained', 'pushed', 'suspected_empty'}


def rows(name):
    with (ROOT / 'records' / (name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def split(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[item[key]].append(item)
    return dict(sorted(groups.items()))


def wilson(k, n):
    """95% Wilson interval in percent. Repeated attempts need not be independent."""
    if not n:
        return None
    z = 1.95996398454
    p = k/n
    center = p + z*z/(2*n)
    radius = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [round(100*(center+d)/(1+z*z/n), 2) for d in (-radius, radius)]


def ratio(k, n):
    return round(100*k/n, 2) if n else None


def count(items):
    n = len(items)
    v = Counter(i['verdict'] for i in items)
    k = sum(v[t] for t in SUCCESS)
    done = sum(int(i['motion']) for i in items)
    rejected = sum(v[t] for t in REJECT)
    for item in items:
        if item['verdict'] not in SUCCESS | REJECT | {'missing', 'motion_failure'}:
            raise ValueError('No adjudication category for attempt '+item['attempt'])
        if (item['motion'] == '0') != (item['verdict'] == 'motion_failure'):
            raise ValueError('Motion/verification mismatch: '+item['attempt'])
    return dict(n=n, motion=done, rejected=rejected, missing=v['missing'],
                source_empty=v['source_empty'], target_seen=v['target_seen'], success=k,
                pct=ratio(k,n), wilson95=wilson(k,n))


def audit(out=None):
    raw = rows('attempts')
    if len({x['attempt'] for x in raw}) != len(raw):
        raise ValueError('Duplicate attempt ID')
    real = [x for x in raw if x['sim']=='0']
    kept = [x for x in real if x['stopped']=='0']
    december = [x for x in kept if x['day'].startswith('2026-12')]
    auto = [x for x in december if x['mode']=='auto']
    selected = [x for x in auto if x['place']=='bin']
    if out is not None:
        from breakdown import derive, write_tables
        write_tables(out, derive(raw, rows("attempt_details"), selected))
    flow = dict(raw=len(raw), simulated=len(raw)-len(real), stopped=len(real)-len(kept),
                development=len(kept), december=len(december), auto=len(auto),
                point=sum(x['place']=='point' for x in auto), evaluated=len(selected))
    by_day = {d:dict(n=len(g), motion=sum(int(x['motion']) for x in g))
              for d,g in split(kept,'day').items()}
    results = dict(flow=flow, development_by_day=by_day, total=count(selected),
                   verdicts=dict(Counter(s['verdict'] for s in selected)))
    for key in ('object','task','cell','run'):
        results[key] = {k:count(v) for k,v in split(selected,key).items()}

    times = rows('phase_times')
    secs = {key:sum(float(t[key]) for t in times) for key in times[0] if key!='record'}
    results['timing'] = dict(summaries=len(times), percent={k:ratio(v,sum(secs.values())) for k,v in secs.items()})
    calls = rows('llm_calls')
    results['llm'] = dict(replies=len(calls), objects=sum(int(c['objects']) for c in calls),
                          below_threshold=sum(int(c['below_060']) for c in calls),
                          mean_seconds=round(st.mean(float(c['seconds']) for c in calls),3))
    cal = json.loads((ROOT/'records/calibration.json').read_text(encoding='utf-8'))
    residuals = []
    for u,v,x,y in cal['points']:
        a,b,d = [i*u+j*v+k for i,j,k in cal['H']]
        residuals.append(math.hypot(a/d-x,b/d-y))
    offsets = [math.hypot(float(i['ex']),float(i['ey'])) for i in rows('placement')]
    results['calibration'] = dict(n=len(residuals), mean_cm=round(st.mean(residuals),4),
                                  max_cm=round(max(residuals),4), reprojection_rms_px=cal['rms'],
                                  offset_n=len(offsets), mean_offset_cm=round(st.mean(offsets),4))
    hist = rows('act_lite_history')
    best = min(hist, key=lambda x:float(x['chunk_mean']))
    results['act_lite'] = dict(epochs=len(hist), best=int(best['epoch']),
                               mae_deg=round(float(best['chunk_mean']),3),
                               hold_deg=round(float(best['base_chunk_mean']),3))
    demos = split(rows('carton_commands'),'episode')
    results['command_ranges_deg'] = {e:[max(vals)-min(vals) for vals in
        ([float(x['cmd'+str(j)]) for x in data] for j in range(1,7))] for e,data in demos.items()}
    return results


def figures(data):
    from plots import overview, commands, comparisons
    return {'comparisons.svg':comparisons(rows('reported_comparisons')), 'overview.svg':overview(data), 'commands.svg':commands(rows('carton_commands'))}


def rebuild(out):
    out.mkdir(exist_ok=True,parents=True)
    data = audit(out)
    (out/'summary.json').write_bytes((json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode())
    for key in ('object','task','cell','development_by_day'):
        table = data[key]
        with (out/(key+'.csv')).open('w',newline='',encoding='utf-8') as file:
            writer = csv.writer(file,lineterminator='\n')
            writer.writerow([key,*next(iter(table.values()))])
            for k,v in table.items():
                writer.writerow([k,*v.values()])
    for name,svg in figures(data).items():
        (out/name).write_bytes(svg.encode())
    return data


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    data=rebuild(parser.parse_args().out)
    for field in ('flow','total','calibration','act_lite'):
        print(field,data[field])
