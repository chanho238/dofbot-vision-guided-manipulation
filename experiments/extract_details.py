"""Enrich the frozen audit with a small allowlist of fields from the original ZIP."""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA = '90d634e006b252d879968d27121923f5c8f8969218822e0d7e9f3fa181b17fe8'


def extract(source, target):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError('Expected the report_core_1211 archive used for this snapshot')
    with zipfile.ZipFile(source) as z:
        data = [json.loads(line) for line in z.read('dashboard/runs.jsonl').splitlines() if line.strip()]
    with (ROOT / 'records/attempts.csv').open(encoding='utf-8', newline='') as f:
        audit = list(csv.DictReader(f))
    output = []
    for row, event in zip(audit, (x for x in data if x.get('event') == '시도'), strict=True):
        if (row['object'], row['day'], row['motion']) != (
                event['obj'], event['when'][:10], str(int(bool(event['ok'])))):
            raise ValueError('Log alignment lost at '+row['attempt'])
        if row['sim'] == '1' or row['stopped'] == '1':
            continue
        output.append([row['attempt'],event.get('exam_pose') or '',event.get('plan') or '',
                       '' if event['ok'] else event['stage']])
    with target.open('w',encoding='utf-8',newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['attempt','pose','plan','motion_failure'])
        w.writerows(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, default=ROOT/'records/attempt_details.csv')
    a = p.parse_args()
    extract(a.archive, a.out)
