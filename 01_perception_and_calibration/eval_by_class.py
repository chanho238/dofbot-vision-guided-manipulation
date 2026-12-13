"""물체별 인식 평가표: 원래 색 vs 색 바꾼 물체, 책상 위 vs 그리퍼에 집힘

    python eval_by_class.py --model weights_v2.pt --data /content/dataset --split valid
    (Colab: !pip install ultralytics 후. Roboflow 에서 'YOLO Segmentation' 형식으로 받은 폴더)

라벨(정답)마다 모델 결과를 박스 IoU 로 짝지어서
    맞음      : 같은 이름으로 찾음
    재질 맞음 : 이름은 다르지만 같은 재질 (예: snack_wrapper ↔ vinyl_bag) → 분리수거 점수에는 문제 없음
    착각      : 다른 재질로 찾음 (예: yakult → vinyl_bag) → 감점
    놓침      : 못 찾음
'집힘' = 정답 박스가 gripper 정답 박스와 30% 넘게 겹침. 집힌 뒤 못 찾는 건 점수에 거의 영향 없어요
(대시보드는 '원래 자리에 없음'으로 들었는지 확인하기 때문). 점수에 중요한 건 '책상 위' 줄이에요.

색 바꾼 쪽은 recolor_objects.py 와 같은 방식으로 물체만 색을 돌려서 평가해요 (구역·그리퍼 제외).
"""
import argparse
import glob
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recolor_objects import load_names, read_labels, recolor  # noqa: E402

CATEGORY = {'carton': 'paper', 'paper_ball': 'paper', 'snack_wrapper': 'vinyl', 'vinyl_bag': 'vinyl',
            'yakult': 'plastic', 'yogurt_cup': 'plastic'}
KO = {'carton': '종이팩', 'paper_ball': '구겨진 종이', 'snack_wrapper': '과자봉지', 'vinyl_bag': '비닐봉지',
      'yakult': '야쿠르트', 'yogurt_cup': '요거트컵'}
CAT_KO = {'paper': '종이', 'vinyl': '비닐', 'plastic': '플라스틱'}


def poly_box(pts, w, h):
    xs, ys = pts[:, 0] * w, pts[:, 1] * h
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def cover(a, b):
    """a 박스 중 b 와 겹치는 비율"""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return iw * ih / area


def judge(gts, preds, names, iou_thr=0.4):
    """gts: [(이름, 박스, 집힘)], preds: [(이름, 박스, conf)] → [(이름, 집힘, 결과, 찾은 이름)]"""
    used = set()
    out = []
    for gn, gb, held in gts:
        best, bi = None, -1
        for i, (pn, pb, pc) in enumerate(preds):
            if i in used or pn in ('gripper',) or pn.endswith('_zone'):
                continue
            v = iou(gb, pb)
            if v >= iou_thr and (best is None or v > best[0]):
                best, bi = (v, pn), i
        if best is None:
            out.append((gn, held, '놓침', None))
            continue
        used.add(bi)
        pn = best[1]
        if pn == gn:
            res = '맞음'
        elif CATEGORY.get(pn) and CATEGORY.get(pn) == CATEGORY.get(gn):
            res = '재질 맞음'
        else:
            res = '착각'
        out.append((gn, held, res, pn))
    return out


def ultra_predict(model_path, conf):
    from ultralytics import YOLO
    m = YOLO(model_path)
    names = m.names

    def predict(img):
        r = m.predict(img, conf=conf, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        cf = r.boxes.conf.cpu().numpy()
        return [(names[int(c)], b.tolist(), float(p)) for b, c, p in zip(xyxy, cls, cf)]
    return predict


def evaluate(data, split, predict, copies=1, seed=0, hue=0.5, sat=0.3, iou_thr=0.4, tint=0.5, tint_exclude=('yakult',)):
    names = load_names(data)
    zone_or_grip = {i for i, n in enumerate(names) if n.endswith('_zone') or n == 'gripper'}
    grip_idx = {i for i, n in enumerate(names) if n == 'gripper'}
    rng = random.Random(seed)
    rows = {'orig': [], 'rc': []}
    imgs = sorted(p for p in glob.glob(os.path.join(data, split, 'images', '*')) if '__rc' not in os.path.basename(p))
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        labs = read_labels(os.path.join(data, split, 'labels', stem + '.txt'))
        img = cv2.imread(ip)
        if img is None or not labs:
            continue
        h, w = img.shape[:2]
        grips = [poly_box(p, w, h) for k, p in labs if k in grip_idx]
        gts = []
        for k, p in labs:
            if k in zone_or_grip or names[k] not in CATEGORY:
                continue
            b = poly_box(p, w, h)
            held = any(cover(b, g) > 0.3 for g in grips)
            gts.append((names[k], b, held))
        if not gts:
            continue
        rows['orig'] += judge(gts, predict(img), names, iou_thr)
        polys = [p for k, p in labs if k not in zone_or_grip]
        tmask = [names[k] not in tint_exclude for k, p in labs if k not in zone_or_grip]
        for _ in range(copies):
            im2, n = recolor(img, polys, rng, hue, sat, 1.0, tint, tmask)
            rows['rc'] += judge(gts, predict(im2), names, iou_thr)
    return rows


def summarize(rows):
    """{물체: {'orig'|'rc': {'all'|'table'|'held': {결과: 개수, 'n': 총}}, 착각 대상}}"""
    out = {}
    for key, lst in rows.items():
        for gn, held, res, pn in lst:
            d = out.setdefault(gn, {}).setdefault(key, {'all': {}, 'table': {}, 'held': {}, 'wrong_as': {}})
            for part in ('all', 'held' if held else 'table'):
                c = d[part]
                c['n'] = c.get('n', 0) + 1
                c[res] = c.get(res, 0) + 1
            if res == '착각':
                d['wrong_as'][pn] = d['wrong_as'].get(pn, 0) + 1
    return out


def cell(c):
    if not c or not c.get('n'):
        return '-'
    ok = c.get('맞음', 0) + c.get('재질 맞음', 0)
    s = f"{ok}/{c['n']} 맞음"
    if c.get('재질 맞음'):
        s += f" (이름만 다름 {c['재질 맞음']})"
    if c.get('놓침'):
        s += f", {c['놓침']} 놓침"
    if c.get('착각'):
        s += f", 다른 재질로 착각 {c['착각']}"
    return s


def verdict(d):
    o = (d.get('orig') or {}).get('table') or {}
    r = (d.get('rc') or {}).get('table') or {}
    def rate(c, k):
        return c.get(k, 0) / c['n'] if c.get('n') else None
    ok_o = (o.get('맞음', 0) + o.get('재질 맞음', 0)) / o['n'] if o.get('n') else None
    ok_r = (r.get('맞음', 0) + r.get('재질 맞음', 0)) / r['n'] if r.get('n') else None
    wr = rate(r, '착각') or 0
    if ok_o is None:
        return '책상 위 표본 없음'
    if ok_o >= 0.9 and (ok_r is None or ok_r >= 0.85) and wr < 0.05:
        return '✅ 괜찮음'
    if wr >= 0.15 or (ok_r is not None and ok_r < 0.6):
        return '❌ 색이 다르면 약함' if ok_o >= 0.85 else '❌ 약함'
    return '△ 보완 필요'


def print_table(summ):
    print('\n| 물체 | 원래 색 (전체) | 색 바꾼 물체 (전체) | 책상 위만: 원래 → 색 바꿈 | 집힘 상태 놓침 | 판단 |')
    print('|---|---|---|---|---|---|')
    for gn in ['carton', 'paper_ball', 'snack_wrapper', 'vinyl_bag', 'yakult', 'yogurt_cup']:
        d = summ.get(gn)
        if not d:
            continue
        o, r = d.get('orig', {}), d.get('rc', {})
        held_miss = (o.get('held') or {}).get('놓침', 0)
        held_n = (o.get('held') or {}).get('n', 0)
        wa = r.get('wrong_as') or {}
        extra = (' · 착각 대상: ' + ', '.join(f'{k} {v}' for k, v in wa.items())) if wa else ''
        print(f"| {KO.get(gn, gn)} | {cell(o.get('all'))} | {cell(r.get('all'))} | "
              f"{cell(o.get('table'))} → {cell(r.get('table'))} | {held_miss}/{held_n} | {verdict(d)}{extra} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--split', default='valid')
    ap.add_argument('--conf', type=float, default=0.5, help='대시보드 conf 와 같게 (기본 0.5)')
    ap.add_argument('--copies', type=int, default=1, help='사진마다 색 바꾼 평가 횟수')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tint', type=float, default=0.5, help='흰 부분에 색 입히는 확률 (recolor_objects.py 와 같음)')
    ap.add_argument('--tint_exclude', default='yakult')
    a = ap.parse_args()
    ap2 = a
    rows = evaluate(a.data, a.split, ultra_predict(a.model, a.conf), a.copies, a.seed, tint=a.tint,
                    tint_exclude=tuple(x for x in ap2.tint_exclude.split(',') if x))
    print_table(summarize(rows))


if __name__ == '__main__':
    main()
