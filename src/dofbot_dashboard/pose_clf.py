"""12-08 야쿠르트·요플레 자세 소형 분류기 (대시보드 안에서 찍기 → 학습 → 적용, 라즈베리파이 CPU)

- 자르기: 위 카메라 화면에서 물체 마스크를 '카메라 바깥 방향이 위'가 되게 돌려 96×96 으로 자름
  (위치마다 다른 원근을 한 방향으로 정리 → 적은 사진으로도 배움)
- 특징: ① 모양·밝기 손특징 (반지름 방향 폭 윤곽·밝기 윤곽·꽉 참·볼록함·가로세로) + HOG
        ② 우리 YOLO(best.pt) 특징 (ultralytics embed 가 되면) — 둘 다 저장, 학습 때 한 장씩 빼고 맞혀 본 정확도가 높은 쪽을 씀
- 분류: 표준화 + 코사인 kNN (k=5, 거리 가중) — 학습이 몇 초, 사진 추가·삭제 즉시 반영
"""
import os
import json
import math
import time

import numpy as np

LABELS = {
    'yakult': [('yakult_up', '야쿠르트 정방향(뚜껑 위)'), ('yakult_down', '야쿠르트 역방향(바닥 위)'), ('yakult_lie', '야쿠르트 누움')],
    'yogurt_cup': [('cup_up', '요플레 정방향(입구 위)'), ('cup_down', '요플레 역방향(뒤집힘)'), ('cup_lie', '요플레 누움')],
}
ALL = {k: v for lst in LABELS.values() for k, v in lst}
S = 96


def obj_of(label):
    return 'yakult' if label.startswith('yakult') else 'yogurt_cup'


def _rot_for(dx, dy, cv2, center):
    """(dx,dy) 방향(그림 좌표)을 위(0,-1)로 돌리는 회전 행렬"""
    best = None
    a0 = math.degrees(math.atan2(dy, dx))
    for ang in (a0 + 90.0, -(a0 + 90.0), a0 - 270.0):
        M = cv2.getRotationMatrix2D(center, ang, 1.0)
        v = M[:, :2] @ np.array([dx, dy], float)
        n = np.linalg.norm(v) or 1.0
        sc = float(v[1] / n)          # -1 이 가장 좋음
        if best is None or sc < best[0]:
            best = (sc, M)
    return best[1]


def crop(img, poly, cal, cv2):
    """물체 마스크 → (96×96 BGR 자른 그림, 96×96 마스크) 또는 None. 카메라 바깥 방향이 위"""
    P = np.asarray(poly, np.float32).reshape(-1, 2)
    if len(P) < 5 or img is None:
        return None
    h, w = img.shape[:2]
    mk = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mk, [P.astype(np.int32)], 255)
    m = cv2.moments(mk, True)
    if m['m00'] < 30:
        return None
    cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
    nad = None
    try:
        cxy = cal.camera_xy((w, h))
        if cxy is not None:
            nad = cal.table_to_px(cxy[0], cxy[1])
    except Exception:
        nad = None
    if nad is None:
        nad = (w / 2.0, h / 2.0)
    dx, dy = cx - nad[0], cy - nad[1]
    if math.hypot(dx, dy) < 3:
        dx, dy = 0.0, -1.0           # 카메라 바로 아래: 방향 없음 → 그대로
    M = _rot_for(dx, dy, cv2, (cx, cy))
    ri = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    rm = cv2.warpAffine(mk, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    ys, xs = np.nonzero(rm)
    if len(xs) < 20:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * 1.15) + 4
    mx, my = (x0 + x1) // 2, (y0 + y1) // 2
    sx0, sy0 = mx - side // 2, my - side // 2
    pad = side
    ri2 = cv2.copyMakeBorder(ri, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    rm2 = cv2.copyMakeBorder(rm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ci = ri2[sy0 + pad:sy0 + pad + side, sx0 + pad:sx0 + pad + side]
    cm = rm2[sy0 + pad:sy0 + pad + side, sx0 + pad:sx0 + pad + side]
    ci = cv2.resize(ci, (S, S), interpolation=cv2.INTER_AREA)
    cm = cv2.resize(cm, (S, S), interpolation=cv2.INTER_NEAREST)
    cmd = cv2.dilate(cm, np.ones((5, 5), np.uint8))
    ci = ci.copy()
    ci[cmd == 0] = 0
    return ci, cm


def hand_feat(ci, cm, cv2):
    """모양·밝기 손특징 + HOG"""
    g = cv2.cvtColor(ci, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = (cm > 0)
    rows = np.where(m.any(1))[0]
    f = []
    if len(rows) < 4:
        return None
    r0, r1 = rows.min(), rows.max()
    edges = np.linspace(r0, r1 + 1, 9).astype(int)
    wid, bri = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        band = m[a:max(b, a + 1)]
        cols = np.where(band.any(0))[0]
        wid.append(0.0 if len(cols) == 0 else (cols.max() - cols.min() + 1))
        gb = g[a:max(b, a + 1)][band]
        bri.append(float(gb.mean()) if gb.size else 0.0)
    wmax = max(wid) or 1.0
    bm = float(g[m].mean()) if m.any() else 1.0
    f += [w_ / wmax for w_ in wid]                       # 바깥(위)→안쪽(아래) 폭 윤곽: 정/역·선/누움 원근 단서
    f += [b_ / max(1.0, bm) for b_ in bri]               # 밝기 윤곽 (입구 그늘 등)
    cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        A = cv2.contourArea(c)
        rect = cv2.minAreaRect(c)
        fill = A / max(1e-6, rect[1][0] * rect[1][1])
        sol = A / max(1e-6, cv2.contourArea(cv2.convexHull(c)))
        asp = max(rect[1]) / max(1e-6, min(rect[1]))
        hgt = (r1 - r0 + 1) / max(1.0, wmax)             # 반지름 방향 길이 ÷ 최대 폭
    else:
        fill = sol = asp = hgt = 0.0
    f += [fill, sol, min(asp, 4.0) / 4.0, min(hgt, 4.0) / 4.0]
    hog = cv2.HOGDescriptor((S, S), (32, 32), (16, 16), (16, 16), 9)
    hf = hog.compute(cv2.cvtColor(ci, cv2.COLOR_BGR2GRAY)).ravel()
    hf = hf / (np.linalg.norm(hf) or 1.0)
    return np.concatenate([np.array(f, np.float32) * 3.0, hf.astype(np.float32)])


def embed_feat(ci, model):
    """우리 YOLO 특징 (ultralytics embed). 안 되면 None"""
    if model is None or not hasattr(model, 'embed'):
        return None
    try:
        e = model.embed(ci, imgsz=160, verbose=False)
        if not e:
            return None
        v = e[0]
        v = v.detach().cpu().numpy() if hasattr(v, 'detach') else np.asarray(v)
        v = np.asarray(v, np.float32).ravel()
        return v / (np.linalg.norm(v) or 1.0)
    except Exception:
        return None


class Store:
    """pose_data/<라벨>/<시각>.png (자른 그림) + .npz (특징)"""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def items(self):
        out = []
        for lab in ALL:
            d = os.path.join(self.root, lab)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.endswith('.png'):
                    out.append({'label': lab, 'file': f})
        return out

    def counts(self):
        c = {k: 0 for k in ALL}
        for it in self.items():
            c[it['label']] += 1
        return c

    def add(self, label, ci, cm, feats, cv2):
        d = os.path.join(self.root, label)
        os.makedirs(d, exist_ok=True)
        stem = time.strftime('%m%d_%H%M%S') + f'_{int(time.time() * 1000) % 1000:03d}'
        cv2.imwrite(os.path.join(d, stem + '.png'), ci)
        np.savez_compressed(os.path.join(d, stem + '.npz'), mask=cm, **{k: v for k, v in feats.items() if v is not None})
        return stem + '.png'

    def delete(self, label, file):
        if label not in ALL:
            return False
        f = os.path.basename(file)
        ok = False
        for ext in ('.png', '.npz'):
            p = os.path.join(self.root, label, f[:-4] + ext)
            if os.path.exists(p):
                os.remove(p)
                ok = True
        return ok

    def load(self, obj):
        X = {'hand': [], 'emb': []}
        y = []
        for lab, _ in LABELS[obj]:
            d = os.path.join(self.root, lab)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if not f.endswith('.npz'):
                    continue
                z = np.load(os.path.join(d, f))
                X['hand'].append(z['hand'] if 'hand' in z else None)
                X['emb'].append(z['emb'] if 'emb' in z else None)
                y.append(lab)
        return X, y


def _knn(Xtr, ytr, x, labels, k=5):
    sims = Xtr @ x
    idx = np.argsort(-sims)[:k]
    sc = {l_: 0.0 for l_ in labels}
    for i in idx:
        sc[ytr[i]] += max(0.0, float(sims[i])) + 1e-3
    tot = sum(sc.values()) or 1.0
    best = max(sc, key=sc.get)
    return best, sc[best] / tot


def _prep(X):
    X = np.asarray(X, np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    return Z, mu, sd


def train(store, obj, min_per=5):
    """한 장씩 빼고 맞혀 보는 정확도(LOO)로 특징 종류를 고르고 모델 저장. 반환 결과 dict"""
    X, y = store.load(obj)
    labels = [l_ for l_, _ in LABELS[obj]]
    cnt = {l_: y.count(l_) for l_ in labels}
    res = {'obj': obj, 'counts': cnt, 'ok': False}
    have = [l_ for l_ in labels if cnt[l_] >= min_per]
    if len(have) < 2:
        res['msg'] = f'자세 2가지 이상, 자세마다 {min_per}장 이상 필요 (지금 {cnt})'
        return res, None
    best = None
    for kind in ('emb', 'hand'):
        rows = [i for i, v in enumerate(X[kind]) if v is not None and y[i] in have]
        if len(rows) < len(y) * 0.9 or len(rows) < 6:
            continue
        Xa = np.stack([X[kind][i] for i in rows])
        ya = [y[i] for i in rows]
        Z, mu, sd = _prep(Xa)
        conf = {a: {b: 0 for b in have} for a in have}
        right = 0
        for i in range(len(ya)):
            msk = np.ones(len(ya), bool)
            msk[i] = False
            p, _ = _knn(Z[msk], [ya[j] for j in range(len(ya)) if j != i], Z[i], have)
            conf[ya[i]][p] += 1
            right += int(p == ya[i])
        acc = right / len(ya)
        per = {a: round(conf[a][a] / max(1, sum(conf[a].values())), 3) for a in have}
        if best is None or acc > best['acc']:
            best = {'kind': kind, 'acc': round(acc, 3), 'per': per, 'conf': conf, 'n': len(ya), 'Z': Z, 'mu': mu, 'sd': sd, 'y': ya}
    if best is None:
        res['msg'] = '특징을 읽을 수 있는 사진이 부족해요'
        return res, None
    model = {'obj': obj, 'kind': best['kind'], 'Z': best['Z'], 'mu': best['mu'], 'sd': best['sd'], 'y': best['y'], 'labels': have,
             'acc': best['acc'], 'per': best['per'], 'when': time.strftime('%m-%d %H:%M')}
    res.update(ok=True, kind=best['kind'], acc=best['acc'], per=best['per'], conf=best['conf'], n=best['n'], labels=have)
    return res, model


def save_model(path, model):
    np.savez_compressed(path, Z=model['Z'], mu=model['mu'], sd=model['sd'], y=np.array(model['y']),
                        meta=json.dumps({k: model[k] for k in ('obj', 'kind', 'labels', 'acc', 'per', 'when')}, ensure_ascii=False))


def load_model(path):
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z['meta']))
    return {**meta, 'Z': z['Z'], 'mu': z['mu'], 'sd': z['sd'], 'y': [str(v) for v in z['y']]}


def predict(model, feats):
    v = feats.get(model['kind'])
    if v is None:
        return None, 0.0
    x = (np.asarray(v, np.float32) - model['mu']) / model['sd']
    x /= (np.linalg.norm(x) + 1e-9)
    return _knn(model['Z'], model['y'], x, model['labels'])
