# ACT 데이터셋 만들기: act_data 조이스틱 시연 -> 10Hz (손목 영상, 관절 상태, 관절 명령)
import os, glob, json, csv, numpy as np, cv2
R = os.path.expanduser('~/recycle_project/act_data')
OUT = os.path.expanduser('~/act_build/data'); os.makedirs(OUT, exist_ok=True)
H, W, HZ = 72, 96, 10
BEFORE, AFTER = 7.0, 3.0           # 집기 구간: 그리퍼가 닫히기 시작하기 7초 전 ~ 3초 뒤 (대시보드 ACT 100스텝=10초와 맞춤)

def fnum(v, d=np.nan):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d

def read_video(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    return np.array(fr, np.uint8) if fr else np.zeros((0, H, W, 3), np.uint8)

summary = []
for e in sorted(glob.glob(R + '/*/episode_*')):
    color = e.split('/')[-2]; name = color + '_' + e.split('_')[-1]
    m = json.load(open(e + '/metadata.json'))
    rows = list(csv.DictReader(open(e + '/samples.csv')))
    if len(rows) < 30:
        continue
    t = np.array([fnum(r['timestamp']) for r in rows])
    st = np.array([[fnum(r['j%d' % i]) for i in range(1, 7)] for r in rows], np.float32)
    ac = np.array([[fnum(r['action%d' % i]) for i in range(1, 7)] for r in rows], np.float32)
    wf = np.array([int(fnum(r.get('wrist_frame_index'), -1)) for r in rows])
    tf = np.array([int(fnum(r.get('top_frame_index'), -1)) for r in rows])
    ok = np.isfinite(t) & np.isfinite(st).all(1) & np.isfinite(ac).all(1)
    t, st, ac, wf, tf = t[ok], st[ok], ac[ok], wf[ok], tf[ok]
    wv = read_video(e + '/wrist.mp4'); tv = read_video(e + '/top.mp4')
    tt = np.arange(t[0], t[-1], 1.0 / HZ)
    idx = np.searchsorted(t, tt).clip(0, len(t) - 1)
    S, A, WI, TI = st[idx], ac[idx], wf[idx], tf[idx]
    valid = (WI >= 0) & (WI < len(wv))
    g = A[:, 5]; g0 = float(np.median(g[:10]))
    cl = np.where(g > g0 + 25)[0]
    if not len(cl):
        cl = np.where(g > g0 + 15)[0]          # 종이팩처럼 조금만 닫는 시연
    if len(cl):
        c = int(cl[0]); s = max(0, c - int(BEFORE * HZ)); en = min(len(tt), c + int(AFTER * HZ))
    else:
        c, s, en = -1, -1, -1
    np.savez_compressed(OUT + '/' + name + '.npz', state=S, action=A,
                        wrist=wv[WI.clip(0, max(0, len(wv) - 1))] if len(wv) else np.zeros((len(tt), H, W, 3), np.uint8),
                        top=tv[TI.clip(0, max(0, len(tv) - 1))] if len(tv) else np.zeros((len(tt), H, W, 3), np.uint8),
                        valid=valid, close=c, seg=np.array([s, en]))
    summary.append({'ep': name, 'object': m.get('object'), 'success': m.get('success'), 'status': m.get('status'),
                    'steps': int(len(tt)), 'sec': round(float(tt[-1] - tt[0]), 1), 'wrist_frames': int(len(wv)),
                    'valid_frac': round(float(valid.mean()), 3), 'grip_open': round(g0, 1), 'close_step': c,
                    'seg': [s, en], 'grip_max': round(float(g.max()), 1)})
    print(summary[-1], flush=True)
json.dump(summary, open(OUT + '/summary.json', 'w'), ensure_ascii=False, indent=1)
print('DONE', len(summary))
