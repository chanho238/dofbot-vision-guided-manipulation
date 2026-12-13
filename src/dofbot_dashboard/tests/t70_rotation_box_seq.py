# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-02: ① 물체가 테이블 위에서 돌아가 있어도(0~165°) 위 카메라 → 중심·닫는 방향 → 실제 손목 명령 → 손끝 위치가 맞는지 (끝에서 끝까지)
#        ② 누운 종이팩 넓은 면: 똑바로 → (실패) 초기 자세로 돌아가 다시 봄 → 꼬집기 → 똑바로 … 순서
#        ③ 다른 물체도 실패하면 초기 자세에서 다시 보고, 자세가 바뀌었으면 새 자세로 처음부터
import sys, os, time, math, json, random
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t70')
os.makedirs(WORK + '/data_t70', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; A = app.auto; V = app.vision; arm = app.arm
V.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
cfg.update({'camera_height_cm': 60.0})
time.sleep(0.3)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cal = app.calib['top']; img = np.full((480, 640, 3), 60, np.uint8); cam = np.array(cal.camera_xy((640, 480)))
Hc = float(cfg['camera_height_cm'])
def proj(P):
    P = np.asarray(P, float)
    g = cam + (P[:2] - cam) * Hc / (Hc - P[2])
    return cal.table_to_px(float(g[0]), float(g[1]))
def hull(points3d):
    px = np.array([proj(p) for p in points3d], np.float32)
    return cv2.convexHull(px).reshape(-1, 2).tolist()
def det(name, poly):
    p = np.array(poly, float)
    return {'name': name, 'conf': 0.92, 'poly': p.tolist(), 'box': [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]}
def circle(cx, cy, z, r, n=36):
    return [(cx + r * math.cos(t), cy + r * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]
def lying_cyl(x, y, r, L, phi):
    u = np.array([math.cos(phi), math.sin(phi), 0.0]); n_ = np.array([-math.sin(phi), math.cos(phi), 0.0])
    return [tuple(np.array([x, y, r]) + s * u + r * math.cos(t) * n_ + np.array([0, 0, r * math.sin(t)]))
            for s in (-L / 2, L / 2) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
def slab(x, y, L, W, h, phi):
    u = np.array([math.cos(phi), math.sin(phi)]); n_ = np.array([-math.sin(phi), math.cos(phi)])
    return [(*(np.array([x, y]) + su * u + sn * n_), z) for su in (-L / 2, L / 2) for sn in (-W / 2, W / 2) for z in (0.0, h)]
def dang(a, b):
    return abs(((a - b) + 90) % 180 - 90)

# ---- 실제 손목 명령 → 테이블에서 손가락이 닫히는 방향 (손목 서보 각도를 거꾸로 풀어 독립 계산)
kin = cfg['kin']
def realized_c(x, y, wrist, pitch):
    """손목 서보 → 손가락 닫는 3D 방향 c (그리퍼 축 d 에 수직). 서보 90 = 로봇 기준 접선 방향(t)"""
    th = math.radians((wrist - 90.0 - kin.get('wrist_rot_offset', 0)) / (kin.get('wrist_rot_sign', 1) * float(kin.get('wrist_rot_scale', 1.0))))
    yr = math.atan2(y, x); rh = np.array([math.cos(yr), math.sin(yr), 0.0]); t = np.array([-math.sin(yr), math.cos(yr), 0.0])
    p = math.radians(pitch)
    b = -(math.cos(p) * np.array([0, 0, 1.0]) + abs(math.sin(p)) * rh)       # = t × d : 서보 각도가 커지면 테이블에서 반시계 (wrist_angle 규약)
    c = math.cos(th) * t + math.sin(th) * b
    return c / np.linalg.norm(c), np.array([math.cos(p) * rh[0], math.cos(p) * rh[1], math.sin(p)])

# ---- pick_one 을 진짜로 돌리고 '내려가기' 직전 명령을 가로챔 (위치·높이·손목·기울기·벌림)
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True; A.choose_policy = lambda n, excl, rec: None
cap = {}
def cap_desc(x, y, z_top, z_bot, wrist, openg, gentle=False, obj_top=None, pitch=None, **k):
    cap.update(x=x, y=y, z=z_bot, wrist=wrist, open=openg, pitch=pitch); return 'collision'
def cap_contact(x, y, z_app, gz, wrist, openg, floor=None, **k):
    cap.update(x=x, y=y, z=gz, wrist=wrist, open=openg, pitch=None); return 'collision', {}
A.descend = cap_desc; A.descend_contact = cap_contact
import time as _time
_real_sleep = _time.sleep
def run_pick(o, hint=None):
    cap.clear()
    app.time.sleep = lambda s_: None          # 시뮬 팔 이동 기다림 생략 (계산만 확인)
    mw = arm.move_and_wait
    arm.move_and_wait = lambda angles, ms, stop=None, cancel_on_jog=False, settle=0.3: mw(angles, 0, stop, cancel_on_jog, 0.0)
    try:
        r = A.pick_one(dict(o), 'test', hint or {})
    finally:
        app.time.sleep = _real_sleep
        arm.move_and_wait = mw
    if 'x' not in cap:
        return r, None
    if cap['pitch'] is None:
        cx, cy = (core.ikcorr_apply(cap['x'], cap['y'])[:2] if cfg.get('ik_correction') else (cap['x'], cap['y']))
        _, cap['pitch'] = core.ik_auto(cx, cy, cap['z'], kin, cfg['limits'])
    return r, dict(cap)

print('== 1 돌아간 물체: 위 카메라 중심·닫는 방향 → 실제 손목 명령의 닫는 방향 (모든 물체)')
spots = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for r in (14, 17, 20, 23) for a in (-40, 0, 40)]
yaws = list(range(0, 180, 15))
BOX = cfg['classes']['carton']['box_dims']; L_, W_, D_ = BOX['L'], BOX['W'], BOX['D']
yk = app.class_cfg('yakult'); R_y, H_y = float(yk.get('diameter_cm', 3.8)) / 2, float(yk.get('height', 7.5))
kinds = [('누운 종이팩 넓은 면', 'carton', lambda x, y, ph: slab(x, y, L_, W_, D_, ph), 'wide', (W_, D_)),
         ('누운 종이팩 좁은 면', 'carton', lambda x, y, ph: slab(x, y, L_, D_, W_, ph), 'narrow', (D_, W_)),
         ('선 종이팩', 'carton', lambda x, y, ph: slab(x, y, W_, D_, L_, ph), 'standing', None),
         ('누운 야쿠르트', 'yakult', lambda x, y, ph: lying_cyl(x, y, R_y, H_y, ph), None, None),
         ('비닐봉지', 'vinyl_bag', lambda x, y, ph: slab(x, y, 11.0, 5.5, 3.0, ph), None, None),
         ('과자봉지', 'snack_wrapper', lambda x, y, ph: slab(x, y, 12.0, 7.0, 1.0, ph), None, None)]
stat, box_cases = {}, []
for lab, nm, shape, face, dims in kinds:
    for (x, y) in spots:
        for yw in yaws:
            ph = math.radians(yw)
            o = V.obj_from_det(det(nm, hull(shape(x, y, ph))), img, cal, 'top', cam, None, [])
            if 'x' not in o:
                stat.setdefault(lab, []).append(dict(miss=True)); continue
            o.update(category=app.category_of(nm), tid=1)
            truth = (yw + 90) % 180                      # 짧은 변(긴 축에 수직) 방향 = 손가락이 닫혀야 할 방향
            ce = math.hypot(o['x'] - x, o['y'] - y)
            de_v = dang(app.grip_dir_table(o), truth)
            r, cp = run_pick(o)
            if cp is None:
                stat.setdefault(lab, []).append(dict(miss=True, why=r.get('stage'))); continue
            c, d = realized_c(cp['x'], cp['y'], cp['wrist'], cp['pitch'])
            de_r = dang(math.degrees(math.atan2(c[1], c[0])), truth)
            e = dict(ce=ce, de_v=de_v, de_r=de_r, face_ok=(face is None or o.get('box_face') == face), plan=r.get('plan'))
            stat.setdefault(lab, []).append(e)
            if face and dims:
                box_cases.append(dict(lab=lab, x=x, y=y, ph=ph, dims=dims, o=o, cp=cp, c=c, d=d, plan=r.get('plan'), bc=r.get('box_check')))
print('  물체              중심 오차 평균/최대   닫는 방향(인식) 평균/최대   닫는 방향(실제 손목) 평균/최대   자세 판정')
for lab, L in stat.items():
    ok_ = [e for e in L if not e.get('miss')]
    ce = [e['ce'] for e in ok_]; dv = [e['de_v'] for e in ok_]; dr = [e['de_r'] for e in ok_]
    fo = sum(e['face_ok'] for e in ok_)
    print(f"  {lab:12s}  {np.mean(ce):.2f} / {max(ce):.2f}cm        {np.mean(dv):.1f} / {max(dv):.1f}°             {np.mean(dr):.1f} / {max(dr):.1f}°"
          f"             {fo}/{len(ok_)} (놓침 {len(L) - len(ok_)})")
    chk(f'1 {lab}: 모두 집기 계획까지 감', len(ok_) == len(L), f'{len(ok_)}/{len(L)}')
    chk(f'1 {lab}: 중심 오차 최대 ≤ 0.5cm', max(ce) <= 0.5, round(max(ce), 2))
    chk(f'1 {lab}: 실제 손목으로 닫는 방향 오차 최대 ≤ 6° (0~165° 돌려도)', max(dr) <= 6.0, round(max(dr), 1))
    chk(f'1 {lab}: 자세 판정 맞음', fo == len(ok_), f'{fo}/{len(ok_)}')

print('== 2 누운 종이팩: 실제 명령의 손끝 위치를 진짜 상자와 비교 (인식 오차 포함)')
def fingers_vs_box(bc):
    """손끝·손가락이 진짜 상자에 대해 어디 있나 (상자 좌표: w = 짧은 변 방향(로봇에서 먼 쪽 +), u = 긴 변 방향)"""
    (gw, h) = bc['dims']; cp, c, d = bc['cp'], bc['c'], bc['d']
    g, Lf = core.grip_geom(cp['open'])
    X, Y = bc['x'], bc['y']; ph = bc['ph']
    u = np.array([math.cos(ph), math.sin(ph), 0.0]); n = np.array([-math.sin(ph), math.cos(ph), 0.0])
    rh = np.array([X, Y, 0.0]) / math.hypot(X, Y)
    if n @ rh < 0:
        n = -n
    T = np.array([cp['x'], cp['y'], cp['z']])
    c_ = c if (c @ n) >= 0 else -c
    tips = {'far': T + g / 2 * c_, 'near': T - g / 2 * c_}
    out = {}
    for k_, tp in tips.items():
        pts = [tp - s * d for s in np.linspace(0, Lf, 25)]
        loc = [((q - np.array([X, Y, 0])) @ n, (q - np.array([X, Y, 0])) @ u, q[2]) for q in pts]
        out[k_] = loc
    return out, gw, h
okf = {'box_flat': [0, 0], 'box_pinch': [0, 0]}
fails = []
for bc in box_cases:
    loc, gw, h = fingers_vs_box(bc)
    pid = bc['plan']
    if pid not in okf:
        fails.append((bc['lab'], pid)); continue
    okf[pid][1] += 1
    far_tip, near_tip = loc['far'][0], loc['near'][0]
    mid_ok = abs(far_tip[1]) <= L_ / 2 - 1.0 and abs(near_tip[1]) <= L_ / 2 - 1.0       # 긴 변 가운데쯤
    inbox = lambda q: abs(q[0]) < gw / 2 - 0.02 and abs(q[1]) < L_ / 2 and 0 <= q[2] < h - 0.05   # 상자 속을 지나가면 = 충돌
    no_col = not any(inbox(q) for k_ in ('far', 'near') for q in loc[k_])
    if pid == 'box_flat':
        good = no_col and mid_ok and far_tip[0] > gw / 2 and near_tip[0] < -gw / 2 and 0.3 <= far_tip[2] <= h and 0.3 <= near_tip[2] <= h
    else:
        good = (no_col and mid_ok and h - 0.05 <= far_tip[2] <= h + 0.6 and gw / 2 - 0.9 <= far_tip[0] <= gw / 2
                and near_tip[0] < -gw / 2 and 0.3 <= near_tip[2] <= h - 0.5)
    okf[pid][0] += good
    if not good:
        fails.append((bc['lab'], pid, round(math.hypot(bc['x'], bc['y'])), round(math.degrees(bc['ph'])),
                      [round(v, 2) for v in far_tip], [round(v, 2) for v in near_tip], no_col))
for pid, (k, n) in okf.items():
    print(f'  {pid}: 손끝이 계획대로 (충돌 없이) {k}/{n}')
print('  어긋난 경우 (앞 8개):', fails[:8])
nb = sum(n for _, n in okf.values())
chk('2a 누운 종이팩 첫 시도는 상자 계획 (기본 집기 아님)', nb == len(box_cases), f'{nb}/{len(box_cases)}')
chk('2b 돌아가 있어도 손끝이 계획대로(옆면 바깥/윗모서리, 가운데쯤, 충돌 없음) 90%↑', sum(k for k, _ in okf.values()) >= 0.9 * nb,
    f"{sum(k for k, _ in okf.values())}/{nb}")

print('== 3 누운 종이팩 넓은 면 시도 순서: 똑바로 → 꼬집기 → 똑바로 (가능할 때)')
o0 = next(b['o'] for b in box_cases if b['lab'] == '누운 종이팩 넓은 면' and abs(math.hypot(b['x'], b['y']) - 14) < 0.1
          and abs(b['y']) < 0.1 and abs(math.degrees(b['ph']) - 90) < 1)      # 긴 변이 가로 → 손가락이 앞뒤로 닫힘 (꼬집기 가능)
seq = []
for n_f in range(3):
    r, cp = run_pick(o0, {'exclude_plan': [s for s in seq]})
    seq.append(r.get('plan'))
print('  순서:', seq)
chk('3a 1번째 똑바로 → 2번째 꼬집기 → 3번째 똑바로', seq == ['box_flat', 'box_pinch', 'box_flat'], seq)
o1 = next(b['o'] for b in box_cases if b['lab'] == '누운 종이팩 넓은 면' and abs(math.hypot(b['x'], b['y']) - 17) < 0.1
          and abs(b['y']) < 0.1 and abs(math.degrees(b['ph'])) < 1)           # 긴 변이 로봇 쪽 → 손가락 좌우로 닫힘 (꼬집기 불가)
r1, _ = run_pick(o1); r2, _ = run_pick(o1, {'exclude_plan': ['box_flat']})
chk('3b 손가락이 좌우로 닫히면 꼬집기 불가 → 2번째도 똑바로 (이유 기록)', r1.get('plan') == 'box_flat' and r2.get('plan') == 'box_flat'
    and '꼬집기 불가' in (r2.get('box_check') or {}).get('why', ''), (r2.get('plan'), (r2.get('box_check') or {}).get('why')))
o2 = next(b['o'] for b in box_cases if b['lab'] == '누운 종이팩 넓은 면' and abs(math.hypot(b['x'], b['y']) - 23) < 0.1
          and abs(b['y']) < 0.1 and abs(math.degrees(b['ph']) - 90) < 1)
r3, _ = run_pick(o2)
chk('3c 먼 곳(23cm)에서 똑바로는 여유 없음 → 1번째부터 꼬집기 (이유 기록)', r3.get('plan') == 'box_pinch' and '여유' in (r3.get('box_check') or {}).get('why', ''),
    (r3.get('plan'), (r3.get('box_check') or {}).get('why')))
chk('3d 그 자리에서 옆으로 다시 하기(side_retry) 기본 꺼짐', not cfg['box_grasp'].get('side_retry') and not r3.get('side_retry'))
chk('3e 어떤 경우도 기본 집기(벌림 5.1cm < 폭 5.5cm)로 안 바뀜', 'base' not in seq and r2.get('plan') != 'base')

print('== 4 실제 시험 흐름(시뮬): 실패하면 매번 초기 자세로 돌아가 다시 보고, 새로 본 위치·자세로')
for cat, (zx, zy) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (24, 0)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A.descend = app.AutoSorter.descend.__get__(A); A.descend_contact = app.AutoSorter.descend_contact.__get__(A)
A.holding = app.AutoSorter.holding.__get__(A); A.choose_policy = app.AutoSorter.choose_policy.__get__(A)
def scenario(objs_seq, n_fail, limit=90):
    """objs_seq: 관측마다 돌려줄 물체 (마지막 것을 계속). 처음 n_fail 번 내려가기 충돌 → 그다음 성공"""
    events, k = [], {'obs': 0, 'desc': 0}
    world = {'cur': [dict(o) for o in objs_seq[0]]}
    def av(cam=None):
        i = min(k['obs'], len(objs_seq) - 1); k['obs'] += 1
        if world.get('done'):
            out = [dict(o, x=14.0, y=14.0, in_zone='paper', pickable=False) for o in objs_seq[i]]
        else:
            out = [dict(o) for o in objs_seq[i]]
        events.append(('관측', i)); V.last_img = img
        return out, img
    def gp(name, *a_, **k_):
        events.append(('자세', name)); return True
    def desc(x, y, z_top, z_bot, wrist, openg, **kw):
        k['desc'] += 1
        if k['desc'] <= n_fail:
            events.append(('내려가기 충돌', None)); return 'collision'
        events.append(('내려가기', None)); return True
    def dz(cat, cc_, zc, g):
        world['done'] = True
        return {'code': 'ok', 'where': 'zone', 'z': 2, 'za': 8}
    oav, ogp, ods, odz, ofg = V.analyze_voted, A.go_pose, A.descend, A.drop_at_zone, A.confirm_arrival
    V.analyze_voted = av; A.go_pose = gp; A.descend = desc; A.drop_at_zone = dz
    A.confirm_arrival = lambda code, cat: (True, 'sim')
    cfg.update({'exam_set': 'custom', 'time_limit_s': limit}); app.exam_n = lambda: 1
    t0 = time.time(); st_ = A.start()
    while A.running and time.time() - t0 < 60: time.sleep(0.1)
    V.analyze_voted, A.go_pose, A.descend, A.drop_at_zone, A.confirm_arrival = oav, ogp, ods, odz, ofg
    tries = [h for h in A.history if h.get('event') == '시도']
    logs = [h.get('event', '') for h in A.history]
    return events, tries, logs
ob = dict(o0, category='paper', tid=None, pickable=True, in_workspace=True)
ob_moved = dict(ob, x=ob['x'] + 0.3, y=ob['y'] - 0.6)
ev, tries, logs = scenario([[ob], [ob_moved]], n_fail=2)
plans = [t.get('plan') for t in tries]
xs = [round(t.get('x0', 0), 1) for t in tries]
print('  시도:', list(zip(plans, xs, [t.get('stage') for t in tries])))
# 각 시도 사이에 '초기 자세 → 관측'이 있었나
seq_ev = [e[0] if e[0] != '자세' else '자세:' + str(e[1]) for e in ev]
idx = [i for i, e in enumerate(ev) if e[0].startswith('내려가기')]
between_ok = all(any(ev[j][0] == '자세' and ev[j][1] == app.cycle_pose_name() for j in range(a_, b_)) and
                 any(ev[j][0] == '관측' for j in range(a_, b_)) for a_, b_ in zip(idx, idx[1:]))
chk('4a 넓은 면 종이팩: 똑바로(실패) → 꼬집기(실패) → 똑바로(성공)', plans == ['box_flat', 'box_pinch', 'box_flat'] and tries[-1].get('ok'), plans)
chk('4b 시도 사이마다 초기 자세로 돌아가 다시 관측', between_ok and len(idx) == 3, seq_ev[:20])
chk('4c 2번째부터는 다시 본(밀린) 위치로', xs[0] != xs[1] and abs(xs[1] - round(ob_moved['x'], 1)) <= 0.05, xs)
chk('4d 기록: 실패 → 초기 자세로 돌아가 다시 봄 (다음: 꼬집기)', any('초기 자세로 돌아가' in l and '다음: 꼬집기' in l for l in logs), [l for l in logs if '초기 자세' in l][:2])
# 자세가 바뀌면 새 자세로 처음부터: 넓은 면 → (실패, 굴러서) 좁은 면 위
on = next(b['o'] for b in box_cases if b['lab'] == '누운 종이팩 좁은 면' and abs(math.hypot(b['x'], b['y']) - 17) < 0.1 and abs(b['y']) < 0.1)
on = dict(on, category='paper', tid=None)
ev, tries, logs = scenario([[ob], [on]], n_fail=1)
plans = [t.get('plan') for t in tries]
chk('4e 넓은 면(실패) → 다시 보니 좁은 면 위 → 새 자세 기준 1번째(똑바로)부터', plans == ['box_flat', 'box_flat'] and tries[1].get('box_check', {}).get('face') == 'narrow'
    and any('자세 바뀜' in l for l in logs), (plans, [l for l in logs if '자세 바뀜' in l]))
# 다른 물체: 누운 야쿠르트 실패 → 초기 자세 → 다시 본 방향(돌아감)으로
yk0 = next(V.obj_from_det(det('yakult', hull(lying_cyl(17, 3, R_y, H_y, math.radians(20)))), img, cal, 'top', cam, None, []) for _ in [0])
yk1 = V.obj_from_det(det('yakult', hull(lying_cyl(17.6, 3.5, R_y, H_y, math.radians(65)))), img, cal, 'top', cam, None, [])
yk0.update(category='plastic'); yk1.update(category='plastic')
ev, tries, logs = scenario([[yk0], [yk1]], n_fail=1)
w_ = [t.get('wrist') for t in tries]
idx = [i for i, e in enumerate(ev) if e[0].startswith('내려가기')]
chk('4f 누운 야쿠르트: 실패 → 초기 자세·다시 관측 → 돌아간 방향(20°→65°)에 맞춰 손목도 바뀜', len(tries) == 2 and tries[1].get('ok')
    and any(ev[j][0] == '관측' for j in range(idx[0], idx[1])) and abs((w_[0] or 0) - (w_[1] or 0)) > 30, w_)
chk('4g 원인 기록에 방향 바뀜', any('방향' in l and '돌아감' in l for l in logs), [l for l in logs if l.startswith('원인')][:2])

print('== 5 (12-07) 1번 실패하면 바로 미루고 다른 물체 먼저 → 다 해 본 뒤 다시 (포기 안 함)')
def scenario2(objs, fail_name, n_fail, limit=150):
    k = {'n': 0}
    done = set()
    tries = []
    def av(cam=None):
        V.last_img = img
        out = []
        for o in objs:
            if o['name'] in done:
                out.append(dict(o, x=14.0, y=14.0, in_zone=o['category'], pickable=False))
            else:
                out.append(dict(o))
        return out, img
    cur = {}
    def wpick(o_, place='bin', hint=None):
        tries.append(o_['name'])
        bad = o_['name'] == fail_name and tries.count(fail_name) <= n_fail
        A.log(event='시도', obj=o_['name'], ok=not bad, stage='내려가다 충돌' if bad else '완료', rid=len(tries))
        if bad:
            return {'obj': o_['name'], 'category': o_['category'], 'rid': len(tries), 'ok': False, 'stage': '내려가다 충돌', 'sec': 1, 'released': False,
                    'fail_o': {k_: o_.get(k_) for k_ in ('name', 'category', 'x', 'y', 'box')}}
        done.add(o_['name'])
        return {'obj': o_['name'], 'category': o_['category'], 'rid': len(tries), 'ok': True, 'stage': '완료', 'sec': 1, 'released': True,
                't_lift': 1.0, 'drop_move': {'code': 'ok', 'arrived': True}}
    oav, ogp, opk = V.analyze_voted, A.go_pose, A.pick_one
    V.analyze_voted = av; A.go_pose = lambda *a_, **k_: True; A.pick_one = wpick
    cfg.update({'exam_set': 'custom', 'time_limit_s': limit}); app.exam_n = lambda: len(objs)
    t0 = time.time(); A.start()
    while A.running and time.time() - t0 < 60: time.sleep(0.1)
    V.analyze_voted, A.go_pose, A.pick_one = oav, ogp, opk
    return tries, [h.get('event', '') for h in A.history]
mk = lambda nm, cat, x, y, conf: {'name': nm, 'category': cat, 'conf': conf, 'x': x, 'y': y, 'r': math.hypot(x, y), 'in_workspace': True,
                                  'pickable': True, 'box': [0, 0, 10, 10], 'u': 300, 'v': 200}
objs3 = [mk('carton', 'paper', 16.0, -6.0, 0.97), mk('yakult', 'plastic', 17.0, 4.0, 0.90), mk('vinyl_bag', 'vinyl', 20.0, 0.0, 0.85)]
tries, logs = scenario2(objs3, 'carton', 4)
print('  순서:', tries)
chk('5a 종이팩 1번 실패 → 바로 미룸 → 야쿠르트·비닐 먼저 → 다시 종이팩 (5번째에 성공)', tries[:3] == ['carton', 'yakult', 'vinyl_bag'] and tries[3:] == ['carton'] * 4, tries)
chk('5b 기록: 1번 실패 → 미룸 / 다른 물체 다 해 봄 → 미룬 물체 다시', any('1번 실패 → 미룸' in l for l in logs) and any('미룬 물체 다시' in l for l in logs),
    [l for l in logs if '미룸' in l or '미룬' in l][:3])
tries, logs = scenario2(objs3, 'carton', 7)
chk('5c 미룬 뒤에도 계속 실패 → 다시 미룸 (포기 안 함) → 시간 안에 성공', tries.count('carton') == 8 and tries[-1] == 'carton' and not any('포기' in l for l in logs), tries)

ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
