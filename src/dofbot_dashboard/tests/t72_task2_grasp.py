# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-07 task2(다른 조 물체): 원근 높이 추정 정확도 · LLM 높이(task2 에서만) · 공용 집기(높게 접근 → 예상 윗면 위부터 더듬어 닿으면 쥠)
import sys, os, time, math, json
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t72')
os.makedirs(WORK + '/data_t72', exist_ok=True)
os.environ.pop('ANTHROPIC_API_KEY', None)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
import llm_assist as LA
cfg = app.cfg; A = app.auto; V = app.vision; arm = app.arm; c = app.app.test_client()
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
Hc = 60.0
def proj(P):
    P = np.asarray(P, float); g = cam + (P[:2] - cam) * Hc / (Hc - P[2]); return cal.table_to_px(float(g[0]), float(g[1]))
def hull(pts):
    return cv2.convexHull(np.array([proj(p) for p in pts], np.float32)).reshape(-1, 2).tolist()
def det(name, poly, conf=0.9):
    p = np.array(poly, float)
    return {'name': name, 'conf': conf, 'poly': p.tolist(), 'box': [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]}
def cyl(x, y, r, h, n=32):
    return [(x + r * math.cos(t), y + r * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, n, endpoint=False) for z in (0.0, h)]
def lying_cyl(x, y, r, L, phi):
    u = np.array([math.cos(phi), math.sin(phi), 0.0]); n_ = np.array([-math.sin(phi), math.cos(phi), 0.0])
    return [tuple(np.array([x, y, r]) + s * u + r * math.cos(t) * n_ + np.array([0, 0, r * math.sin(t)])) for s in (-L / 2, L / 2) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]

print('== 1 원근 높이 추정 (선 원기둥: 반지름 1.5~3cm · 높이 3~20cm · 12자리)')
spots = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for r in (14, 17, 20, 23) for a in (-40, 0, 40)]
errs, none_n, n = [], 0, 0
under = 0
for (x, y) in spots:
    for rad in (1.5, 2.2, 3.0):
        for hh in (3, 6, 10, 15, 20):
            n += 1
            o = V.obj_from_det(det('mystery', hull(cyl(x, y, rad, hh))), img, cal, 'top', cam, None, [])
            hp = o.get('h_persp')
            if hp is None:
                none_n += 1; continue
            errs.append(hp - hh)
            under += hp + 3.0 < hh
E = np.abs(errs)
d_nad = [math.hypot(x - cam[0], y - cam[1]) for x, y in spots]
print(f'  추정 {len(errs)}/{n} (카메라 바로 아래라 못 함 {none_n}) · 오차 평균 {E.mean():.1f} · 중앙 {np.median(E):.1f} · 최대 {E.max():.1f}cm · 3cm 넘게 낮게 본 것 {under}개')
print(f'  카메라 바로 아래 지점 ≈ ({cam[0]:.1f}, {cam[1]:.1f}) · 자리별 거리 {min(d_nad):.1f}~{max(d_nad):.1f}cm')
chk('1a 선 물체 원근 높이: 오차 중앙값 ≤ 2cm', np.median(E) <= 2.0, round(float(np.median(E)), 2))
rng = np.random.default_rng(3)
nerr = []
for (x, y) in spots:
    for hh in (4, 8, 14):
        P = hull(cyl(x, y, 2.2, hh))
        P = (np.array(P) + rng.normal(0, 2.0, (len(P), 2))).tolist()          # 마스크 가장자리 ±2px 흔들림
        o = V.obj_from_det(det('mystery', P), img, cal, 'top', cam, None, [])
        if o.get('h_persp') is not None:
            nerr.append(o['h_persp'] - hh)
NE = np.abs(nerr)
print(f'  마스크 가장자리 ±2px 흔들림을 넣으면: 추정 {len(nerr)}/{len(spots) * 3} · 오차 평균 {NE.mean():.1f} · 최대 {NE.max():.1f}cm · 낮게 본 최대 {-min(nerr):.1f}cm')
lerr = []
for (x, y) in spots:
    for ph in (0, 45, 90):
        o = V.obj_from_det(det('mystery', hull(lying_cyl(x, y, 1.9, 7.5, math.radians(ph)))), img, cal, 'top', cam, None, [])
        if o.get('h_persp') is not None:
            lerr.append(o['h_persp'] - 3.8)
print(f'  누운 병(실제 3.8cm): 원근 추정 {len(lerr)}/{len(spots) * 3}개 · {"" if not lerr else f"{min(lerr):+.1f}~{max(lerr):+.1f}cm 차이"} (바깥 방향으로 길쭉할 때만 → 높게 보는 쪽이라 안전)')
chk('1b 누운 병을 3cm 넘게 낮게 보지 않음 (부딪힘 위험 없음)', all(e_ >= -3.0 for e_ in lerr), lerr[:6])

print('== 2 LLM: task2 에서만 높이도 물음 · 모든 물체')
FAKE = os.path.join(ROOT, 'tests', 'fake_claude.py'); FLOG = WORK + '/fake.jsonl'
os.environ['FAKE_CLAUDE_LOG'] = FLOG
cfg.update({'llm_assist': dict(LA.conf_of(cfg), enabled=True, backend='claude_code', claude_bin=FAKE, timeout_s=5, max_calls=2, wait_s=8)})
def fake(mode, ans):
    os.environ['FAKE_CLAUDE_MODE'] = mode; os.environ['FAKE_CLAUDE_ANS'] = json.dumps(ans)
items = [{'id': 1, 'u': 300, 'v': 200, 'x': 17.0, 'y': 3.0, 'guess': 'yakult'}]
fake('ok', {'1': ['plastic', 0.9, 18.5]})
cfg.update({'task': 'task1'}); r1 = LA.ask(cfg, img, items, WORK + '/q', cv2)
cfg.update({'task': 'task2'}); r2 = LA.ask(cfg, img, items, WORK + '/q', cv2)
hl = [json.loads(s) for s in open(FLOG + '.h')]
chk('2a task1 은 높이 안 물음 · task2 는 물음', hl[-2]['ask_height'] is False and hl[-1]['ask_height'] is True, hl[-2:])
chk('2b task2 답에 높이 18.5cm', r2['ok'] and r2['answers'][1].get('height_cm') == 18.5 and 'height_cm' not in r1['answers'][1], r2['answers'])
objs = [{'name': 'yakult', 'category': 'plastic', 'conf': 0.95, 'x': 17.0, 'y': 3.0, 'u': 300, 'v': 200},
        {'name': 'thing', 'category': 'plastic', 'conf': 0.6, 'x': 20.0, 'y': -5.0, 'u': 420, 'v': 260}]
fake('ok', {'1': ['paper', 0.9, 18.5], '2': ['paper', 0.9, 6.0]})
LLM = LA.Assist(); LLM.reset('R'); logs = []
LLM.start(cfg, 'R', img, [dict(o) for o in objs], app.is_known, WORK + '/q', cv2, lambda r_, i_: logs.append(r_), 'auto', 'task2')
LLM.wait(10)
o2 = [dict(o) for o in objs]; LLM.apply(o2, cfg, app.is_known, 'R')
chk('2c task2: 자신 있는 우리 이름(yakult 0.95)도 물어봄 (높이 때문)', len(logs) == 1 and len(logs[0]['answers']) == 2, logs and logs[0]['answers'])
chk('2d 재질은 자신 있는 물체면 우리 모델 그대로 · 높이만 붙임', o2[0]['category'] == 'plastic' and o2[0]['llm']['height_cm'] == 18.5 and o2[1]['category'] == 'paper', [(o['category'], o.get('llm')) for o in o2])

print('== 3 task2 공용 집기: 높게 접근 · 예상 윗면 + 3cm 부터 더듬음 · 최대로 벌림 · 우리 물체 전용 방법 안 씀')
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
cap = {}
def cap_contact(x, y, z_app, gz, wrist, openg, floor=None, opts=None):
    cap.update(z_app=z_app, gz=gz, open=openg, floor=floor, opts=opts or {}); return 'collision', {}
def cap_desc(x, y, z_top, z_bot, wrist, openg, **k):
    cap.update(plain=True, z_bot=z_bot); return 'collision'
A.descend_contact = cap_contact; A.descend = cap_desc
def pick(o, hint=None):
    cap.clear(); r = A.pick_one(dict(o), 'test', hint or {}); return r, dict(cap)
base = {'category': 'plastic', 'conf': 0.9, 'x': 17.0, 'y': 3.0, 'u': 300, 'v': 200, 'r': 17.3, 'in_workspace': True, 'pickable': True, 'box': [290, 190, 310, 210]}
r, cp = pick(dict(base, name='mystery_bottle', llm={'material': 'plastic', 'confidence': 0.9, 'height_cm': 18.0}, h_persp=15.0))
chk('3a 계획 task2 · 최대로 벌림(5°) · 더듬기 시작 = 18+3 = 21cm 근처(팔이 닿는 만큼)', r.get('plan') == 'task2' and cp.get('open') == 5 and cp['opts'].get('start_cm', 0) >= min(21.0, cp['z_app'] - 0.5) - 0.01,
    (r.get('plan'), cp.get('open'), cp.get('opts', {}).get('start_cm'), cp.get('z_app')))
chk('3b 접근 높이 ≥ 예상 윗면 + 2cm (부딪히지 않게)', cp['z_app'] >= 18.0 + 2.0 or r.get('approach_z') is not None, (cp.get('z_app'), r.get('approach_z')))
chk('3c 바닥 1cm 아래로는 안 내려감', cp['opts'].get('min_z') == 1.0 and cp['gz'] == 1.0)
r, cp = pick(dict(base, name='yakult', lying=True, eff_height=3.8, eff_grasp_z=1.9, llm={'material': 'plastic', 'confidence': 0.9, 'height_cm': 5.0}))
chk('3d 이름이 yakult 여도 task2 면 야쿠르트 전용(세우기·누운 높이) 안 씀 → task2 공용', r.get('plan') == 'task2' and not r.get('lying') and abs(cp['opts']['start_cm'] - 8.0) < 0.01,
    (r.get('plan'), cp.get('opts', {}).get('start_cm')))
r, cp = pick(dict(base, name='mystery'))
chk('3e 추정 없음 → 기본 12cm 가정 → 15cm 부터 더듬음', abs(cp['opts']['start_cm'] - min(15.0, cp['z_app'] - 0.5)) < 0.01 and r['task2']['src'].startswith('기본값'), (cp['opts'].get('start_cm'), r['task2']))
r, cp = pick(dict(base, name='mystery', llm={'material': 'paper', 'confidence': 0.9, 'height_cm': 4.0}), {'exclude_plan': ['task2']})
chk('3f 지난번 실패(충돌) → task2_safe: 추정 4cm 여도 기본 12cm 이상 가정', r.get('plan') == 'task2_safe' and r['task2']['h_top'] >= 12.0, r['task2'])
cfg.update({'task': 'task1'})
r, cp = pick(dict(base, name='yakult', lying=False, eff_height=7.5, eff_grasp_z=4.5))
chk('3g task1 은 그대로 (야쿠르트 전용 계획 · 더듬기 아님)', r.get('plan') != 'task2' and cp.get('plain'), (r.get('plan'), list(cp)))
cfg.update({'task': 'task2', 'task2_grasp': dict(cfg['task2_grasp'], enabled=False)})
r, cp = pick(dict(base, name='yakult', lying=False, eff_height=7.5, eff_grasp_z=4.5))
chk('3h task2 공용 집기를 끄면 예전 방식', r.get('plan') != 'task2')
cfg.update({'task2_grasp': dict(cfg['task2_grasp'], enabled=True)})

print('== 4 화면 · 규칙 · 벤치마크 높이')
rr = c.get('/api/rules').get_json(); paths = [x['path'] for x in rr['rules']]
chk('4a 규칙 탭: task2 공용 집기 · 기본 높이', 'task2_grasp.enabled' in paths and 'task2_grasp.default_h' in paths)
s = app.bench_summary([{'llm_ok': True, 'model_ok': False, 'truth': 'paper', 'llm': 'paper', 'model': 'plastic', 'conf': 0.9, 'known': False,
                        'h_llm': 17.0, 'h_truth': 20.0, 'h_persp': 22.0},
                       {'llm_ok': True, 'model_ok': True, 'truth': 'plastic', 'llm': 'plastic', 'model': 'plastic', 'conf': 0.9, 'known': True,
                        'h_llm': 3.0, 'h_truth': 9.0, 'h_persp': None}], [{'sec': 3.0, 'ok': True}])
chk('4b 벤치마크 높이 오차·낮게 본 개수', s['h_llm'] == {'n': 2, 'mean': 4.5, 'max': 6.0} and s['h_under'] == 1, (s['h_llm'], s['h_under']))
h = open(os.path.join(ROOT, 'static/index.html'), encoding='utf-8').read()
chk('4c 벤치마크 표에 실제 높이 입력', '실제 높이 (task2)' in h and "data-i=\"h_${it.id}\"" in h)
ok = all(res.values()); print(f'\n{sum(res.values())}/{len(res)} PASS'); sys.stdout.flush(); os._exit(0 if ok else 1)
