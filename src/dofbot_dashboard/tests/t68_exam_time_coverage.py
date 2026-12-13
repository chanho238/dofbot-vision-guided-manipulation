# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-02: 세트별 제한 시간 · 물체/자세/칸별 시간 기록 · 경우의 수 지도 · 기록으로 순서 조정 · 빈 칸 채우기 배치 · 탭 구성
import sys, os, time, math, re
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t68')
os.makedirs(WORK + '/data_t68', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; A = app.auto; V = app.vision; arm = app.arm; c = app.app.test_client()
V.enabled = False
arm.set_enabled(True)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)

print('== 1 제한 시간')
A.mock = False
_en = app.exam_n
app.exam_n = lambda: 3; chk('1a small 3개 → 180초', A.limit() == 180, A.limit())
app.exam_n = lambda: 6; chk('1b full 6개 → 360초', A.limit() == 360, A.limit())
cfg.update({'exam_time': dict(cfg['exam_time'], enabled=False)}); chk('1c 끄면 time_limit_s', A.limit() == float(cfg['time_limit_s']))
cfg.update({'exam_time': dict(cfg['exam_time'], enabled=True)})
app.exam_n = _en
pf = c.get('/api/preflight').get_json() if 'preflight' in str(app.app.url_map) else None
if pf:
    row = next((r for r in pf.get('items', pf.get('rows', [])) if r.get('name') == '시간 제한'), None)
    chk('1d 자체 점검: small 180 · full 360 → ok', row is None or row.get('status') == 'ok', row)

print('== 2 자세·칸')
chk('2a 선 야쿠르트', app.exam_pose({'name': 'yakult', 'lying': False}) == 'standing')
chk('2b 누운 요거트', app.exam_pose({'name': 'yogurt_cup', 'lying': True}) == 'lying')
chk('2c 뒤집힌 요거트', app.exam_pose({'name': 'yogurt_cup', 'lying': False, 'cup': {'kind': 'inverted'}}) == 'inverted')
chk('2d 누운 우유갑 넓은 면', app.exam_pose({'name': 'carton', 'lying': True, 'box_face': 'wide'}) == 'wide')
chk('2e 비닐 = any', app.exam_pose({'name': 'vinyl_bag'}) == 'any')
cells = [app.exam_cell(11, 8), app.exam_cell(17, 0), app.exam_cell(22, -12)]
chk('2f 가까움·왼쪽=0 / 중간·가운데=4 / 멀리·오른쪽=8', cells == [0, 4, 8], cells)
chk('2g 9칸 이름', app.cell_ko(4) == '중간·가운데')

print('== 3 기록 · 확인 갱신')
A.run_id = 'R1'; A.dry_run = False; A.mode = 'auto'; A.mock = False
A.t0_mono = time.monotonic() - 12
rec = {'obj': 'yakult', 'category': 'plastic', 'x0': 17.0, 'y0': 0.0, 'rid': 7, 'ok': True, 'stage': '완료', 'sec': 9.4,
       'exam_pose': 'standing', 'cell': 4}
A.history = []
A._finish(rec, time.time() - 9.4) if A._finish.__code__.co_argcount >= 3 else A._finish(rec)
L = app.exam_stats_load()
chk('3a 시도 기록 (물체·자세·칸·시간)', len(L) == 1 and L[0]['obj'] == 'yakult' and L[0]['pose'] == 'standing' and L[0]['cell'] == 4 and L[0]['sec'] is not None, L)
app.exam_stats_update('R1', 7, confirmed=True)
chk('3b 색종이 확인 → confirmed', app.exam_stats_load()[0]['confirmed'] is True)
js = c.get('/api/exam_stats?mode=all').get_json()
chk('3c 이번 판 표에 나옴', len(js['current']) == 1 and js['current'][0]['cell_ko'] == '중간·가운데', js['current'])
chk('3d 지도: 칸 4 = 1/1', next(cb for cb in js['combos'] if cb['obj'] == 'yakult' and cb['pose'] == 'standing')['cells'][4] == {'n': 1, 'k': 1, 'sec': js['combos'][0]['cells'][4]['sec']})
chk('3e 전체 경우 수 = (2+3+3+1+1+1)×9 = 99', js['total'] == 99, js['total'])
chk('3f 할 일 목록에 안 해 본 경우', js['todo_n'] == 98, js['todo_n'])

print('== 5 빈 칸 채우기 배치')
for cat, (zx, zy) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (24, 0)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
j = c.post('/api/mock/new', json={'source': 'coverage', 'n': 3, 'seed': 5}).get_json()
lay = j.get('layout') or []
chk('5a 배치 3개 · 자세 안내 포함', j.get('ok') and len(lay) == 3 and all(i.get('pose_hint') for i in lay), j.get('msg'))
chk('5b 각 물체가 고른 칸 안에', all(app.cell_ko(app.exam_cell(i['x'], i['y'])) == i['cell_ko'] for i in lay), [(i['x'], i['y'], i['cell_ko']) for i in lay])
chk('5c 서로 7cm 이상 떨어짐', all(math.hypot(a['x'] - b['x'], a['y'] - b['y']) >= 7 for k, a in enumerate(lay) for b in lay[k + 1:]))
A.mock = True; app.MOCK['layout'] = lay
chk('5d 모의 시험 3개 → 180초', A.limit() == 180)
A.mock = False

print('== 6 기록 지우기 · 화면 구성')
r = c.post('/api/exam_stats/clear').get_json()
chk('6a 지우기 (백업 남김)', r['ok'] and app.exam_stats_load() == [] and any(f.startswith('exam_stats_backup') for f in os.listdir(WORK + '/data_t68')))
h = open(os.path.join(ROOT, 'static/index.html'), encoding='utf-8').read()
tabs = re.findall(r'data-tab="([^"]+)"', h)
chk('6b 첫 탭 = 실시간·자동, 둘째 = 시험 준비', tabs[:3] == ['실시간·자동', '시험 준비', '규칙'], tabs)
chk('6c 큰 타이머 · 물체별 시간 표 · 경우의 수 지도', all(k in h for k in ('id="a_tt"', 'id="rt_list"', 'id="cv_tab"', 'id="cv_svg"')))
s = c.get('/api/state').get_json()
chk('6d 상태 API 정상', 'auto' in s)

ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
