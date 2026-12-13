# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01: 다시 본 화면으로 확인된 성공만 '옮긴 것'으로 셈 / 못 집었는데 완료 → 실패로 고침 / 재질별 남은 개수
import sys, os, time, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t59')
os.makedirs(WORK + '/data_t59', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; V = app.vision; A = app.auto
V.enabled = False
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cfg.update({'exam_set': 'full', 'exam_set_auto': False})
A.history = []; A.done = 0; A._done_list = []; A._done_names = set(); V.run_placed = A._done_list
def ob(nm, x, y, **kw):
    return {'name': nm, 'category': app.category_of(nm), 'conf': 0.9, 'x': x, 'y': y, **kw}
def attempt(nm, x0, y0, rid):
    rec = {'obj': nm, 'category': app.category_of(nm), 'x0': x0, 'y0': y0, 'rid': rid, 'ok': True, 'stage': '완료'}
    A.done += 1
    A.log(event='시도', **rec)
    return {'name': nm, 'category': rec['category'], 'x0': x0, 'y0': y0, 'rec': rec, 'zone_before': []}
print('== ① 못 집었는데 완료 → 다시 본 화면에서 제자리 → 실패로 고침, 옮긴 것으로 안 셈')
v = attempt('vinyl_bag', 16.0, 5.0, 1)
A.verify_place(v, [ob('vinyl_bag', 16.2, 5.1), ob('carton', 12, -8)])
h = [x for x in A.history if x.get('event') == '시도' and x.get('rid') == 1][0]
chk('1 기록의 ✅ 완료 → ❌ 못 집음', h['ok'] is False and '못 집음' in h['stage'], h.get('stage'))
chk('2 완료 수 되돌림 + 옮긴 목록에 없음 + 남은 비닐 2', A.done == 0 and A._done_list == [] and A.remaining_by_material()['vinyl'] == 2, (A.done, A._done_list, A.remaining_by_material()))
print('== ② 옆으로 5cm 밀리기만 함 → 실패')
v = attempt('vinyl_bag', 16.0, 5.0, 2)
A.verify_place(v, [ob('vinyl_bag', 19.5, 8.5)])
h = [x for x in A.history if x.get('event') == '시도' and x.get('rid') == 2][0]
chk('3 밀리기만 → 실패로 고침', h['ok'] is False and '밀리' in h['stage'] and A._done_list == [], h.get('stage'))
print('== ③ 맞는 색종이 안에 보임 → 성공 확인, 비닐 하나 지움')
v = attempt('vinyl_bag', 16.0, 5.0, 3)
A.verify_place(v, [ob('vinyl_bag', 14.0, -14.0, in_zone='vinyl')])
chk('4 성공 확인 → 옮긴 목록 [vinyl_bag], 남은 재질 종이 2 · 비닐 1 · 플라스틱 2', A._done_list == ['vinyl_bag'] and A.remaining_by_material() == {'paper': 2, 'vinyl': 1, 'plastic': 2},
    (A._done_list, A.remaining_text()))
chk('5 기록에 "성공 확인 … 남은 재질: 종이 2 · 비닐 1 · 플라스틱 2"', any('남은 재질: 종이 2 · 비닐 1 · 플라스틱 2' in (x.get('event') or '') for x in A.history))
print('== ④ 색종이 안에서 안 보이지만 원래 자리는 비었음')
v = attempt('yakult', 20.0, -3.0, 4)
A._unseen_pending = []
A.verify_place(v, [ob('carton', 12, -8)])
chk('6a 들기·도착 확인 없는 시도 → 완료로 안 셈 (보류)', A._done_list == ['vinyl_bag'] and len(A._unseen_pending) == 1, (A._done_list, len(A._unseen_pending)))
A._reconcile_unseen([ob('carton', 12, -8), ob('yakult', 14, 16, in_zone='plastic')])
chk('6b 다음 관측에서 플라스틱 색종이 안에 보임 → 그때 완료', A._done_list == ['vinyl_bag', 'yakult'] and not A._unseen_pending and A.remaining_by_material()['plastic'] == 1,
    (A._done_list, A.remaining_text()))
v = attempt('paper_ball', 18.0, 6.0, 41)
v['rec'].update(t_lift=5.0, drop_move={'code': 'ok', 'arrived': True, 'confirmed_by': '각도'})
A.verify_place(v, [ob('carton', 12, -8)])
chk('6c 들기·색종이 도착 확인된 시도 + 원래 자리 빔 → 완료 (색종이 안 인식만 놓침)', A._done_list[-1] == 'paper_ball', A._done_list)
A._done_list.remove('paper_ball')
print('== ⑤ 소거법: 거짓 완료가 이름을 바꾸던 문제')
img = np.zeros((480, 640, 3), np.uint8)
app.detector.detect = lambda im, conf=None, cam='?', src=None: []
V.zoom_detect = lambda *a, **k: []
mk = lambda nm, conf, u: {'name': nm, 'category': app.category_of(nm), 'conf': conf, 'x': 16.0, 'y': (u - 320) / 12, 'u': u, 'v': 240,
                          'box': [u - 20, 220, u + 20, 260], 'aspect': 1.3, 'xy0': [16.0, 0], 'in_workspace': True}
# 책상 위: 진짜 비닐이 과자봉지(0.55)로 잘못 보임 + 진짜 과자봉지(0.8). 비닐은 아직 못 집었음
table = lambda: [mk('carton', 0.9, 100), mk('paper_ball', 0.85, 160), mk('snack_wrapper', 0.55, 250), mk('snack_wrapper', 0.8, 330),
                 mk('yakult', 0.9, 400), mk('yogurt_cup', 0.85, 480)]
V.run_placed = ['vinyl_bag']                     # 예전: 못 집은 비닐이 '옮김'으로 들어간 경우 → 비닐 자리가 이미 찬 것으로
objs = table(); V.assign_names(objs, img, True)
old_names = [o['name'] for o in objs]
V.run_placed = []                                # 지금: 확인 전에는 안 셈
objs = table(); V.assign_names(objs, img, True)
chk('7 예전: 과자봉지 2개가 그대로 (소거법 막힘) / 지금: 덜 확실한 쪽이 비닐로', old_names.count('snack_wrapper') == 2 and objs[2]['name'] == 'vinyl_bag',
    (old_names[2:4], [o['name'] for o in objs][2:4]))
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
