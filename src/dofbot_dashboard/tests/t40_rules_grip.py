# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t40')
os.makedirs(WORK + '/data_t40', exist_ok=True)
json.dump({'grasp_rules': {'open_width_cm': 5.0, 'finger_len_cm': 3.5}, 'classes': {'yakult': {'category': 'plastic', 'height': 9.0, 'grasp_z': 5.0, 'round': True, 'grip_close': 145}},
           'center_h_frac': 0.5}, open(WORK + '/data_t40/config.json', 'w'))
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
print('== 그리퍼 표 (공식 URDF) · 치수 마이그레이션')
w40, l40 = core.grip_geom(40); w60, l60 = core.grip_geom(60)
chk('1 최대 폭 5.86cm (공식 6cm), 60°에서 5.09cm', abs(core.grip_geom(0)[0] - 5.86) < 1e-6 and abs(w60 - 5.09) < 1e-6, (w40, w60))
chk('2 열수록 손가락이 짧아짐 (평행 링크)', l40 < l60 < core.grip_geom(120)[1], (l40, l60))
chk('3 폭 → 서보각 역변환', abs(core.grip_geom(core.grip_servo_for_width(4.0))[0] - 4.0) < 0.02)
chk('4 예전 기본값(5.0/3.5) → 자동(None)', cfg['grasp_rules']['open_width_cm'] is None and cfg['grasp_rules']['finger_len_cm'] is None)
chk('5 야쿠르트 9cm → 7.5cm, 집는 높이 5 → 4.5', cfg['classes']['yakult']['height'] == 7.5 and cfg['classes']['yakult']['grasp_z'] == 4.5)
chk('6 중심 높이 비율 0.5 → 0.6', cfg['center_h_frac'] == 0.6)
cfg.update({'grasp_rules': {'open_width_cm': 4.6}})
chk('7 직접 잰 값은 그대로 씀', core.open_width_cm(cfg) == 4.6 and abs(core.finger_len_cm(cfg) - core.grip_geom(cfg['gripper_open'])[1]) < 1e-6)
cfg.update({'grasp_rules': {'open_width_cm': None}})
print('== 규칙 탭')
paths_ok = [p for _, p, *_ in app.RULES if app.cfg_path(p, '__none__') == '__none__']
chk('8 모든 규칙 경로가 설정에 있음', not paths_ok, paths_ok)
before = {p: app.cfg_path(p) for _, p, *_ in app.RULES}
app.rules_preset('exam')
st = app.rules_state()
chk('9 시험 모드: 권장값 모두 적용', all(r['is_exam'] for r in st['rules']) and st['exam_mode'])
chk('10 시험 모드 값: 빈손 판정 off, 도착 확인 끔, ACT 끔', cfg['grasp_verify']['mode'] == 'off' and not app.rule('arrive_check') and not app.rule('act'))
cfg.update({'collision_detect': False, 'rules': {'pick_collision': True}})
chk('11 충돌 전체 스위치가 꺼지면 집기 충돌 규칙도 꺼짐', not app.rule('pick_collision'))
cfg.update({'collision_detect': True})
app.rules_preset('restore')
after = {p: app.cfg_path(p) for _, p, *_ in app.RULES}
chk('12 되돌리기: 시험 모드 전 값', after == {**before, 'rules.pick_collision': after['rules.pick_collision']} and not cfg.get('exam_mode'),
    [k for k in before if before[k] != after[k]])
c = app.app.test_client()
r = c.post('/api/rules/set', json={'path': 'release.lift_cm', 'value': 6}).get_json()
chk('13 규칙 API: 숫자 저장', r['ok'] and cfg['release']['lift_cm'] == 6.0)
r = c.post('/api/rules/set', json={'path': 'grasp_verify.mode', 'value': 'nope'}).get_json()
chk('14 규칙 API: 없는 선택지 거절', not r['ok'])
r = c.post('/api/rules/set', json={'path': 'model_path', 'value': 'x'}).get_json()
chk('15 규칙 API: 목록에 없는 설정은 못 바꿈', not r['ok'])
st = c.get('/api/state').get_json()
chk('16 상태에 시험 운영 값', 'exam_mode' in st and st['release']['lift_cm'] == 6.0 and 'zone_teach' in st)
print('== 모의 시험 물체 고르기')
r = c.post('/api/mock/new', json={'source': 'small', 'seed': 7}).get_json()
mats = sorted(app.category_of(it['name']) for it in r.get('layout', []))
want = sorted({app.category_of(c) for c in cfg['classes']})      # 이 시험 설정은 classes 를 야쿠르트만 저장 (덮어쓰기)
chk('17 small 세트: 재질별 1개', r['ok'] and mats == want, ([it['name'] for it in r.get('layout', [])], want))
r2 = c.post('/api/mock/new', json={'source': 'small', 'seed': 7}).get_json()
chk('18 같은 seed → 같은 물체', [it['name'] for it in r2['layout']] == [it['name'] for it in r['layout']])
r = c.post('/api/mock/new', json={'names': 'yakult, carton, vinyl_bag', 'seed': 3}).get_json()
chk('19 직접 고르기: 그 물체만 그 수만큼', sorted(it['name'] for it in r['layout']) == ['carton', 'vinyl_bag', 'yakult'], [it['name'] for it in r['layout']])
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
