# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-07: 규칙 탭 물체 치수 (직접 잰 값) → 자세별 높이·쥐는 폭·집는 높이 · 종이팩 여유 표 · 실제 집기 계획에 반영
import sys, os, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t71')
os.makedirs(WORK + '/data_t71', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core
cfg = app.cfg; c = app.app.test_client()
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
j = c.get('/api/dims').get_json()
names = [o['name'] for o in j['objects']]
chk('1 6개 물체 모두 표에 있음', set(names) == {'yakult', 'yogurt_cup', 'carton', 'paper_ball', 'vinyl_bag', 'snack_wrapper'}, names)
car = next(o for o in j['objects'] if o['name'] == 'carton')
chk('2 종이팩 기본: 넓은 면 위 높이 4.0 · 쥐는 폭 5.5 · 집는 높이 2.0', car['poses'][1][1:4] == [4.0, 5.5, 2.0], car['poses'])
yk = next(o for o in j['objects'] if o['name'] == 'yakult')
chk('2b 야쿠르트 누운 병 기본 표시 = 높이 ≈ 지름 3.8 · 집는 높이 ≈ 1.9', abs(yk['poses'][1][1] - 3.8) < 0.15 and abs(yk['poses'][1][3] - 1.1) < 0.1, yk['poses'])
chk('2c 기본: 꺼짐 · task1', j['enabled'] is False and j['task'] == 'task1' and j['active'] is False)
chk('3 종이팩 여유 표 (거리 4개 × 방향 2)', len(j['carton']) == 4 and 'flat' in j['carton'][0]['radial'])
r = c.post('/api/dims/set', json={'name': 'carton', 'values': {'box_dims.L': 9.4, 'box_dims.W': 5.3, 'box_dims.D': 3.8}}).get_json()
car = next(o for o in c.get('/api/dims').get_json()['objects'] if o['name'] == 'carton')
chk('4 잰 값 저장 → 넓은 면 위 높이 3.8 · 쥐는 폭 5.3 · 집는 높이 1.9', r['ok'] and car['poses'][1][1:4] == [3.8, 5.3, 1.9], car['poses'])
chk('5 좁은 면 위 = 높이 5.3 · 폭 3.8 / 세움 = 높이 9.4', car['poses'][2][1:3] == [5.3, 3.8] and car['poses'][0][1] == 9.4, car['poses'])
chk('5b 저장만 하면(꺼짐) 실제 설정은 기본값 그대로 (폭 5.5)', app.class_cfg('carton')['box_dims']['W'] == 5.5 and cfg['classes']['carton']['box_dims']['W'] == 5.5)
r = c.post('/api/dims/mode', json={'enabled': True}).get_json()
chk('5c 켜기 → task1 이라 적용 (폭 5.3)', r['active'] and app.class_cfg('carton')['box_dims']['W'] == 5.3)
o = {'name': 'carton', 'x': 17.0, 'y': 0.0, 'box_face': 'wide', 'box_grip_w': 5.3, 'axis_table': 90}
_, pc = app.pose_of('carton', 1.0, 'wide')
p = app.box_plan(o, dict(app.class_cfg('carton'), height=pc['height'], grasp_z=pc['grasp_z'], round=False))
chk('6 실제 집기 계획이 잰 두께(3.8)·폭(5.3)을 씀', p and p['box_check']['height'] == 3.8 and p['box_check']['grip_w'] == 5.3, p and p['box_check'])
r = c.post('/api/dims/mode', json={'task': 'task2'}).get_json()
chk('6b task2 로 바꾸면 켜져 있어도 적용 안 함 (기본 5.5)', not r['active'] and app.class_cfg('carton')['box_dims']['W'] == 5.5)
_, pc2 = app.pose_of('carton', 1.0, 'wide')
chk('6c task2: 집기 계산도 기본값 (넓은 면 높이 4.0)', pc2['height'] == 4.0, pc2['height'])
c.post('/api/dims/mode', json={'task': 'task1'})
r = c.post('/api/dims/set', json={'name': 'carton', 'values': {'box_dims.W': 3.0}}).get_json()
chk('7 긴 변 ≥ 폭 ≥ 두께 순서 아니면 거절', not r['ok'], r.get('msg'))
r = c.post('/api/dims/set', json={'name': 'yakult', 'values': {'diameter_cm': 50}}).get_json()
chk('8 범위 밖 거절', not r['ok'])
c.post('/api/dims/mode', json={'enabled': True})
_, pl0 = app.pose_of('yakult', 2.4)
r = c.post('/api/dims/set', json={'name': 'yakult', 'values': {'height': 7.6, 'diameter_cm': 4.0}}).get_json()
_, pl = app.pose_of('yakult', 2.4)
_, pl2 = app.pose_of('yakult', 1.9)
chk('9 야쿠르트 지름 잼 → 누운 병 높이 = 4.0 · 손끝 = 가운데 2.0 − 0.8 = 1.2 (위 카메라 비율과 상관없이)', pl['height'] == 4.0 and pl['grasp_z'] == 1.2 and pl2['height'] == 4.0,
    (pl0['height'], pl['height'], pl2['height']))
r = c.post('/api/dims/set', json={'name': 'yogurt_cup', 'values': {'cup_geom.h': 5.8, 'cup_geom.flange': 7.0, 'cup_geom.rim': 5.6, 'cup_geom.bot': 4.8}}).get_json()
g = app.cup_geom('yogurt_cup')
chk('10 요거트컵: 잰 값이 컵 모양·선 컵 높이에 반영', g == {'flange': 7.0, 'h': 5.8, 'rim': 5.6, 'bot': 4.8} and app.class_cfg('yogurt_cup')['height'] == 5.8, g)
yo = next(o for o in c.get('/api/dims').get_json()['objects'] if o['name'] == 'yogurt_cup')
chk('11 표시: ✔ 잰 값 · 저장 시각', all(f['measured'] for f in yo['fields']) and yo['when'])
cfg2 = json.load(open(app.P('config.json')))
chk('12 config.json 의 obj_dims 에 저장 · classes 기본값은 그대로', cfg2['obj_dims']['values']['carton']['box_dims.W'] == 5.3 and cfg2['classes']['carton']['box_dims']['W'] == 5.5
    and 'lying_height' not in cfg2['classes']['yakult'])
c.post('/api/dims/mode', json={'enabled': False})
chk('12b 끄면 기본값으로 (야쿠르트 누운 높이 = 비율 추정)', 'lying_height' not in app.class_cfg('yakult') and app.class_cfg('carton')['box_dims']['W'] == 5.5)
r = c.post('/api/dims/clear', json={'name': 'carton'}).get_json()
chk('12c 잰 값 지우기', r['ok'] and 'carton' not in (cfg['obj_dims'].get('values') or {}))
# 예전(12-07 첫판) 방식으로 classes 에 바로 쓴 값 → obj_dims 로 옮기고 기본값 복원
import core as _core
cp = json.load(open(app.P('config.json')))
cp['classes']['carton']['box_dims']['W'] = 5.2; cp['classes']['carton']['dims_measured'] = {'W': True, '_when': '12-07 01:05'}
cp['classes']['yakult'].update(diameter_cm=4.1, lying_height=4.1, lying_grasp_z=2.05, dims_measured={'diameter_cm': True})
cp.pop('dims_v2', None); cp['obj_dims'] = {'enabled': False, 'values': {}, 'when': {}}
json.dump(cp, open(app.P('config.json'), 'w'))
C2 = _core.Config()
chk('12d 예전 방식 값 옮김: classes 는 기본값 · obj_dims 에 잰 값', C2['classes']['carton']['box_dims']['W'] == 5.5 and C2['obj_dims']['values']['carton']['box_dims.W'] == 5.2
    and C2['classes']['yakult']['diameter_cm'] == 3.8 and 'lying_height' not in C2['classes']['yakult'] and C2['obj_dims']['values']['yakult']['diameter_cm'] == 4.1,
    (C2['obj_dims'], C2['classes']['yakult']))
h = open(os.path.join(ROOT, 'static/index.html'), encoding='utf-8').read()
chk('13 규칙 탭에 치수 카드 · 켜기/끄기 · task 선택 (실시간 탭에도)', 'id="dims_card"' in h and 'loadDims()' in h and 'id="dm_tg"' in h and 'id="ex_task"' in h)
rr = c.get('/api/rules').get_json()
paths = [x['path'] for x in rr['rules']]
chk('14 규칙 탭: 과제 선택 · 물체 치수 켜기 · LLM task1/task2', all(p in paths for p in ('task', 'obj_dims.enabled', 'llm_assist.task1', 'llm_assist.task2')), [p for p in paths if 'task' in p or 'dims' in p])
r = c.post('/api/rules/set', json={'path': 'task', 'value': 'task2'}).get_json()
chk('15 규칙 탭에서 task2 로 바꾸기', r['ok'] and cfg['task'] == 'task2' and c.get('/api/state').get_json()['auto'].get('task') == 'task2')
r = c.post('/api/rules/set', json={'path': 'task', 'value': 'task3'}).get_json()
chk('16 없는 과제 거절', not r['ok'])
ok = all(res.values()); print(f'\n{sum(res.values())}/{len(res)} PASS'); sys.stdout.flush(); os._exit(0 if ok else 1)
