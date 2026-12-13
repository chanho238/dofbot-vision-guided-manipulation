# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t46')
os.makedirs(WORK + '/data_t46', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; V = app.vision
V.enabled = False
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
img = np.zeros((480, 640, 3), np.uint8)
mk = lambda nm, conf, u, **kw: {'name': nm, 'category': app.category_of(nm), 'conf': conf, 'x': 16.0, 'y': (u - 320) / 12, 'u': u, 'v': 240,
                                'box': [u - 20, 220, u + 20, 260], 'aspect': 1.3, 'xy0': [16.0, 0], 'in_workspace': True, **kw}
LOW = []
app.detector.detect = lambda im, conf=None, cam='?', src=None: [dict(d) for d in LOW]
V.zoom_detect = lambda *a, **k: []
names = lambda objs: [o['name'] for o in objs]
print('== full 세트 (서로 다른 6종류)')
cfg.update({'exam_set': 'full'})
LOW[:] = [{'name': 'yogurt_cup', 'conf': 0.55, 'box': [380, 220, 420, 260], 'alt': [{'name': 'paper_ball', 'conf': 0.31}, {'name': 'carton', 'conf': 0.12}]}]
objs = [mk('yogurt_cup', 0.9, 200), mk('yogurt_cup', 0.55, 400), mk('carton', 0.9, 100), mk('snack_wrapper', 0.8, 160), mk('vinyl_bag', 0.8, 250), mk('yakult', 0.8, 520)]
ch = V.assign_names(objs, img)
chk('1 요플레 2개: 신뢰도 높은 쪽 유지, 낮은 쪽은 그 자리 다음 신뢰도 이름(종이공 0.31)', names(objs)[:2] == ['yogurt_cup', 'paper_ball'] and len(ch) == 1, names(objs))
LOW[:] = []
objs = [mk('carton', 0.95, 100), mk('carton', 0.6, 400), mk('snack_wrapper', 0.8, 160), mk('vinyl_bag', 0.8, 250), mk('yakult', 0.8, 520), mk('yogurt_cup', 0.8, 200)]
V.assign_names(objs, img)
chk('2 근거가 없어도 남은 이름이 하나면 그 이름 (소거법: 종이공)', objs[1]['name'] == 'paper_ball' and '소거법' in objs[1]['dup_fix']['by'], objs[1].get('dup_fix'))
LOW[:] = [{'name': 'carton', 'conf': 0.5, 'box': [380, 220, 420, 260], 'alt': [{'name': 'yakult', 'conf': 0.2}]},
          {'name': 'carton', 'conf': 0.45, 'box': [480, 220, 520, 260], 'alt': [{'name': 'yogurt_cup', 'conf': 0.3}]}]
objs = [mk('carton', 0.95, 100), mk('carton', 0.6, 400), mk('carton', 0.5, 500), mk('snack_wrapper', 0.8, 160), mk('vinyl_bag', 0.8, 250), mk('paper_ball', 0.8, 200)]
V.assign_names(objs, img)
chk('3 종이팩 3개: 확실한 것(0.95) 유지, 나머지는 각자 다음 신뢰도 이름 (야쿠르트·요플레)', names(objs)[:3] == ['carton', 'yakult', 'yogurt_cup'], names(objs))
print('== small 세트 (재질별 1개)')
cfg.update({'exam_set': 'small'})
LOW[:] = [{'name': 'vinyl_bag', 'conf': 0.55, 'box': [380, 220, 420, 260], 'alt': [{'name': 'yogurt_cup', 'conf': 0.25}]}]
objs = [mk('paper_ball', 0.85, 150), mk('vinyl_bag', 0.8, 250), mk('vinyl_bag', 0.55, 400)]
V.assign_names(objs, img)
chk('4 비닐 2개 + 플라스틱 없음 → 덜 확실한 비닐이 플라스틱(요플레 0.25)', [o['category'] for o in objs] == ['paper', 'vinyl', 'plastic'] and objs[2]['name'] == 'yogurt_cup', names(objs))
print('== small 세트: 과자·비닐·종이 같은 조합은 없음 (재질별 1개)')
cfg.update({'exam_set': 'small'})
LOW[:] = []
objs = [mk('paper_ball', 0.85, 150), mk('snack_wrapper', 0.7, 250), mk('vinyl_bag', 0.55, 400)]
V.assign_names(objs, img)
chk('5 종이 + 비닐 2개로 보임 → 덜 확실한 비닐이 남은 플라스틱 자리 (소거법)', [o['category'] for o in objs] == ['paper', 'vinyl', 'plastic'], names(objs))
objs = [mk('paper_ball', 0.85, 150), mk('snack_wrapper', 0.7, 250), mk('yakult', 0.45, 400)]
V.assign_names(objs, img)
chk('6 재질 3개가 다 다르면 그대로', names(objs) == ['paper_ball', 'snack_wrapper', 'yakult'], names(objs))
objs = [mk('paper_ball', 0.85, 150), mk('vinyl_bag', 0.7, 250), mk('paper_ball', 0.4, 400)]
V.assign_names(objs, img)
chk('7 종이공 2개 → 덜 확실한 쪽이 남은 플라스틱 자리 (소거법)', [o['category'] for o in objs] == ['paper', 'vinyl', 'plastic'], names(objs))
objs = [mk('paper_ball', 0.85, 150, in_zone='paper'), mk('paper_ball', 0.9, 250), mk('vinyl_bag', 0.7, 400)]
V.assign_names(objs, img)
chk('8 이미 종이 색종이 안 물체가 자리를 먼저 차지 → 탁자 위 종이공(0.9)이 남은 플라스틱 자리로', objs[0]['name'] == 'paper_ball' and objs[1]['category'] == 'plastic', names(objs))
print('== 화면 표시(위로·집기 시험)도 같은 규칙')
cfg.update({'exam_set': 'small'})
calls = {'n': 0}
def cnt(im, conf=None, cam='?', src=None):
    calls['n'] += 1; return []
app.detector.detect = cnt
V._low_cache = None
for _ in range(3):
    objs = [mk('paper_ball', 0.85, 150), mk('vinyl_bag', 0.8, 250), mk('vinyl_bag', 0.55, 400)]
    V.assign_names(objs, img, full=False)
chk('9 화면 표시용은 낮은 문턱 재인식을 2초에 한 번만 (Pi 부담)', calls['n'] == 1, calls)
src = open(os.path.join(ROOT, 'app.py'), encoding='utf-8').read()
chk('10 화면 검출 루프·자동 분류 투표 둘 다 assign_names 를 씀', src.count('self.assign_names(objs, img_, full=False)') == 1 and src.count('self.assign_names(out, img, full=True') == 1)
print('== 11-30: 세트가 small 이어도 6개가 보이면 6종류 자리로 (비닐 3개 문제)')
cfg.update({'exam_set': 'small', 'exam_set_auto': True})
LOW[:] = [{'name': 'vinyl_bag', 'conf': 0.55, 'box': [480, 220, 520, 260], 'alt': [{'name': 'yogurt_cup', 'conf': 0.22}]}]
objs = [mk('carton', 0.9, 100), mk('paper_ball', 0.8, 160), mk('vinyl_bag', 0.8, 250), mk('snack_wrapper', 0.7, 330), mk('yakult', 0.9, 400),
        mk('vinyl_bag', 0.55, 500)]
V.assign_names(objs, img)
chk('12 small 설정 + 6개 → 덜 확실한 비닐이 요플레(다음 신뢰도), 재질 2·2·2', sorted(o['category'] for o in objs) == ['paper'] * 2 + ['plastic'] * 2 + ['vinyl'] * 2
    and objs[5]['name'] == 'yogurt_cup' and app.exam_set_name() == 'full', names(objs))
LOW[:] = []
objs = [mk('carton', 0.9, 100), mk('paper_ball', 0.8, 160), mk('vinyl_bag', 0.8, 250), mk('snack_wrapper', 0.7, 330), mk('yakult', 0.9, 400),
        mk('snack_wrapper', 0.5, 500)]
V.assign_names(objs, img)
chk('13 근거 없으면 남은 자리(요플레) = 소거법', objs[5]['name'] == 'yogurt_cup' and '소거법' in objs[5]['dup_fix']['by'], (names(objs), objs[5].get('dup_fix')))
cfg.update({'exam_set_auto': False})
objs = [mk('carton', 0.9, 100), mk('paper_ball', 0.8, 160), mk('vinyl_bag', 0.8, 250), mk('snack_wrapper', 0.7, 330), mk('yakult', 0.9, 400),
        mk('snack_wrapper', 0.5, 500)]
V.assign_names(objs, img)
chk('14 자동 끄면 예전처럼 small (3자리, 남는 물체는 이름 그대로)', app.exam_set_name() == 'small', names(objs))
objs = [mk('paper_ball', 0.85, 150), mk('vinyl_bag', 0.7, 250), mk('yakult', 0.6, 400)]
cfg.update({'exam_set_auto': True})
V.assign_names(objs, img)
chk('15 3개만 보이면 small 그대로', app.exam_set_name() == 'small', names(objs))
cfg.update({'rules': {'dup_fix': False}})
objs = [mk('vinyl_bag', 0.8, 250), mk('vinyl_bag', 0.55, 400)]
chk('11 규칙 끄면 안 바꿈', V.assign_names(objs, img) == [] and names(objs) == ['vinyl_bag', 'vinyl_bag'])
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
