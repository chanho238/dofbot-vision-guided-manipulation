# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 인식 모델에 'gripper' 클래스가 있어도 집기 대상에서 빠지는지
# 재질 우선 투표: 같은 재질 두 이름이 표를 나눠도 틀린 재질이 이기지 않게
import sys, os
os.environ['DOFBOT_DASH_DIR'] = WORK + '/data'
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, numpy as np
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
V = app.vision
img = np.zeros((480, 640, 3), np.uint8)
def obj(name, conf, x=20.0, y=5.0):
    return {'name': name, 'conf': conf, 'x': x, 'y': y, 'u': 300.0, 'v': 200.0, 'box': [290, 190, 310, 210],
            'category': app.category_of(name)}
def run(frames_names, by_material=True):
    seq = iter(range(1000, 2000))
    frames = iter(frames_names)
    def fake(cam=None):
        s = next(seq)
        V.last_src = {'cam': 'top', 'seq': s, 'sig': s, 'src': f'top:{s}'}
        objs = [dict(o, src=f'top:{s}') for o in next(frames)]
        return objs, img
    orig = V.analyze
    V.analyze = fake
    app.cfg.update({'vote': dict(app.cfg['vote'], enabled=True, frames=len(frames_names), need=3, by_material=by_material)})
    try:
        r, _ = V.analyze_voted('top')
    finally:
        V.analyze = orig
    return [o for o in r if not o.get('is_zone') and 'x' in o]
print('category:', {n: app.category_of(n) for n in ['paper_ball', 'carton', 'yogurt_cup', 'yakult']})
F = [[obj('paper_ball', 0.60)], [obj('carton', 0.60)], [obj('paper_ball', 0.55)], [obj('yogurt_cup', 0.70)], [obj('yogurt_cup', 0.60)]]
o = run(F)
chk('1 종이 두 이름(1.75) vs 플라스틱 한 이름(1.3) → 종이, 이름 paper_ball',
    len(o) == 1 and o[0]['name'] == 'paper_ball' and o[0]['category'] == app.category_of('paper_ball'), [(x['name'], x.get('mat_votes')) for x in o])
chk('2 mat_votes 기록', o and set(o[0].get('mat_votes', {})) == {app.category_of('paper_ball'), app.category_of('yogurt_cup')})
o = run(F, by_material=False)
chk('3 by_material=False → 예전처럼 이름 점수 (yogurt_cup)', o and o[0]['name'] == 'yogurt_cup', [x['name'] for x in o])
G = [[obj('yogurt_cup', 0.8)], [obj('yogurt_cup', 0.7)], [obj('paper_ball', 0.6)], [obj('yogurt_cup', 0.75)]]
o = run(G)
chk('4 재질도 이름도 이기는 경우는 그대로 (yogurt_cup)', o and o[0]['name'] == 'yogurt_cup')
H = [[obj('carton', 0.9)], [obj('carton', 0.85)], [obj('carton', 0.8)], [obj('carton', 0.9)]]
o = run(H)
chk('5 한 이름만 → 그대로, mat_votes 없음', o and o[0]['name'] == 'carton' and 'mat_votes' not in o[0])
J = [[obj('carton', 0.5)], [obj('paper_ball', 0.9)], [obj('paper_ball', 0.85)], [obj('carton', 0.5)], [obj('yakult', 0.95)]]
o = run(J)
chk('6 같은 재질 안에서는 이름 점수 큰 쪽 (paper_ball 1.75 > carton 1.0)', o and o[0]['name'] == 'paper_ball')
print(f'\nSUMMARY {sum(res.values())} / {len(res)}')
os._exit(0)
