# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# classes.<이름>.pose 고정: 위 카메라에서 길쭉해 보여도 "standing" 이면 서 있는 것으로
import sys, os
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app
cfg = app.cfg
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cfg['classes']['yakult'].pop('pose', None)
l0, c0 = app.pose_of('yakult', 2.3)
chk('1 기본(auto): 가로세로 2.3 → 누움', l0 and c0['height'] < 9, (l0, c0['height']))
cfg['classes']['yakult']['pose'] = 'standing'
l1, c1 = app.pose_of('yakult', 2.3)
chk('2 standing 고정: 2.3 이어도 서 있음, 원래 높이', (not l1) and c1['height'] == cfg['classes']['yakult']['height'] and c1['round'], (l1, c1['height'], c1['round']))
cfg['classes']['yakult']['pose'] = 'lying'
l2, c2 = app.pose_of('yakult', 1.1)
chk('3 lying 고정: 1.1 이어도 누움', l2 and not c2['round'], (l2, c2['height']))
cfg['classes']['yakult'].pop('pose', None)
l3, _ = app.pose_of('yogurt_cup', 2.3)
chk('4 다른 물체 영향 없음 (요플레 높이 5.5 → 기존 규칙)', l3, l3)
print(f'\nSUMMARY {sum(res.values())} / {len(res)}')
os._exit(0)
