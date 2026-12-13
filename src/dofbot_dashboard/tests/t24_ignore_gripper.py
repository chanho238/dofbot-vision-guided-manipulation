# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 인식 모델에 'gripper' 클래스가 있어도 집기 대상에서 빠지는지
import sys, os
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app
det = app.detector
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
D = [{'name': 'gripper', 'conf': 0.9, 'box': [100, 100, 200, 200]},
     {'name': 'yakult', 'conf': 0.8, 'box': [120, 120, 180, 190]},           # 그리퍼에 물린 아는 물체 → 남김
     {'name': '?robot arm', 'conf': 0.4, 'box': [105, 105, 195, 195]},       # 팔을 본 예비 인식 → 제거
     {'name': '?cup', 'conf': 0.4, 'box': [400, 400, 450, 450]},             # 떨어진 모르는 물체 → 남김
     {'name': 'red_zone', 'conf': 0.9, 'box': [90, 90, 300, 300]}]
out = det._drop_ignored([dict(d) for d in D])
names = [d['name'] for d in out]
chk('1 gripper 제거', 'gripper' not in names, names)
chk('2 그리퍼에 물린 yakult·색종이 유지', 'yakult' in names and 'red_zone' in names, names)
chk('3 그리퍼와 겹친 모르는 검출 제거, 떨어진 것 유지', '?robot arm' not in names and '?cup' in names, names)
app.cfg.data['ignore_classes'] = []
chk('4 ignore_classes 비우면 그대로', len(det._drop_ignored([dict(d) for d in D])) == len(D))
print(f'\nSUMMARY {sum(res.values())} / {len(res)}')
os._exit(0)
