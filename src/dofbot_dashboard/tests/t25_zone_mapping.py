# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 인식 모델에 'gripper' 클래스가 있어도 집기 대상에서 빠지는지
# 구역 매핑: 빨강=플라스틱, 파랑=종이. 예전 기본값 저장본은 한 번 바로잡고, 직접 바꾼 값은 유지. 색 확인·그림 색도 설정을 따라가는지
import sys, os, json
D = WORK + '/data'; os.makedirs(D, exist_ok=True)
os.environ['DOFBOT_DASH_DIR'] = D
json.dump({'zones': {"red_zone": "paper", "green_zone": "vinyl", "blue_zone": "plastic"}, 'conf': 0.45}, open(D + '/config.json', 'w'))
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
app.cfg.update({'top_camera_only': False})     # 12-01 5차: 이 시험은 손목 색 확인 기능 자체를 시험
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
z = app.cfg['zones']
chk('1 예전 기본값 → 빨강=플라스틱, 파랑=종이', z['red_zone'] == 'plastic' and z['blue_zone'] == 'paper', z)
chk('2 다른 저장값(conf)은 유지', abs(app.cfg['conf'] - 0.45) < 1e-9)
saved = json.load(open(D + '/config.json'))
chk('3 바로잡은 값이 저장됨', saved['zones']['red_zone'] == 'plastic' and saved.get('zones_fixed_v2'))
# 직접 바꾼 값은 다시 켜도 안 건드림
saved['zones'] = {"red_zone": "paper", "green_zone": "vinyl", "blue_zone": "plastic"}
json.dump(saved, open(D + '/config.json', 'w'))
c2 = core.Config()
chk('4 바로잡은 뒤 팀이 일부러 바꾼 값은 유지', c2.data['zones']['red_zone'] == 'paper')
chk('5 그림 색: 종이 = 파랑', app.CAT_COLOR.get('paper') == app.ZONE_BGR['blue_zone'] and app.CAT_COLOR.get('plastic') == app.ZONE_BGR['red_zone'])
A = app.auto
sim0, dry0 = app.arm.sim, A.dry_run
app.arm.sim = False; A.dry_run = False
blue = np.zeros((480, 640, 3), np.uint8); blue[:] = (200, 60, 20)
red = np.zeros((480, 640, 3), np.uint8); red[:] = (30, 30, 210)
app.cams['wrist'].get = lambda: blue.copy()
r1, r2 = A.zone_color_check('paper'), A.zone_color_check('plastic')
app.cams['wrist'].get = lambda: red.copy()
r3 = A.zone_color_check('plastic')
app.arm.sim, A.dry_run = sim0, dry0
chk('6 손목 색 확인: 파랑 종이 위 = 종이 OK, 플라스틱 아님', r1['ok'] and not r2['ok'], (r1, r2))
chk('7 손목 색 확인: 빨강 = 플라스틱', r3['ok'], r3)
print(f'\nSUMMARY {sum(res.values())} / {len(res)}')
os._exit(0)
