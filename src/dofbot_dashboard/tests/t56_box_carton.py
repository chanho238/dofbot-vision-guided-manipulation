# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 11-30 누운 종이팩: 놓인 면 판정 + 가장 가파른 기울기 + 높이 절반 + 빠듯하면 최대 벌림 — 작업 영역 전체 몬테카를로
import sys, os, math, random, time
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t56')
os.makedirs(WORK + '/data_t56', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core
cfg = app.cfg
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
bd = cfg['classes']['carton']['box_dims']
print('치수', bd)
for asp, want in ((1.3, 'standing'), (1.65, 'wide'), (2.4, 'narrow')):
    _, pc = app.pose_of('carton', asp)
    chk(f'1 비율 {asp} → {want}', pc.get('box_face') == want, (pc.get('box_face'), pc['height'], pc['grasp_z']))
_, pw = app.pose_of('carton', 1.65); _, pn = app.pose_of('carton', 2.4)
chk('2 누운 높이·집는 높이 = 절반 (넓은 면 위 D, 좁은 옆면 위 W)', abs(pw['height'] - bd['D']) < 1e-6 and abs(pw['grasp_z'] - bd['D'] / 2) < 1e-6
    and abs(pn['height'] - bd['W']) < 1e-6, (pw['height'], pw['grasp_z'], pn['height'], pn['grasp_z']))
random.seed(3)
stats = {}
for face, asp in (('narrow', 2.4), ('wide', 1.65)):
    _, pc = app.pose_of('carton', asp)
    n = ok = steeper = 0; tilts = []; old_tilts = []; margins = []
    for _ in range(400):
        r = random.uniform(12, 23); az = random.uniform(-60, 60); ax = random.uniform(0, 180)
        x, y = r * math.cos(math.radians(az)), r * math.sin(math.radians(az))
        o = {'name': 'carton', 'x': x, 'y': y, 'box_face': face, 'box_grip_w': pc['box_grip_w'], 'axis_table': ax, 'lying': False, 'wid_cm': pc['box_grip_w']}
        cc = dict(app.class_cfg('carton'), height=pc['height'], grasp_z=pc['grasp_z'], round=False)
        p = app.grasp_plan(o, cc, False, (), open_servo=cfg['gripper_open'])
        if not p['id'].startswith('box'):
            continue
        n += 1
        b = p['box_check']; tilts.append(b['tilt']); margins.append(b['margin_cm'])
        _, p_old = core.ik_auto(x, y, p['grasp_z'], cfg['kin'], cfg['limits'])
        old_tilts.append(core.finger_tilt_deg(az, p_old, app.grip_dir_table(o)))
        steeper += p['pitch'] <= p_old + 1e-6
        ok += b['both_sides'] and b['margin_cm'] >= 0.3
    stats[face] = (n, ok, steeper, tilts, old_tilts, margins)
    q = lambda v, k: round(sorted(v)[int(len(v) * k) - 1], 1)
    print(f'{face}: 계획 {n}/400 · 기울기 예전 중앙 {q(old_tilts, .5)}°/90% {q(old_tilts, .9)}° → 지금 중앙 {q(tilts, .5)}°/90% {q(tilts, .9)}°'
          f' · 한쪽 여유 중앙 {q(margins, .5)}cm · 두 손가락 옆면 + 여유 0.3cm↑ {ok}/{n}')
n, ok, st, t, ot, m = stats['narrow']
chk('3 좁은 옆면 위: 닿는 곳 95%↑ 계획, 예전보다 더 세움, 90%↑ 두 손가락 옆면 + 한쪽 여유 0.3cm↑', n >= 380 and st == n and ok >= 0.9 * n, (n, st, ok))
n, ok, st, t, ot, m = stats['wide']
chk('4 넓은 면 위(폭 5.5): 최대로 벌려도 한쪽 여유 0.3cm 미만 — 빠듯함을 기록', n >= 380 and max(m) < 0.3, (n, round(max(m), 2)))
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
