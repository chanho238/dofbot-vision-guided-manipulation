# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t35')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; kin = dict(cfg['kin'])
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
def table_dir(theta, pitch):
    """손목을 theta(중립 대비) 돌렸을 때 테이블에서 보이는 손가락 닫힘 방향 (중립 = 옆 방향 기준 각도)"""
    p = math.radians(pitch); a = np.array([math.cos(p), 0, math.sin(p)]); L = np.array([0, 1.0, 0])
    c = math.cos(math.radians(theta)) * L + math.sin(math.radians(theta)) * np.cross(a, L)
    return math.degrees(math.atan2(c[0], c[1]))
print('== 손목 기울기 보정')
chk('1 수직(-90°)이면 예전과 같음', abs(core.wrist_angle(0, 40, kin, False, -90) - core.wrist_angle(0, 40, kin, False)) < 1e-6)
chk('1b 기울기 없으면(None) 예전과 같음', core.wrist_angle(10, 70, kin, False, None) == core.wrist_angle(10, 70, kin, False))
for pitch in (-90, -60, -45, -30):
    errs = []
    for want in (0, 20, 45, 70, -30, -60):
        th = core.wrist_angle(0, want, kin, False, pitch) - 90.0
        errs.append(abs(table_dir(th, pitch) - want))
    chk(f'2 기울기 {pitch}°: 테이블에서 보이는 방향 = 원하는 방향', max(errs) < 0.5, round(max(errs), 2))
old = [abs(table_dir(core.wrist_angle(0, w, kin, False) - 90, -45) - w) for w in (20, 45, 70)]
chk('2b (참고) 보정 없으면 -45° 에서 오차', max(old) > 5, [round(e, 1) for e in old])
chk('3 둥근 물체는 그대로 중립', core.wrist_angle(0, 40, kin, True, -45) == 90 + kin.get('wrist_rot_offset', 0))
k2 = dict(kin, wrist_pitch_comp=False)
chk('3b wrist_pitch_comp=false 면 끔', core.wrist_angle(0, 45, k2, False, -45) == core.wrist_angle(0, 45, k2, False))
k4 = dict(kin, wrist_rot_scale=1.2)
chk('3c 손목 회전 배율 1.2 → 돌리는 양 1.2배', abs((core.wrist_angle(0, 45, k4, False) - 90 - kin.get('wrist_rot_offset', 0)) - 1.2 * 45 * kin.get('wrist_rot_sign', 1)) < 1e-6)
print('== 베이스 회전 배율')
L = cfg['limits']
s1, p1 = core.ik_auto(15, 10, 3, kin, L)
k3 = dict(kin, yaw_scale=1.1); s2, p2 = core.ik_auto(15, 10, 3, k3, L)
yaw = math.degrees(math.atan2(10, 15))
chk('4 배율 1.1 → 베이스 서보 = 90 + 방향각×1.1', abs((s2[0] - 90) - 1.1 * (s1[0] - 90)) < 1e-6 and abs(s2[0] - 90 - 1.1 * yaw) < 1e-6, (round(s1[0], 2), round(s2[0], 2)))
x, y, z, _ = core.fk(s2, k3)
chk('5 FK 도 같은 배율 → 끝 위치 되돌려 계산 일치', abs(x - 15) < 0.05 and abs(y - 10) < 0.05 and abs(z - 3) < 0.05, (round(x, 2), round(y, 2), round(z, 2)))
chk('6 기본 배율 1.0 (예전과 같음)', kin.get('yaw_scale') == 1.0)
print('== 집기·[위로] 에 적용')
o = {'axis_table': 60.0}
w, pg = app.grasp_wrist(15, 10, o, {'round': False}, 2.5)
cx, cy = (core.ikcorr_apply(15, 10)[:2] if cfg.get('ik_correction') else (15, 10))
exp = core.wrist_angle(math.degrees(math.atan2(cy, cx)), 60.0, cfg['kin'], False, core.ik_auto(cx, cy, 2.5, cfg['kin'], L)[1])
chk('7 grasp_wrist = 집는 높이 기울기로 보정한 손목', abs(w - exp) < 1e-6 and pg is not None, (round(w, 1), pg))
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
