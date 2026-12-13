# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01 마커 부착 어긋남 재기: 표적 십자 계산 · 손끝 맞춤 → 어긋남 측정 · 적용 후 마커로 바로잡기 정확도
import sys, os, time, math, random, json
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t61')
os.makedirs(WORK + '/data_t61', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; A = app.auto; arm = app.arm; c = app.app.test_client()
app.vision.enabled = False
arm.set_enabled(True)
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
cfg.update({'aruco': {'dz_cm': 13.0, 'mount_cm': [0.0, 0.0]}})
dz = 13.0
TRUE_MOUNT = [0.4, -0.3]
app.SIM_TRUE['mount'] = TRUE_MOUNT
rng = random.Random(1)

# 1) 축 위 가정(off 없음)은 예전 계산과 같음
sv = [90, 60, 40, 30, 90]
x, y, z, p = core.fk(sv, cfg['kin']); yaw = math.atan2(y, x); pr = math.radians(p)
old = (x - dz * math.cos(pr) * math.cos(yaw), y - dz * math.cos(pr) * math.sin(yaw), z - dz * math.sin(pr))
new = core.marker_point(sv, cfg['kin'], dz)
chk('1 어긋남 0 → 예전 마커 계산과 같음', max(abs(a - b) for a, b in zip(old, new)) < 1e-9)

# 2) 표적 십자: 종이를 30° 돌려 놓아도 십자 위치를 맞게 계산
ctr, th = np.array([16.0, 3.0]), math.radians(30)
xv, yv = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
cs_t = [ctr - 2 * xv + 2 * yv, ctr + 2 * xv + 2 * yv, ctr + 2 * xv - 2 * yv, ctr - 2 * xv - 2 * yv]
cs_px = [app.calib['top'].table_to_px(float(q[0]), float(q[1])) for q in cs_t]
real_det = core.aruco_detect
def fake_det(img, mid=0):
    if int(mid) == 1:
        P_ = np.array(cs_px, float)
        return {'u': float(P_[:, 0].mean()), 'v': float(P_[:, 1].mean()), 'side_px': 48.0, 'corners': P_.tolist(), 'mode': 'x'}
    return None
core.aruco_detect = fake_det
r = c.post('/api/mount/target').get_json()
exp = ctr + 5.5 * xv
chk('2 표적 30° 돌림 → 십자 위치', r['ok'] and r['target'] and math.hypot(r['target'][0] - exp[0], r['target'][1] - exp[1]) < 0.05,
    (r['target'], exp.round(2).tolist(), r['msg'][:60]))
core.aruco_detect = real_det
cfg.update({'aruco': {'target_id': 0}})
r = c.post('/api/mount/target').get_json()
chk('3 표적 ID = 그리퍼 ID → 거절', not r['ok'] and '같아요' in r['msg'])
cfg.update({'aruco': {'target_id': 1}})

# 측정: 진짜 마커 = 실제 팔(시뮬 진짜 치수) + 진짜 부착 어긋남
def fake_measure(pz, tries=8):
    sv_ = [float(v) for v in arm.cmd[:5]]
    mx, my, _ = core.marker_point(sv_, TK, dz, TRUE_MOUNT)
    return {'mx': mx + rng.gauss(0, 0.03), 'my': my + rng.gauss(0, 0.03), 'u': 0, 'v': 0, 'n': 3, 'valid': True}
app.autocal.measure = fake_measure

def true_tip():
    tx, ty, _, _ = core.fk([float(v) for v in arm.cmd[:4]], TK)
    return tx, ty

def align(target):
    """사람이 하는 일: 손끝이 십자 위에 오도록 1mm 단위로 미세 이동"""
    for _ in range(8):
        tx, ty = true_tip()
        dx, dy = target[0] - tx, target[1] - ty
        if math.hypot(dx, dy) < 0.06:
            break
        px_, py_ = r_['pos'][:2] if (r_ := c.get('/api/mount').get_json())['pos'] else target
        yaw = math.atan2(py_, px_)
        f = dx * math.cos(yaw) + dy * math.sin(yaw); l = -dx * math.sin(yaw) + dy * math.cos(yaw)
        c.post('/api/mount/jog', json={'fwd': round(f, 1), 'left': round(l, 1)})
    tx, ty = true_tip()
    return math.hypot(target[0] - tx, target[1] - ty)

c.post('/api/mount/clear')
r = c.post('/api/mount/measure').get_json()
chk('4 표적 위로 가기 전 재기 → 거절', not r['ok'])

def measure_all():
    c.post('/api/mount/clear', json={'zero': 1})
    errs = []
    for T in ([16.0, 3.0], [14.0, -6.0], [19.0, 6.0]):
        c.post('/api/mount/target', json={'x': T[0], 'y': T[1]})
        g = c.post('/api/mount/go').get_json()
        if not g['ok']:
            print('go fail', g['msg']); continue
        errs.append(align(T))
        print('  ', c.post('/api/mount/measure').get_json()['msg'])
    return errs

A.dry_run = False; A.abort_evt = getattr(A, 'abort_evt', None) or __import__('threading').Event()
def mc_err(off):
    """종이팩 집기처럼 가장 세운 기울기로 내려가 마커로 바로잡은 뒤 실제 손끝 오차"""
    cfg.update({'aruco': {'mount_cm': off}})
    out = []
    for (x_, y_) in [(17, 2), (13, -7), (21, 5), (15, 9), (19, -4)]:
        _, pg = core.steepest_pitch(x_, y_, 5.0, cfg['kin'], cfg['limits'])
        A.go_xyz(x_, y_, 5.0, app.wrist_neutral(), cfg['gripper_open'], 300, pitch=pg)
        A.marker_correct(x_, y_, 5.0, app.wrist_neutral(), cfg['gripper_open'], pg)
        tx, ty = true_tip()
        out.append(math.hypot(tx - x_, ty - y_))
    return out

# 가) 팔 치수가 정확한 경우: 잰 어긋남 = 진짜 부착 어긋남
TK = json.loads(json.dumps(cfg['kin']))
errs = measure_all()
chk('5 세 자리 모두 손끝 맞춤 (1mm 단위)', len(errs) == 3 and max(errs) < 0.08, [round(e, 2) for e in errs])
st = c.get('/api/mount').get_json()
chk('6 측정 3번 기록', len(st['meas']) == 3, st['avg'])
c.post('/api/mount/apply')
mo = app.marker_off()
chk('7 팔 치수 정확 → 적용한 어긋남 ≈ 진짜 (±1mm)', abs(mo[0] - TRUE_MOUNT[0]) < 0.1 and abs(mo[1] - TRUE_MOUNT[1]) < 0.1, (mo, TRUE_MOUNT))
e0 = mc_err([0.0, 0.0]); e1 = mc_err(mo)
chk('8 팔 치수 정확: 바로잡기 후 손끝 오차 (적용 전 → 후)', np.mean(e1) <= 0.1 and np.mean(e0) >= 0.4,
    (round(float(np.mean(e0)) * 10, 1), '→', round(float(np.mean(e1)) * 10, 1), 'mm'))

# 나) 팔 치수도 틀린 경우 (시뮬 진짜 팔: a4 −0.8, 베이스 +2°, 2번 −1°): 2번 1° 오차 × dz 13cm 가 기울기에 따라 달라짐
TK = app.sim_true_kin()
e0 = mc_err([0.0, 0.0])
measure_all(); c.post('/api/mount/apply'); m_t = app.marker_off(); e_t = mc_err(m_t)       # 표적을 테이블 위에
cfg.update({'aruco': {'target_h_cm': 4.0}})
measure_all(); c.post('/api/mount/apply'); m_b = app.marker_off(); e_b = mc_err(m_b)       # 표적을 4cm 상자 위에
cfg.update({'aruco': {'target_h_cm': 0.0}})
print('   팔 치수 틀림: 적용 전 %.1fmm / 표적 테이블 %.1fmm %s / 표적 4cm %.1fmm %s' % (
    np.mean(e0) * 10, np.mean(e_t) * 10, m_t, np.mean(e_b) * 10, m_b))
chk('8b 팔 치수도 틀림: 표적 테이블 → 적용 전보다 좋아짐', np.mean(e_t) < np.mean(e0))
chk('8c 팔 치수도 틀림: 표적 4cm 위 → 테이블보다 좋고 평균 ≤ 1mm', np.mean(e_b) <= 0.1 and np.mean(e_b) < np.mean(e_t), round(float(np.mean(e_b)) * 10, 2))

# 9) 팔 치수 맞춤도 어긋남을 빼고 계산 (진짜 치수로 만든 측정점: 어긋남 넘기면 잔차↓)
samp = []
for s1 in (60, 90, 120):
    for s2 in (40, 60, 80):
        sv_ = [s1, s2, 50, 40, 90]
        mx, my, _ = core.marker_point(sv_, cfg['kin'], dz, TRUE_MOUNT)
        samp.append({'servos': sv_, 'mx': mx, 'my': my})
fa = core.fit_kinematics(samp, cfg['kin'], dz, off=TRUE_MOUNT)
fb = core.fit_kinematics(samp, cfg['kin'], dz)
chk('9 팔 치수 맞춤: 어긋남 반영 시 치수가 안 흔들림', all(abs(fa['kin'][k] - cfg['kin'][k]) < 0.05 for k in ('a2', 'a3', 'a4')),
    {k: (round(fa['kin'][k], 2), round(fb['kin'][k], 2)) for k in ('a2', 'a3', 'a4')})

# 10) 미세 이동 4cm 제한 · PDF
c.post('/api/mount/target', json={'x': 16.0, 'y': 0.0}); c.post('/api/mount/go')
r = c.post('/api/mount/jog', json={'fwd': 5.0}).get_json()
chk('10 십자에서 4cm 넘게 이동 → 거절', not r['ok'] and '4cm' in r['msg'])
rp = c.get('/download/aruco_target.pdf')
chk('11 표적 PDF', rp.status_code == 200 and rp.data[:4] == b'%PDF', len(rp.data))
r = c.post('/api/mount/clear', json={'zero': 1}).get_json()
chk('12 기록 지우고 0', r['mount'] == [0.0, 0.0] and not r['meas'])

ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
