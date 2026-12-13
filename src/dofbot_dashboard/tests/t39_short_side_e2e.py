# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
"""종단 검증: 3차원 상자를 (기울어진·회전된) 핀홀 카메라로 찍은 실루엣 → 대시보드 인식 경로(analyze) → 손목 각도
→ 실제 집기(pick_one)가 보낸 서보 명령 → 그리퍼 물리 모델로 '테이블에서 손가락이 닫히는 방향' 계산 → 상자 '짧은 변 방향'과 비교.
물리 모델 가정(하드웨어에서 1번 확인 필요): 손목 중립(90°+offset)에서 손가락은 팔 평면에 수직(좌우)으로 닫힘,
손목은 그리퍼 축을 중심으로 돌고, 대시보드의 wrist_rot_sign 이 실제 회전 방향과 맞음."""
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t39')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
rng = np.random.default_rng(7)
# ---- 핀홀 카메라 (테이블 좌표: x 앞, y 왼쪽, z 위) ----
Hc = 55.0; C = np.array([19.0, 1.5, Hc])
def rot(ax, d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    return {'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), 'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[ax]
# 기본: 카메라가 아래를 봄, 화면 u(오른쪽) = 테이블 -y, v(아래) = 테이블 -x  (실제 설치와 같은 방향) + 비틀림 7°·기울기 4°
R0 = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)           # world → camera
R = R0 @ rot('z', 7) @ rot('y', 4)
K = np.array([[480, 0, 320], [0, 480, 240], [0, 0, 1.0]])
def proj(P):
    q = K @ (R @ (np.asarray(P, float) - C)); return q[:2] / q[2]
Ht2p = K @ np.column_stack([R[:, 0], R[:, 1], -R @ C]); Hp2t = np.linalg.inv(Ht2p); Hp2t /= Hp2t[2, 2]
app.calib['top'].H = Hp2t; app.calib['top'].save()
app.calib['top']._newK = K.copy()        # 렌즈 보정이 된 상태 흉내 (카메라 자세 계산에 K 필요)
cp = app.calib['top'].camera_pose()
chk('0 K·H 로 거꾸로 계산한 카메라 위치·높이 = 실제', cp is not None and abs(cp[0] - C[0]) < 0.05 and abs(cp[1] - C[1]) < 0.05 and abs(cp[2] - Hc) < 0.05, None if cp is None else [round(v, 2) for v in cp[:3]])
cfg.update({'camera_height_cm': Hc, 'wrist_align': {'enabled': False}, 'use_variants': False, 'grasp_verify': {'mode': 'off'}})
def box_poly(x, y, th, L, W, h):
    a = math.radians(th); u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
    pts = []
    for z in (0.0, h):
        for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            p2 = np.array([x, y]) + su * u * L / 2 + sv * v * W / 2
            pts.append(proj([p2[0], p2[1], z]))
    hull = cv2.convexHull(np.array(pts, np.float32)).reshape(-1, 2)
    return [[float(a_), float(b_)] for a_, b_ in hull]
def physical_close_dir(sv):
    """보낸 서보 → 테이블에서 손가락이 닫히는 방향(도). 위 가정의 물리 모델"""
    kin = cfg['kin']
    yaw = math.radians((sv[0] - 90 - kin['offset'][0]) / kin['sign'][0] / float(kin.get('yaw_scale', 1.0)))
    pitch = math.radians(core.fk(sv[:4], kin)[3])
    th = -math.radians((sv[4] - 90 - kin.get('wrist_rot_offset', 0)) / (kin.get('wrist_rot_sign', 1) * float(kin.get('wrist_rot_scale', 1.0))))
    Rh = np.array([math.cos(yaw), math.sin(yaw), 0]); L = np.array([-math.sin(yaw), math.cos(yaw), 0])
    a = math.cos(pitch) * Rh + np.array([0, 0, math.sin(pitch)])
    c = math.cos(th) * L + math.sin(th) * np.cross(a, L)
    return math.degrees(math.atan2(c[1], c[0])), math.degrees(pitch)
dd = lambda a, b: abs(((a - b) + 90) % 180 - 90)
def run(name, x, y, th, L, W, h):
    poly = box_poly(x, y, th, L, W, h)
    bx = [min(p[0] for p in poly), min(p[1] for p in poly), max(p[0] for p in poly), max(p[1] for p in poly)]
    app.detector.detect = lambda img, conf=None, cam='?', src=None: [{'name': name, 'conf': 0.95, 'box': bx, 'poly': poly}]
    objs, _ = app.vision.analyze('top')
    o = next(q for q in objs if q['name'] == name)
    seen = {}
    od = A.descend
    def sd(x_, y_, z_app, z_grasp, wrist, *a, **k):
        r_ = od(x_, y_, z_app, z_grasp, wrist, *a, **k)
        if r_ is True: seen['sv'] = list(arm.cmd[:5]); seen['wrist'] = wrist      # 집는 높이까지 실제로 내려간 경우만 (못 내려가면 집지 않음)
        return False   # 서보만 확인하고 끝 (시간 절약)
    A.descend = sd
    rec = A.pick_one(dict(o), 'bin')
    A.descend = od
    if 'sv' not in seen:
        return None, o, rec
    cdir, pitch = physical_close_dir(seen['sv'])
    want = th + 90.0                                     # 짧은 변 방향 = 긴 변 + 90°
    return (dd(cdir, want), pitch, abs(seen['sv'][4] - seen['wrist'])), o, rec
app.vision.enabled = False; time.sleep(1.0)
for cat, (zx, zy) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True; A.choose_policy = lambda n, excl, rec: None
A.drop_at_zone = lambda cat, cc, zc, g: {'code': 'ok', 'where': '구역'}
def batch(label, n, name='carton', dims=(9.0, 6.0, 4.4), kin_patch=None):
    errs, skipped, pitches, sent = [], 0, [], []
    for _ in range(n):
        x, y = rng.uniform(12, 22), rng.uniform(-12, 12)
        th = rng.uniform(0, 180)
        e, o, rec = run(name, x, y, th, *dims)
        if e is None:
            skipped += 1; continue
        errs.append(e[0]); pitches.append(e[1]); sent.append(e[2])
    errs = np.array(errs)
    print(f'  {label}: n={len(errs)} (도달 못 함 {skipped}) 오차 중앙 {np.median(errs):.2f}° 최대 {errs.max():.2f}° · 그리퍼 기울기 {min(pitches):.0f}~{max(pitches):.0f}° · 명령=실제 서보 {max(sent):.3f}')
    return errs, skipped
print('== 1. 넓은 면이 위 (9×6×4.4cm), 무작위 위치·각도 40개')
e1, s1 = batch('넓은 면', 12)
chk('1 손가락이 짧은 변 방향으로 닫힘 (최대 오차 < 6°)', len(e1) >= 10 and e1.max() < 6.0 and np.median(e1) < 2.5, (round(float(np.median(e1)), 2), round(float(e1.max()), 2)))
print('== 2. 옆면이 위 (긴 상자, 9×4.4×6)')
e2, _ = batch('옆면', 8, dims=(9.0, 4.4, 6.0))
chk('2 옆으로 누운 상자도 짧은 변', len(e2) >= 6 and e2.max() < 6.0, (round(float(np.median(e2)), 2), round(float(e2.max()), 2)))
print('== 3. 거의 정사각형 (6.5×6×4.4) — 어느 변이 긴지 애매')
e3, _ = batch('정사각형', 16, dims=(6.5, 6.0, 4.4))
ok3 = np.minimum(e3, 90 - e3)                          # 정사각형은 어느 쪽 변을 잡아도 면과 평행이면 됨
chk('3b 정사각형에 가까워도 진짜 짧은 변 (6.5×6, 뒤바뀜 0)', int((e3 > 45).sum()) == 0, int((e3 > 45).sum()))
chk('3 정사각형은 어느 쪽이든 변과 평행 (최대 < 6°)', len(e3) >= 6 and ok3.max() < 6.0, (round(float(np.median(ok3)), 2), round(float(ok3.max()), 2), '긴변기준 중앙', round(float(np.median(e3)), 1)))
print('== 4. 손목 배율 1.25 + 오프셋 -8° (끝에서 잘리는 각도 포함)')
cfg.update({'kin': {'wrist_rot_scale': 1.25, 'wrist_rot_offset': -8}})
raw = core.wrist_angle(0.0, -88.0, cfg['kin'], False)
chk('4a 범위 밖 손목(-28°)은 잘리지 않고 180° 돌린 같은 방향(197°)으로', raw < 0 and abs(app.wrap_wrist(raw) - (raw + 225)) < 1e-6 and 0 <= app.wrap_wrist(raw) <= 270, (round(raw, 1), round(app.wrap_wrist(raw), 1)))
e4, _ = batch('배율·오프셋', 12)
chk('4 배율·오프셋이 있어도 짧은 변 (범위 밖은 180° 돌려 범위 안으로)', len(e4) >= 10 and e4.max() < 6.0, (round(float(np.median(e4)), 2), round(float(e4.max()), 2)))
cfg.update({'kin': {'wrist_rot_scale': 1.0, 'wrist_rot_offset': 0}})
print('== 5. 비교: 예전 방식(PCA + 기울기 보정 없음)')
cfg.update({'axis_rect_classes': [], 'kin': {'wrist_pitch_comp': False}})
e5, _ = batch('예전', 12)
cfg.update({'axis_rect_classes': ['carton'], 'kin': {'wrist_pitch_comp': True}})
chk('5 새 방식이 예전보다 정확', np.median(e1) <= np.median(e5) and e1.max() < e5.max(), (round(float(np.median(e5)), 2), round(float(e5.max()), 2)))
print('== 6. 누운 야쿠르트(원통) — 길쭉한 실루엣')
cyl = lambda: None
e6, _ = batch('누운 야쿠르트', 8, name='yakult', dims=(9.0, 4.0, 4.0))
chk('6 누운 원통도 짧은 쪽(지름)을 가로질러', len(e6) >= 6 and e6.max() < 8.0, (round(float(np.median(e6)), 2), round(float(e6.max()), 2)))
del A.holding; A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
