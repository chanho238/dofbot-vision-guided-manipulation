# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t44')
os.makedirs(WORK + '/data_t44', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 135, 0, 0, 90, 40]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
cfg.update({'time_limit_s': 150})
app.rules_preset('exam')
cfg.update({'cycle_pose': 'init', 'drop_height_cm': 1.0, 'release': {'lift_cm': 4.0}})
time.sleep(2)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
ev = []
ow, omw = arm.write, arm.move_and_wait
def spyw(sid, ang, ms=None, *a, **k):
    if sid == 6:
        tip = core.fk(arm.cmd[:4], cfg['kin'])
        ev.append(('grip', round(ang), round(tip[2], 2), A.phase))
    return ow(sid, ang, ms, *a, **k)
def spym(angles, ms, *a, **k):
    r = omw(angles, ms, *a, **k)
    tip = core.fk(list(angles)[:4], cfg['kin'])
    ev.append(('move', [round(v, 1) for v in angles], round(tip[2], 2), A.phase))
    return r
arm.write, arm.move_and_wait = spyw, spym
for cat, (zx, zy) in {'paper': (14, -16), 'vinyl': (24, 2), 'plastic': (14, 16)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A.start()
t0 = time.time()
while time.time() - t0 < 170 and (A.running or time.time() - t0 < 3):
    time.sleep(0.1)
tries = [h for h in A.history if h.get('event') == '시도']
chk('1 모의 흐름 (시험 모드, 시뮬): 시도가 모두 완료', tries and all(h.get('ok') for h in tries) and A.done >= 3, [(h.get('obj'), h.get('stage')) for h in tries])
init = [90, 135, 0, 0, 90, 40]
pos_init = [i for i, e in enumerate(ev) if e[0] == 'move' and e[1][:4] == [float(v) for v in init[:4]]]
opens = [i for i, e in enumerate(ev) if e[0] == 'grip' and '놓기' in e[3]]
chk('2 매 물체마다 초기 자세에서 시작 (cycle_pose=init)', len(pos_init) >= len(tries) + 1, len(pos_init))
seq_ok = True
for oi in opens:
    after = [e for e in ev[oi + 1:] if e[0] == 'move']
    nxt_init = next((k for k, e in enumerate(after) if e[1][:4] == [float(v) for v in init[:4]]), None)
    lifted = [e for e in after[:nxt_init] if '위로 빠지기' in e[3]] if nxt_init is not None else []
    if not lifted or lifted[-1][2] < ev[oi][2] + 3.5:
        seq_ok = False
chk('3 놓기 → 위로 4cm 빠짐 → 초기 자세 (옆으로 쓸지 않음)', opens and seq_ok, [(ev[i][2], ev[i][3]) for i in opens])
# 놓는 순간 그리퍼 끝 높이 = 물체 바닥 1cm + 집는 높이(쥔 점) (끝 최소 2cm)
zs = []
for h in tries:
    cc = app.class_cfg(h['obj'])
    gz_ = h.get('grasp_z', cc['grasp_z'])          # 11-30: 상자 놓인 면에 따라 집는 높이가 바뀜 → 실제 쥔 높이(기록)
    zs.append(max(2.0, 1.0 + max(gz_, cfg['grasp_min_z_cm'])))
rel = [ev[i][2] for i in opens]
chk('4 놓는 높이 슬라이더(1cm) 반영: 열 때 끝 높이 ≤ 바닥 1cm + 쥔 점', rel and all(r <= z + 0.6 for r, z in zip(rel, zs)), (rel, zs))
chk('5 단계 이름에 놓기·빠지기가 보임', any('색종이에 놓기' in e[3] for e in ev) and any('위로 빠지기' in e[3] for e in ev))
arm.write, arm.move_and_wait = ow, omw
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
