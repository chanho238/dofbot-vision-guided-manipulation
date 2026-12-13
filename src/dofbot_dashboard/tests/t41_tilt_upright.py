# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t41')
os.makedirs(WORK + '/data_t41', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
k, L = cfg['kin'], cfg['limits']
print('== 선 야쿠르트 비스듬히 잡기 계획 (core.tilt_plan)')
ok, tot, bad = 0, 0, []
for r in range(14, 27, 2):
    for a in (-40, 0, 40):
        x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
        tp = core.tilt_plan(x, y, cfg, 7.5, 3.8, 4.5, 15.5, 40, k, L, 2.0)
        tot += 1
        if tp:
            ok += 1
            path = core.descent_pitches(x, y, 15.5, tp['grasp_z'], tp['pitch'], k, L)
            R_, Lf = 1.9, core.finger_len_cm(cfg, 40)
            if any(core._palm_hits(r, z_, p_, Lf, 2.2, r, R_, 7.5, 0.4) for z_, p_, _ in path) or abs(path[-1][1] - tp['pitch']) > 1e-6:
                bad.append((r, a))
chk('1 14~26cm 대부분 가능 (손가락 길이 = URDF 표)', ok >= 0.8 * tot, f'{ok}/{tot}')
chk('2 고른 계획은 경로 전체에서 손바닥이 병에 안 닿고, 끝 기울기 = 계획', not bad, bad)
tp = core.tilt_plan(12, 0, cfg, 7.5, 3.8, 4.5, 15.5, 40, k, L, 2.0)
chk('3 너무 가까운 곳(12cm)은 계획 없음 → 기본 계획으로', tp is None)
# 손가락이 짧으면 (직접 잰 값 3.0) 더 높이 잡거나 실패
cfg.update({'grasp_rules': {'finger_len_cm': 3.0}})
tp2 = core.tilt_plan(22, 0, cfg, 7.5, 3.8, 4.5, 15.5, 40, k, L, 2.0)
tp1 = None
cfg.update({'grasp_rules': {'finger_len_cm': None}})
tp1 = core.tilt_plan(22, 0, cfg, 7.5, 3.8, 4.5, 15.5, 40, k, L, 2.0)
chk('4 손가락이 짧으면 더 높은 곳을 잡음', tp2 is None or tp2['grasp_z'] >= tp1['grasp_z'], (tp1, tp2))
print('== 집기 흐름 (시뮬)')
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
cfg.update({'use_variants': False})
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
seen = {}
ocg = A.close_grip
def cg(cc, start, extra_squeeze=0):
    seen['tip'] = core.fk(arm.cmd[:4], k); return ocg(cc, start, extra_squeeze)
A.close_grip = cg
o = {'name': 'yakult', 'category': 'plastic', 'conf': 0.9, 'x': 20.0, 'y': 4.0, 'u': 300, 'v': 200, 'box': [280, 180, 320, 230],
     'lying': False, 'eff_height': 7.5, 'eff_grasp_z': 4.5, 'axis_table': None, 'wid_cm': 4.2, 'len_cm': 4.6}
rec = A.pick_one(dict(o), 'bin')
chk('5 선 야쿠르트 → tilt 계획', rec.get('plan') == 'tilt' and rec.get('tilt'), (rec.get('plan'), rec.get('stage')))
tip = seen.get('tip')
chk('6 쥘 때 그리퍼 기울기 = 계획 기울기, 손끝 높이 = 계획 높이', tip and abs(tip[3] - rec['tilt']['pitch']) < 0.6 and abs(tip[2] - rec['tilt']['grasp_z']) < 0.3,
    (tip and [round(v, 1) for v in tip], rec.get('tilt')))
chk('7 성공적으로 놓음', rec.get('ok'), rec.get('stage'))
o2 = dict(o, lying=True, eff_height=3.8, eff_grasp_z=1.9, axis_table=30.0)
rec = A.pick_one(o2, 'bin')
chk('8 누운 야쿠르트는 tilt 아님', rec.get('plan') != 'tilt', rec.get('plan'))
print('== 누운 병 공중에서 세워 놓기 (2차: 비스듬히 쥐고 손목 회전)')
def base_down(yaw_g, p_g, s_g, base_deg, yaw_f, p_f, s_f):
    e = np.array([math.cos(math.radians(base_deg)), math.sin(math.radians(base_deg)), 0.0])
    a_, c_, n_ = core.grip_frame(yaw_g, p_g, s_g, k)
    af, cf, nf = core.grip_frame(yaw_f, p_f, s_f, k)
    ef = (e @ a_) * af + (e @ c_) * cf + (e @ n_) * nf
    return math.degrees(math.acos(max(-1, min(1, -ef[2]))))
bx, by = 22.5 * math.cos(math.radians(-30)), 22.5 * math.sin(math.radians(-30))
zx, zy = 22.5 * math.cos(math.radians(35)), 22.5 * math.sin(math.radians(35))
pl = core.upright2_plan(bx, by, -30.0, zx, zy, cfg, k, L)
tl = pl and base_down(math.degrees(math.atan2(pl['gy'], pl['gx'])), pl['p_g'], pl['s_g'], -30.0, 35.0, pl['p_f'], pl['s_f'])
chk('9 23cm 호 안(22.5→22.5cm): 밑면이 바깥인 누운 병 → 세워 놓기 계획 있음, 밑면이 아래로(8° 이내)', pl and tl < 8.5 and pl['z_f'] - 3.75 >= 1.0, (pl, tl))
pl2 = core.upright2_plan(15, 0, 0, zx, zy, cfg, k, L)
chk('10 가까운 병(15cm)은 바로는 불가 → 중간 자리 필요', pl2 is None)
pl3 = core.upright2_plan(bx, by, -30.0, 14 * math.cos(0.5), 14 * math.sin(0.5), cfg, k, L)
chk('11 색종이가 가까우면(14cm) 불가', pl3 is None)
cfg.update({'upright_place': {'enabled': True}})
app.ZONES['plastic'] = {'x': round(zx, 2), 'y': round(zy, 2), 'ts': time.time() + 1e6, 'name': 'red_zone', 'len_cm': 5, 'wid_cm': 5}
ev = {}
oop = A.open_grip
def og_(openg, ms=400):
    ev.setdefault('open', []).append(list(arm.cmd)); return oop(openg, ms)
A.open_grip = og_
ocl = A.close_grip
def cl_(cc, start, extra_squeeze=0):
    ev.setdefault('close', []).append(list(arm.cmd)); return ocl(cc, start, extra_squeeze)
A.close_grip = cl_
o3 = dict(o2, x=round(bx, 2), y=round(by, 2), neck_table=150.0, axis_table=-30.0)
rec = A.pick_one(dict(o3), 'bin')
c1, op = ev['close'][-1], ev['open'][-1]
t1, t2 = core.fk(c1[:4], k), core.fk(op[:4], k)
tl2 = base_down(math.degrees(math.atan2(t1[1], t1[0])), t1[3], c1[4], -30.0, math.degrees(math.atan2(t2[1], t2[0])), t2[3], op[4])
chk('12 흐름(바로): 쥔 자세 → 놓는 자세에서 병 밑면이 아래 (실제 명령 각도로 계산)', rec.get('plan') == 'upright' and rec['upright']['mode'] == 'direct' and tl2 < 9 and rec.get('ok'),
    (rec.get('stage'), round(tl2, 1)))
chk('13 놓는 위치 = 색종이, 병 바닥 높이 1~2cm', abs(t2[0] - zx) < 0.3 and abs(t2[1] - zy) < 0.3 and 0.9 <= t2[2] - 3.75 <= 2.2, [round(v, 2) for v in t2])
ev.clear()
o4 = dict(o2, x=15.0, y=4.0, neck_table=math.degrees(math.atan2(4, 15)), axis_table=15.0)     # 가깝고 밑면이 로봇 쪽
app.vision.objects = []
rec = A.pick_one(dict(o4), 'bin')
chk('14 흐름(중간 자리): 가까운 병 → 중간 자리에 밑면 바깥으로 놓고 다시 쥐어 세움', rec.get('plan') == 'upright' and rec['upright']['mode'] == 'stage'
    and len(ev.get('close', [])) == 2 and len(ev.get('open', [])) == 2 and rec.get('ok'), (rec.get('stage'), rec.get('upright')))
o5 = dict(o4)
o5.pop('neck_table')
rec = A.pick_one(dict(o5), 'bin')
chk('15 목 방향을 모르면 평소처럼 눕혀 놓음', rec.get('plan') != 'upright' and rec.get('ok'), rec.get('plan'))
app.ZONES['plastic'] = {'x': 12.0, 'y': -6.0, 'ts': time.time() + 1e6, 'name': 'red_zone', 'len_cm': 5, 'wid_cm': 5}
rec = A.pick_one(dict(o3), 'bin')
chk('16 색종이가 가까우면(13cm) 평소처럼 눕혀 놓음', rec.get('plan') != 'upright' and rec.get('ok'), rec.get('plan'))
A.open_grip = oop; A.close_grip = ocl
A.close_grip = ocg; del A.holding; A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
