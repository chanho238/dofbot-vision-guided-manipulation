# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-07 재질 자리 확정: 성공한 재질은 남은 개수만큼만 (small 비닐 성공 → 비닐 0, full → 1) · LLM 보조 기준 0.8
import sys, os, json
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t73')
os.makedirs(WORK + '/data_t73', exist_ok=True)
os.environ.pop('ANTHROPIC_API_KEY', None)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, llm_assist as LA
cfg = app.cfg; V = app.vision
V.enabled = False
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
def ob(name, conf, x, y, **k):
    return {'name': name, 'conf': conf, 'x': x, 'y': y, 'category': app.category_of(name), 'votes': '4/4', **k}
cfg.update({'exam_set': 'small', 'exam_set_auto': False})
V.run_placed = ['vinyl_bag']
o1 = ob('vinyl_bag', 0.6, 15, 5, alt=[{'name': 'yakult', 'conf': 0.3}]); o2 = ob('carton', 0.9, 18, -5)
ch = app.material_cap([o1, o2], V)
chk('small: 비닐 성공 뒤 비닐로 본 물체 → 플라스틱', o1['name'] == 'yakult' and o1['category'] == 'plastic', str(ch))
chk('small: 종이는 그대로', o2['name'] == 'carton')
cfg.update({'exam_set': 'full'})
V.run_placed = ['vinyl_bag']
a = ob('snack_wrapper', 0.9, 15, 5); b = ob('vinyl_bag', 0.55, 12, 8, alt=[{'name': 'yogurt_cup', 'conf': 0.2}])
others = [ob('carton', 0.9, 20, 0), ob('paper_ball', 0.9, 20, 5), ob('yakult', 0.9, 14, -8)]
ch = app.material_cap([a, b] + others, V)
chk('full: 비닐 1개 성공 → 비닐 1개만 남김 (신뢰도 높은 쪽)', a['name'] == 'snack_wrapper' and b['category'] == 'plastic' and b['name'] == 'yogurt_cup', str(ch))
V.run_placed = []
a = ob('snack_wrapper', 0.9, 15, 5); b = ob('vinyl_bag', 0.55, 12, 8)
chk('full: 성공 전에는 비닐 2개 그대로', not app.material_cap([a, b] + others, V) and b['name'] == 'vinyl_bag')
z = ob('vinyl_bag', 0.9, 2, 20, in_zone=True); y = ob('vinyl_bag', 0.7, 12, 8)
cfg.update({'exam_set': 'small'})
app.material_cap([z, y, ob('carton', 0.9, 20, 0)], V)
chk('small: 색종이 안 비닐도 자리 차지', y['category'] == 'plastic')
y2 = ob('vinyl_bag', 0.7, 12, 8, llm={'material': 'vinyl', 'used': True})
V.run_placed = ['snack_wrapper']
app.material_cap([y2, ob('carton', 0.9, 20, 0)], V)
chk('LLM 이 다 찬 재질을 말해도 소거법 우선', y2['category'] == 'plastic' and y2['llm'].get('capped'))
chk('LLM 기본 기준 0.8', float(LA.conf_of(cfg)['conf_below']) == 0.8 and LA.DEFAULTS['conf_below'] == 0.8)
chk('0.79 는 물어봄, 0.8 은 안 물어봄', LA.needs_help({'name': 'carton', 'conf': 0.79, 'x': 1}, cfg, app.is_known)
    and not LA.needs_help({'name': 'carton', 'conf': 0.8, 'x': 1}, cfg, app.is_known))

# 12-07 닿는지 애매한 물체 직접 시도
A = app.auto
cfg.data.setdefault('work_area', {})['poly_cm'] = None
far = ob('carton', 0.95, 23, -15, tid=3, pickable=False, in_workspace=False)
inz = ob('yakult', 0.9, 16, -21, tid=4, in_zone='plastic', pickable=False)
tries = {}
e = A._edge_reach([far, inz], [], [], [], tries)
chk('후보 없을 때 작업판 안 먼 종이팩 → 직접 시도 대상', e is far)
chk('실제 도달 실패 자리는 다시 안 함', A._edge_reach([far], [], [(23, -15)], [], tries) is None)
chk('같은 자리 3번까지만', A._edge_reach([far], [], [], [], {(23, -15): 3}) is None)
chk('너무 먼 것(반경+6 밖)은 안 함', A._edge_reach([ob('carton', 0.9, 30, -20, tid=5, pickable=False)], [], [], [], {}) is None)
chk('순위에서 도달로 빠진 자리도 시도', A._edge_reach([ob('carton', 0.9, 23, -15, tid=6, pickable=True)], [(23, -15)], [], [(23, -15)], {}) is not None)

import core
# 12-07 바닥 근처에서 막히면 그 자리에서 쥐기
arm = app.arm
o_sim, o_mw, o_rd = arm.sim, arm.move_and_wait, arm.read
cmdz = {}
def mw(sv, ms=0, stop=None, settle=0.0, **k):
    cmdz['sv'] = list(sv); return True
def lag_read(sid):
    return (cmdz['sv'][sid - 1] + 20) if 'sv' in cmdz and sid in (2, 3, 4) else 0
arm.sim, arm.move_and_wait, arm.read = False, mw, lag_read
A.dry_run = False
cfg.update({'collision_detect': True, 'collision_near_cm': 2.0, 'always_close': False})
r1 = A.line(16, 0, 4.0, 2.0, 90, 60, 600, steps=4, z_goal=2.0)
chk('목표 2cm 안에서 막힘 → 실패 아님 (그 자리에서 쥠)', r1 is True and A.near_contact and A.near_contact['goal'] == 2.0, (r1, A.near_contact))
A.near_contact = None
r2 = A.line(16, 0, 12.0, 8.0, 90, 60, 600, steps=4, z_goal=2.0)
chk('목표보다 훨씬 위에서 막힘 → 예전처럼 충돌', r2 == 'collision' and not A.near_contact, r2)
cfg.update({'collision_near_cm': 0})
chk('0 = 끔 → 바닥 근처도 충돌', A.line(16, 0, 4.0, 2.0, 90, 60, 600, steps=4, z_goal=2.0) == 'collision')
cfg.update({'collision_near_cm': 2.0, 'always_close': True})
A.near_contact = None
chk('무조건 닫기: 훨씬 위에서 막혀도 그 자리에서 쥠', A.line(16, 0, 12.0, 8.0, 90, 60, 600, steps=4, z_goal=2.0) is True and A.near_contact)
arm.sim, arm.move_and_wait, arm.read = o_sim, o_mw, o_rd
chk('선 병 같은 기울기로 놓기 기본 켬 (야쿠르트·컵)', cfg['stand_keep']['enabled'] and 'yakult' in cfg['stand_keep']['classes'])

import time as _t
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.ZONES['plastic'] = {'x': 16.0, 'y': -18.0, 'ts': _t.time() + 100, 'category': 'plastic'}
A.t_start = _t.time(); A.dry_run = False
cfg.update({'tilt_grasp': {'enabled': False}})
yk = {'name': 'yakult', 'category': 'plastic', 'conf': 0.9, 'x': 17.0, 'y': 3.0, 'r': 17.3, 'box': [0, 0, 40, 40], 'u': 300, 'v': 200,
      'lying': False, 'axis_table': None, 'in_workspace': True, 'cap_ring': 0.0}
rr = A.pick_one(dict(yk), 'bin')
chk('선 야쿠르트 수직으로 쥐어도 같은 기울기로 살포시 놓기', rr.get('plan') != 'tilt' and rr.get('stand_keep') and rr.get('keep_pitch') is not None and rr.get('ok'),
    (rr.get('plan'), rr.get('keep_pitch'), rr.get('stage')))

# 12-07 마지막에 남은 '닿는지 애매한' 종이팩을 실제 자동 분류 흐름에서 집는지 (관측만 반복하지 않음)
import math as _m, numpy as _np
img_ = _np.full((480, 640, 3), 60, _np.uint8)
mk_ = lambda nm, cat, x, y, conf, **k: dict({'name': nm, 'category': cat, 'conf': conf, 'x': x, 'y': y, 'r': _m.hypot(x, y), 'in_workspace': True,
                                   'pickable': True, 'box': [0, 0, 10, 10], 'u': 300, 'v': 200}, **k)
objs_ = [mk_('yakult', 'plastic', 17.0, 4.0, 0.9), mk_('carton', 'paper', 23.0, -15.0, 0.95, in_workspace=False, pickable=False)]
done_, tries_ = set(), []
def av_(cam=None):
    V.last_img = img_
    return [dict(o, x=14.0, y=14.0, in_zone=o['category'], pickable=False) if o['name'] in done_ else dict(o) for o in objs_], img_
def pk_(o_, place='bin', hint=None):
    tries_.append(o_['name']); done_.add(o_['name'])
    return {'obj': o_['name'], 'category': o_['category'], 'rid': len(tries_), 'ok': True, 'stage': '완료', 'sec': 1, 'released': True,
            't_lift': 1.0, 'drop_move': {'code': 'ok', 'arrived': True}}
oav, ogp, opk, oen = V.analyze_voted, A.go_pose, A.pick_one, app.exam_n
V.analyze_voted = av_; A.go_pose = lambda *a_, **k_: True; A.pick_one = pk_
cfg.update({'exam_set': 'custom', 'time_limit_s': 120}); app.exam_n = lambda: 2
app.calib['top'].H = _np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
t0_ = _t.time(); A.start()
while A.running and _t.time() - t0_ < 60: _t.sleep(0.1)
V.analyze_voted, A.go_pose, A.pick_one, app.exam_n = oav, ogp, opk, oen
lg_ = [h.get('event', '') for h in A.history]
chk('마지막 남은 먼 종이팩(가벼운 도달 검사 불통과)도 자동으로 집음', tries_ == ['yakult', 'carton'] and any('닿는지 애매' in l for l in lg_), (tries_, [l for l in lg_ if '애매' in l or '후보 없음' in l][:3]))

cfg.data.setdefault('work_area', {})['poly_cm'] = [[10, -10], [20, -10], [20, 10], [10, 10]]
chk('작업판 저장값 밖이어도 반경+3cm 안이면 시도 (판 밖 먼 물건은 아님)',
    A._edge_reach([ob('carton', 0.9, 23, -15, tid=7, pickable=False)], [], [], [], {}) is not None
    and A._edge_reach([ob('carton', 0.9, 25, -20, tid=8, pickable=False)], [], [], [], {}) is None)
cfg.data['work_area']['poly_cm'] = None
wide_ = ob('carton', 0.95, 18, -6, tid=9, box_face='wide', wid_cm=6.5, len_cm=10.0)
rk_ = app.rank_candidates([wide_], [wide_])
chk('누운 종이팩(상자)은 폭이 그리퍼보다 넓어 보여도 후보에서 안 뺌', rk_['order'] and not rk_['dropped'], rk_['dropped'])
chk('폭 검사로 빠진 물체도 마지막에 직접 시도', A._edge_reach([ob('yogurt_cup', 0.9, 18, -6, tid=10, pickable=True)], [(18, -6)], [], [(18, -6)], {}) is not None)
for yy_, want_ in ((0.0, 0.0), (12.0, 0.84)):
    r_ = A.pick_one(dict(yk, x=16.0, y=yy_), 'bin')
    got_ = (r_.get('grasp_z_corr') or {}).get('dz', 0.0)
    chk(f'선 야쿠르트 y={yy_:.0f} → 집는 높이 {want_}cm 낮춤', abs(got_ - want_) < 0.02, (got_, r_.get('stage')))
# 12-07 그리퍼는 어떤 경우에도 닫힘
w6 = []
o_sim, o_wr, o_rd, o_mw = arm.sim, arm.write, arm.read, arm.move_and_wait
cur6 = {'a': 60.0}
def wr6(sid, ang, ms=0):
    if sid == 6: w6.append(float(ang)); cur6['a'] = float(ang)
arm.sim, arm.write = False, wr6
arm.read = lambda sid: (cur6['a'] - 10.0) if sid == 6 else 90.0     # 서보가 늘 10° 늦게 읽힘 (예전엔 첫 단계에서 '막힘' → 거의 안 닫힘)
A.dry_run = False; cfg.update({'adaptive_grip': True, 'always_close': False})
g1 = A.close_grip({'grip_close': 180.0, 'soft_close': True}, 60.0)
chk('말랑한 물체: 막힘 감지 없이 180° 까지 바로 닫음', w6 and w6[-1] == 180.0 and g1.get('soft_direct'), w6[-3:])
w6.clear(); cur6['a'] = 60.0
g2 = A.close_grip({'grip_close': 180.0, 'expect_w': 3.0}, 60.0)
chk('물체 폭(3cm)보다 훨씬 넓은 자리의 막힘은 무시하고 계속 닫음', g2.get('contact') and core.grip_geom(g2['at'])[0] <= 4.6 and max(w6) > 100, (g2.get('at'), max(w6)))
cfg.update({'always_close': True}); w6.clear(); cur6['a'] = 60.0
arm.read = lambda sid: min(cur6['a'], 120.0) if sid == 6 else 90.0      # 120° 에서 물체에 막힘
g3 = A.close_grip({'grip_close': 180.0}, 60.0)
chk('무조건 닫기: 180° 로 바로 닫고, 120° 에서 막히면 120+12° 로 쥔 채 유지', w6[0] == 180.0 and g3.get('contact') and g3['cmd'] == 132.0, (w6, g3.get('cmd')))
w6.clear(); cur6['a'] = 60.0
arm.read = lambda sid: cur6['a'] if sid == 6 else 90.0
g4 = A.close_grip({'grip_close': 180.0}, 60.0)
chk('무조건 닫기: 빈손이면 180° 끝까지 (빈손 판정 가능)', w6 == [180.0] and not g4.get('contact') and g4.get('full'), (w6, g4))
arm.sim, arm.write, arm.read, arm.move_and_wait = o_sim, o_wr, o_rd, o_mw
print('ALL', 'PASS' if all(res.values()) else 'FAIL', f'{sum(res.values())}/{len(res)}')
