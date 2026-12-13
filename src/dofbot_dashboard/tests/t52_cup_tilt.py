# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 뒤집혀 선 요플레 → 선 야쿠르트처럼 비스듬히 잡기 (11-30)
import sys, os, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t52')
os.makedirs(WORK + '/data_t52', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core
cfg = app.cfg
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
def cup(x, y, kind='inverted', **kw):
    return {'name': 'yogurt_cup', 'x': x, 'y': y, 'cup': {'kind': kind, 'pose': 'standing'}, 'wid_cm': 6.0, **kw}
cc = dict(app.class_cfg('yogurt_cup')); h = float(cc['height'])
pts = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for r in (13, 15, 17, 19, 21, 23) for a in (-50, -25, 0, 25, 50)]
plans = [app.grasp_plan(cup(x, y), cc, False, (), open_servo=10) for x, y in pts]
n_tilt = sum(p['id'] == 'tilt' for p in plans)
print('위치', len(pts), '곳 중 비스듬히', n_tilt, '· 기울기', sorted({p.get('pitch') for p in plans if p['id'] == 'tilt'}))
chk('1 뒤집힌 컵 기본 = 비스듬히 (닿는 곳 대부분)', n_tilt >= 0.8 * len(pts), f'{n_tilt}/{len(pts)}')
t = [p for p in plans if p['id'] == 'tilt']
chk('2 집는 높이 = 몸통 (h-1.6 ~ h-1)', all(h - 1.6 - 1e-6 <= p['grasp_z'] <= h - 1.0 + 1e-6 for p in t), str(sorted({p['grasp_z'] for p in t})))
chk('3 열림 = 뒤집힌 컵 열림(10)', all(p.get('open') == 10.0 for p in t))
chk('4 실패하면 다음은 몸통 수직 잡기', all(p['alts'] == ['tilt', 'inv_body', 'base'] for p in t))
p2 = app.grasp_plan(cup(18, 0), cc, False, ('tilt',), open_servo=10)
chk('5 tilt 제외 → inv_body', p2['id'] == 'inv_body', p2['id'])
p3 = app.grasp_plan(cup(18, 0, kind='upright', wid_cm=7.5), cc, False, (), open_servo=10)
chk('6 입구 위 컵은 그대로 벽 잡기', p3['id'] == 'wall', p3['id'])
p4 = app.grasp_plan(cup(18, 0, pose_unsure={'why': 'x'}), cc, False, (), open_servo=10)
chk('7 자세 애매 요플레 → 비스듬히 (11-30 2차, 예전 = 위에서 수직)', p4['id'] == 'tilt' and p4.get('from') == 'pose_unsure', p4['id'])
cfg.update({'tilt_grasp': {'cup_inverted': False}})
p5 = app.grasp_plan(cup(18, 0), cc, False, (), open_servo=10)
chk('8 규칙 끄면 예전처럼 몸통 수직', p5['id'] == 'inv_body', p5['id'])
cfg.update({'tilt_grasp': {'cup_inverted': True}})
yk = dict(app.class_cfg('yakult'))
p6 = app.grasp_plan({'name': 'yakult', 'x': 18, 'y': 0, 'wid_cm': 3.8}, yk, False, (), open_servo=cfg['gripper_open'])
chk('9 선 야쿠르트는 그대로 비스듬히', p6['id'] == 'tilt', p6['id'])
# 손바닥이 컵 위(바닥 면)에 안 닿는지 경로 전체 다시 검사
L = core.finger_len_cm(cfg, 10); bad = 0
for (x, y), p in zip(pts, plans):
    if p['id'] != 'tilt':
        continue
    path = core.descent_pitches(x, y, h + cfg['approach_height'], p['grasp_z'], p['pitch'], cfg['kin'], cfg['limits'])
    r = math.hypot(x, y)
    bad += any(core._palm_hits(r, z_, p_, L, 2.2, r, 2.75, h, 0.0) for z_, p_, _ in path)
chk('10 손바닥이 컵에 안 닿음 (경로 전체)', bad == 0, f'닿음 {bad}')
print('== 11-30 2차: 요플레 입구 위만 빼고 비스듬히 (누움·자세 애매 포함)')
pu = app.grasp_plan(cup(18, 0, kind=None, pose_unsure={'why': 'x'}), cc, False, (), open_servo=10)
chk('14 자세 애매 요플레 → 비스듬히 (기록용 from=pose_unsure)', pu['id'] == 'tilt' and pu.get('cup') == 'unsure' and pu.get('from') == 'pose_unsure', pu)
lc = app.lying_cup_pc('yogurt_cup')
ccl = dict(cc, height=lc['height'], grasp_z=lc['grasp_z'], round=False)
plie = app.grasp_plan(cup(18, 3, kind=None, lying_cup=True, lying=True, axis_table=30.0, grasp_shift=[0.8, 0.3]), ccl, True, (), open_servo=10)
chk('15 누운 요플레: 비스듬히로 몸통 가운데(±0.5cm)를 못 쥐면 원래 누운 컵 계획 (손가락 3.2cm·손바닥 닿음)', (plie['id'] == 'tilt' and plie['grasp_z'] <= lc['grasp_z'] + 0.5) or plie['id'] != 'tilt', (plie.get('id'), plie.get('grasp_z'), lc['grasp_z']))
chk('16 누운 요플레 손가락 방향 = 컵 축에 수직 (그대로)', abs(app.grip_dir_table({'name': 'yogurt_cup', 'x': 18, 'y': 3, 'lying': True, 'axis_table': 30.0}) - 120.0) < 1e-6)
pup = app.grasp_plan(cup(18, 0, kind='upright', wid_cm=7.5), cc, False, (), open_servo=10)
chk('17 입구 위 선 요플레 → 벽 잡기 그대로', pup['id'] == 'wall', pup['id'])
cfg.update({'tilt_grasp': {'cup_inverted': False}})
a1 = app.grasp_plan(cup(18, 0, kind=None, pose_unsure={'why': 'x'}), cc, False, (), open_servo=10)
a2 = app.grasp_plan(cup(18, 0), cc, False, (), open_servo=10)
chk('18 규칙 끄면 예전 (애매 = 위에서 수직, 뒤집힘 = 몸통 수직)', a1['id'] == 'base' and a2['id'] == 'inv_body', (a1['id'], a2['id']))
cfg.update({'tilt_grasp': {'cup_inverted': True}})
rows = [r for r in app.RULES if r[1] == 'tilt_grasp.cup_inverted']
chk('19 규칙 탭에 켜기/끄기', len(rows) == 1 and '자세 애매' in rows[0][2], rows)
print('== 11-30 폭 검사: 요플레·종이공은 제외 안 함, 키 큰 물체는 원근 보정한 폭으로')
mk = lambda nm, w, **kw: {'name': nm, 'category': app.category_of(nm), 'conf': 0.9, 'x': 16.0, 'y': -6.0, 'r': 17.1, 'wid_cm': w, **kw}
dropped = app.rank_candidates([mk('yogurt_cup', 7.7), mk('paper_ball', 6.4), mk('carton', 6.3), mk('yakult', 4.2)], [])['dropped']
dn = [d[0]['name'] for d in dropped]
chk('11 요플레 7.7·종이공 6.4 → 제외 안 함', 'yogurt_cup' not in dn and 'paper_ball' not in dn, dropped)
chk('12 종이팩(키 6cm) 위에서 6.3 → 실제 약 5.7 → 제외 안 함', 'carton' not in dn, app.grip_width_cm(mk('carton', 6.3), dict(app.class_cfg('carton'))))
dropped = app.rank_candidates([mk('carton', 8.0)], [])['dropped']
chk('13 정말 넓은 상자(8cm)는 여전히 제외', len(dropped) == 1, dropped)
print('ALL OK' if all(res.values()) else 'FAILS ' + str([k for k, v in res.items() if not v]))
