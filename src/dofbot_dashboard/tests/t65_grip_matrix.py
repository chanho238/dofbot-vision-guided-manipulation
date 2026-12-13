# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01 3차: 6개 물체 × 자세별 그리퍼 닫기 → 들 때·옮길 때 판정 (서보 모형). 쥐고 있는데 '빈손/떨어뜨림'으로 끝나는 경우,
#            빈손인데 '쥠'으로 보는 경우가 없는지. 서보가 모르는 경우(말랑·얇은 벽)는 위 카메라 확인으로 넘어가는지
import sys, os, time, math, random
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t65')
os.makedirs(WORK + '/data_t65', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core
cfg = app.cfg; A = app.auto; arm = app.arm
cfg.update({'always_close': False})   # 12-07: 이 시험은 단계별 막힘 감지(예전 방식) 자체를 검사 — 기본 '무조건 닫기'는 t73
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
S = core.grip_servo_for_width
class Servo:
    """6번 서보: 명령으로 가되 물체에 막힘. soft: 밀 때마다 soft_step 씩 눌림(최소 두께까지). stop: 빈 그리퍼가 기계적으로 서는 각도"""
    def __init__(self, w=None, wmin=None, soft_step=0.0, stop=179.6, noise=0.8, seed=0):
        self.pos = 60.0; self.block = None if w is None else S(w); self.bmin = None if wmin is None else S(wmin)
        self.soft_step, self.stop, self.noise, self.rng = soft_step, stop, noise, random.Random(seed)
        self.last = 60.0
    def release(self):
        """물체가 빠짐 → 서보가 마지막 명령 각도까지 감"""
        self.block = self.bmin = None; self.pos = min(self.last, self.stop)
    def write(self, sid, a, ms=0):
        if sid != 6:
            return
        self.last = float(a)
        t = min(float(a), self.stop)
        if self.block is not None and t > self.block:
            if self.soft_step and self.bmin is not None:
                self.block = min(self.bmin, self.block + self.soft_step)
            t = min(t, self.block)
        self.pos = t
    def read(self, sid):
        return self.pos + self.rng.uniform(-self.noise, self.noise)
def patched(sv, fn):
    arm.sim = False; A.dry_run = False
    ow, orr = arm.write, arm.read
    arm.write, arm.read = sv.write, sv.read
    _s = time.sleep; app.time.sleep = lambda *_: None
    try:
        return fn()
    finally:
        arm.write, arm.read = ow, orr; arm.sim = True; app.time.sleep = _s
gf = cfg['grip_full']; soft_cls = cfg['grip_auto']['full_close_classes']
# (물체, 자세, 계획, 처음 닿는 폭, 끝까지 눌렀을 때 최소 폭, 한 번 밀 때 눌리는 각도)
CASES = [('yakult', '선 병(비스듬히)', 'tilt', 3.8, 3.6, 1.0), ('yakult', '누움', 'base', 3.8, 3.6, 1.0),
         ('yakult', '세워 놓기 쥐기', 'upright', 3.8, 3.6, 1.0),
         ('yogurt_cup', '입구 위(벽 잡기)', 'wall', 0.12, 0.1, 0.0), ('yogurt_cup', '뒤집힘(비스듬히)', 'tilt', 5.2, 3.8, 3.0),
         ('yogurt_cup', '누움', 'base', 5.0, 3.6, 3.0),
         ('carton', '선 상자', 'box', 4.0, 3.6, 1.0), ('carton', '누움 넓은 면 위', 'box', 5.5, 5.0, 1.0), ('carton', '누움 좁은 면 위', 'box', 4.0, 3.6, 1.0),
         ('paper_ball', '아무 자세', 'base', 3.5, 1.5, 4.0), ('vinyl_bag', '구겨짐', 'base', 2.5, 0.5, 4.0), ('snack_wrapper', '구겨짐', 'base', 1.2, 0.3, 4.0),
         ('vinyl_bag', '납작(두 겹)', 'base', 0.3, 0.12, 4.0), ('snack_wrapper', '납작(두 겹)', 'base', 0.25, 0.12, 4.0)]
rows = []
for nm, pose, plan, w0, wmin, st in CASES:
    def one(sv_):
        cc = dict(app.class_cfg(nm), grip_close=float(gf['wall_servo'] if plan == 'wall' else gf['soft_servo'] if nm in soft_cls else gf['servo']))
        g = A.close_grip(cc, cfg['gripper_open']); g['full'] = True
        return cc, g, A.holding(cc, g)
    sv = Servo(w0, wmin, st)
    cc, g, lift = patched(sv, lambda: one(sv))
    soft = nm in soft_cls or plan == 'wall'
    carry = patched(sv, lambda: A.holding(cc, g))                    # 옮기는 중 (그대로 쥠)
    lift_route = '서보: 쥠' if lift is True else ('위 카메라 확인 (서보로 못 잼)' if lift is False else '모름')
    carry_route = '서보: 쥠' if carry is True else ('위 카메라·손목 (말랑·얇은 벽은 서보로 판정 안 함)' if soft else '⚠ 떨어뜨림으로 판정')
    sv.release()                                                      # 물체가 빠짐 → 서보가 명령까지 닫힘
    drop = patched(sv, lambda: A.holding(cc, g))
    drop_route = '서보: 떨어뜨림 감지' if drop is False else ('⚠ 못 알아챔' if not soft else '위 카메라 확인')
    rows.append((nm, pose, w0, g.get('gap_cm'), (g.get('press') or {}).get('at'), round(g['cmd'], 1), lift_route, carry_route, drop_route, g.get('contact'), soft, lift, carry, drop))
print(f"{'물체':14s}{'자세':18s}{'폭':>5s}{'멈춘 틈':>8s}{'눌러 본 각':>9s}{'유지 명령':>9s}  들 때 / 옮길 때 / 빠지면")
for r in rows:
    print(f"{r[0]:14s}{r[1]:18s}{r[2]:5.2f}{str(r[3]):>8s}{str(r[4]):>9s}{r[5]:9.1f}  {r[6]} / {r[7]} / {r[8]}")
chk('1 쥐고 있는데 옮기는 중 "떨어뜨림"으로 끝나는 경우 없음', not any('⚠' in r[7] for r in rows), [r[:2] for r in rows if '⚠' in r[7]])
chk('2 딱딱한 물체(야쿠르트·컵 몸통·종이팩)는 들 때 서보로 바로 쥠 확인', all(r[11] is True for r in rows if not r[10]), [(r[0], r[1], r[11]) for r in rows if not r[10]])
chk('3 딱딱한 물체가 빠지면 서보가 바로 알아챔', all(r[13] is False for r in rows if not r[10]), [(r[0], r[1]) for r in rows if not r[10] and r[13] is not False])
chk('4 서보로 못 재는 경우(말랑·얇은 벽)는 실패로 끝내지 않고 위 카메라 확인으로', all(r[11] is True or r[10] for r in rows))
chk('5 유지 명령 = 멈춘 각도 + 12~14° (끝까지 176 으로 계속 버티지 않음, 과부하 방지)',
    all((r[5] < 170 or r[3] is not None and r[3] < 0.6) for r in rows if r[9]), [(r[0], r[1], r[5]) for r in rows if r[9]])
print('== 빈손 (그리퍼만 닫힘, 176 까지)')
for nm in ('yakult', 'vinyl_bag', 'paper_ball'):
    sv = Servo(None)
    cc = dict(app.class_cfg(nm), grip_close=176.0)
    g = patched(sv, lambda: A.close_grip(cc, cfg['gripper_open'])); g['full'] = True
    chk(f'6 빈손 {nm} → 빈손', patched(sv, lambda: A.holding(cc, g)) is False)
print('== 끝까지 닫았을 때 손가락 틈 vs 가장 얇게 눌린 물체')
thin = 0.12
for sv_ in (176, 179):
    print(f'   {sv_}°: 틈 {core.grip_geom(sv_)[0]:.2f}cm → 두께 {thin}cm 봉지 {"쥠" if core.grip_geom(sv_)[0] < thin else "빠짐"}')
chk('7 말랑한 물체 닫는 각도 = 179 (틈 0.05cm < 납작한 봉지 0.12cm), 176 은 틈 0.21cm 로 빠짐', core.grip_geom(gf['soft_servo'])[0] < thin < core.grip_geom(176)[0])
ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
