# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 11-30 그리퍼 닫기: 확인 밀기(early stopping) + 실제 손가락 틈(URDF 표)으로 판단 — 서보 모형으로 검증
import sys, os, time, math, random
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t55')
os.makedirs(WORK + '/data_t55', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core
cfg = app.cfg; A = app.auto; arm = app.arm
cfg.update({'always_close': False})   # 12-07: 이 시험은 단계별 막힘 감지(예전 방식) 자체를 검사 — 기본 '무조건 닫기'는 t73
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
class Servo:
    """6번 서보 모형: 명령으로 가되 물체(막는 각도)에서 멈춤. soft = 밀 때마다 조금씩 눌림(최소 두께까지). slow = 처음 몇 번 늦게 따라옴"""
    def __init__(self, block=None, soft_step=0.0, block_min=None, slow=0, noise=1.0, seed=0):
        self.pos, self.block, self.soft_step, self.block_min, self.slow, self.noise = 60.0, block, soft_step, block_min, slow, noise
        self.rng = random.Random(seed); self.n = 0
    def write(self, sid, a, ms=0):
        if sid != 6:
            return
        self.n += 1
        tgt = float(a)
        if self.slow and self.n <= self.slow:
            tgt = self.pos + (tgt - self.pos) * 0.3          # 느린 서보: 이번엔 30%만
        if self.block is not None and tgt > self.block:
            if self.soft_step and self.block_min is not None:
                self.block = min(self.block_min, self.block + self.soft_step)   # 누르면 조금 더 눌림
            tgt = min(tgt, self.block)
        self.pos = tgt
    def read(self, sid):
        return self.pos + self.rng.uniform(-self.noise, self.noise)
def run(sv, name, full=False):
    arm.sim = False; A.dry_run = False
    ow, orr = arm.write, arm.read
    arm.write, arm.read = sv.write, sv.read
    _s = time.sleep; app.time.sleep = lambda *_: None
    try:
        cc = dict(app.class_cfg(name))
        if full:
            cc['grip_min'] = cc['grip_close']
        g = A.close_grip(cc, cfg['gripper_open'])
        if full:
            g['full'] = True
        h = A.holding(cc, g)
    finally:
        arm.write, arm.read = ow, orr; arm.sim = True; app.time.sleep = _s
    return g, h
print('== 딱딱한 물체 / 빈손')
g, h = run(Servo(block=core.grip_servo_for_width(3.8)), 'yakult')
chk('1 야쿠르트(지름 3.8): 막힘 감지 + 손가락 틈 ≈ 3.8cm + 쥐고 있음', g['contact'] and abs(g['gap_cm'] - 3.8) < 0.3 and h is True, (g['at'], g['gap_cm'], h))
g, h = run(Servo(block=None), 'yakult')
chk('2 빈손: 끝까지 닫힘 → 빈손', not g['contact'] and h is False, (g.get('gap_cm'), h))
print('== 느린 서보 (예전: 덜 닫힌 걸 물체로 착각해 일찍 멈춤)')
old_push = cfg.get('grip_confirm_push', 2)
cfg.update({'grip_confirm_push': 0})
g0, _ = run(Servo(block=None, slow=4), 'yakult')
cfg.update({'grip_confirm_push': old_push})
g1, h1 = run(Servo(block=None, slow=4), 'yakult')
chk('3 확인 밀기 없으면 빈 그리퍼인데 일찍 멈춤 (예전 동작 재현)', g0['contact'], (g0.get('at'), g0.get('gap_cm')))
chk('4 확인 밀기 있으면 끝까지 닫고 빈손으로 바르게 판단', not g1['contact'] and h1 is False, (g1.get('gap_cm'), h1))
print('== 말랑한 물체 (끝까지 닫기, 최대 각도 176)')
for nm, t in (('vinyl_bag', 0.5), ('paper_ball', 1.0), ('snack_wrapper', 0.35)):
    sv = Servo(block=core.grip_servo_for_width(t + 1.5), soft_step=4.0, block_min=core.grip_servo_for_width(t))
    g, h = run(sv, nm, full=True)
    chk(f'5 {nm}(눌린 두께 {t}cm): 쥐고 있음으로 판단', h is True, (round(sv.pos, 1), g.get('gap_cm'), cfg['classes'][nm]['grip_close']))
    g, h = run(Servo(block=None), nm, full=True)
    chk(f'6 {nm} 빈손 → 빈손', h is False, g.get('gap_cm'))
chk('7 말랑한 물체 최대 각도: 빈 그리퍼 틈 ≤ 0.3cm', all(core.grip_geom(cfg['classes'][n]['grip_close'])[0] <= 0.3 for n in ('vinyl_bag', 'paper_ball', 'snack_wrapper')),
    {n: round(core.grip_geom(cfg['classes'][n]['grip_close'])[0], 2) for n in ('vinyl_bag', 'paper_ball', 'snack_wrapper')})
print('== 11-30 3차: 기본 = 끝까지 닫기 (176), 막히면 그 자리에서 멈춤')
def run_full(sv, name):
    arm.sim = False; A.dry_run = False
    ow, orr = arm.write, arm.read
    arm.write, arm.read = sv.write, sv.read
    _s = time.sleep; app.time.sleep = lambda *_: None
    try:
        cc = dict(app.class_cfg(name), grip_close=float(cfg['grip_full']['servo']))
        g = A.close_grip(cc, cfg['gripper_open']); g['full'] = True
        h = A.holding(cc, g)
    finally:
        arm.write, arm.read = ow, orr; arm.sim = True; app.time.sleep = _s
    return g, h
for nm, w in (('yakult', 3.8), ('carton', 4.5), ('yogurt_cup', 5.0)):
    blk = core.grip_servo_for_width(w)
    g, h = run_full(Servo(block=blk), nm)
    # 12-01 3차 기본: 막히면 176 으로 잠깐 최대로 눌렀다가, 실제로 멈춘 각도 + 12°(야쿠르트 14°)로 유지 (계속 최대 힘 아님)
    hs = max(app.class_cfg(nm).get('grip_squeeze', 8), cfg['grip_full'].get('hold_squeeze', 12))
    chk(f'8 {nm}({w}cm): 막힌 자리 감지 + 176 으로 눌러 봄 + 멈춘 각도 + {hs}° 로 유지',
        g['contact'] and abs(g['gap_cm'] - w) < 0.3 and g.get('press') and abs(g['cmd'] - (max(g['at'], g['press']['at']) + hs)) < 1.5 and g['cmd'] < 170 and h is True,
        (round(g['at'], 1), g.get('press'), g['cmd'], g['gap_cm'], h))
    cfg.update({'grip_full': {'hold_max': False}})
    g2, h2 = run_full(Servo(block=blk), nm)
    cfg.update({'grip_full': {'hold_max': True}})
    sq = app.class_cfg(nm).get('grip_squeeze', cfg.get('grip_squeeze', 8))
    chk(f'8b {nm}: 최대 힘 끄면 예전처럼 막힌 각도 + 조이기',
        g2['contact'] and abs(g2['cmd'] - (g2['at'] + sq)) < 1e-6 and g2['cmd'] < 170 and h2 is True, (round(g2['at'], 1), g2['cmd']))
g, h = run_full(Servo(block=None), 'carton')
chk('9 빈손: 176 까지 닫힘 → 빈손', not g['contact'] and h is False, (g.get('gap_cm'), h))
g, h = run_full(Servo(block=None, slow=4), 'carton')
chk('10 느린 서보 + 빈손: 일찍 멈추지 않고 끝까지 → 빈손', not g['contact'] and h is False, (g.get('gap_cm'), h))
for nm, t in (('vinyl_bag', 0.5), ('paper_ball', 1.0)):
    g, h = run_full(Servo(block=core.grip_servo_for_width(t + 1.5), soft_step=4.0, block_min=core.grip_servo_for_width(t)), nm)
    chk(f'11 {nm}: 눌리며 닫히다 멈춤 → 쥐고 있음', h is True, (g.get('gap_cm'), g.get('contact')))
rows = [r for r in app.RULES if r[1] == 'grip_full.enabled']
chk('12 규칙 탭 켜기/끄기', len(rows) == 1 and rows[0][4] is True, rows)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
