# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 인식 모델에 'gripper' 클래스가 있어도 집기 대상에서 빠지는지
# 구겨진 종이 크기 보조 규칙 + 1개씩 짝짓기
import sys, os
import numpy as np
os.environ['DOFBOT_DASH_DIR'] = WORK + '/data'
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app
app.cfg.update({'exam_set': 'full'})   # 이 시험은 6개 세트(재질별 2개) 기준
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cal = app.calib['top']
cal.H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])     # 12px = 1cm
print('== 크기 규칙')
def sq(cx, cy, w, h): return [[cx - w/2, cy - h/2], [cx + w/2, cy - h/2], [cx + w/2, cy + h/2], [cx - w/2, cy + h/2]]
zone_dets = [{'name': 'red_zone', 'poly': sq(100, 100, 42, 42)}, {'name': 'blue_zone', 'poly': sq(500, 100, 42, 42)}]
zc = app.zone_side_cm(zone_dets, cal)
chk('0 색종이 한 변 cm (42px = 3.5cm)', zc is not None and abs(zc - 3.5) < 0.1, zc)
def run(name='yogurt_cup', conf=0.6, w=40, h=42, zone=zc, grip=(), cx=320, cy=240):
    d = {'name': name, 'conf': conf, 'box': [cx - w/2, cy - h/2, cx + w/2, cy + h/2], 'poly': sq(cx, cy, w, h)}
    mg = app.core.mask_geometry(d['poly'])
    o = {**d, 'category': app.category_of(name)}
    ch = app.paper_size_rule(o, d, mg, cal, zone, list(grip))
    return ch, o
ch, o = run()
chk('1 색종이만 한 정사각 요거트컵(0.6) → paper_ball', ch and o['name'] == 'paper_ball' and o['category'] == 'paper' and o['size_rule']['from'] == 'yogurt_cup', o.get('size_rule'))
chk('2 모델이 자신 있으면(0.9) 그대로', not run(conf=0.9)[0])
chk('3 길쭉하면(긴/짧 1.5) 그대로', not run(w=28, h=42)[0])
chk('4 크면(색종이 × 1.43) 그대로', not run(w=58, h=60)[0])
chk('5 그리퍼와 겹치면 그대로', not run(grip=[[300, 230, 400, 300]])[0])
chk('6 다른 이름(carton)은 그대로', not run(name='carton')[0])
chk('7 색종이 크기 모름 → 절대 기준 4.5cm: 4.2cm 바꿈 / 5cm 그대로', run(w=48, h=50, zone=None)[0] and not run(w=58, h=60, zone=None)[0])
app.cfg.update({'paper_size_rule': dict(app.cfg['paper_size_rule'], enabled=False)})
chk('8 끄면 그대로', not run()[0])
app.cfg.update({'paper_size_rule': dict(app.cfg['paper_size_rule'], enabled=True)})

print('== 1개씩 짝짓기')
def ob(name, conf=0.8, votes='4/4', len_cm=None, aspect=None, nv=None, alt=None):
    o = {'name': name, 'conf': conf, 'votes': votes, 'category': app.category_of(name)}
    if len_cm: o['len_cm'] = len_cm
    if aspect: o['aspect'] = aspect
    if nv: o['name_votes'] = nv
    if alt: o['alt'] = alt
    return o
def full(**over):
    base = {c: ob(c) for c in ['carton', 'paper_ball', 'snack_wrapper', 'vinyl_bag', 'yakult', 'yogurt_cup']}
    base.update(over)
    return list(base.values())
objs = full(yakult=ob('vinyl_bag', conf=0.6))
chk('9 꺼져 있으면(기본) 안 바꿈', app.one_each_assign(objs, 3.5) == 0 and sum(o['name'] == 'vinyl_bag' for o in objs) == 2)
app.cfg.update({'one_each': dict(app.cfg['one_each'], enabled=True, mode='class')})      # 10~16: 이름별 1개씩 방식
objs = full(yakult=ob('vinyl_bag', conf=0.6))
n = app.one_each_assign(objs, 3.5)
ch = [o for o in objs if o.get('one_each')]
chk('10 비닐 2개(0.8, 0.6) + 야쿠르트 없음 → 0.6 쪽이 야쿠르트', n == 1 and ch[0]['conf'] == 0.6 and ch[0]['name'] == 'yakult' and ch[0]['category'] == 'plastic', ch[0].get('one_each') if ch else None)
objs = full(yakult=ob('vinyl_bag', conf=0.6, nv={'vinyl_bag': 1.8, 'yogurt_cup': 0.5}), yogurt_cup=ob('carton', conf=0.5))
app.one_each_assign(objs, 3.5)
names = sorted(o['name'] for o in objs)
v = [o for o in objs if o.get('name_votes')][0]
chk('11 빠진 이름 2개 → 표를 받은 이름(yogurt_cup)으로', v['name'] == 'yogurt_cup' and names == sorted(['carton', 'paper_ball', 'snack_wrapper', 'vinyl_bag', 'yakult', 'yogurt_cup']), names)
objs = [ob('vinyl_bag', 0.9), ob('vinyl_bag', 0.6, len_cm=6.3, aspect=2.0), ob('carton'), ob('snack_wrapper')]
app.one_each_assign(objs, 3.5)      # 빠짐: paper_ball, yakult, yogurt_cup — 표 없음 → 모양 (색종이 × 1.8, 2.0 = 야쿠르트)
chk('12 표가 없으면 모양으로 (길쭉·중간 크기 → yakult)', objs[1]['name'] == 'yakult', objs[1].get('one_each'))
objs = [ob('vinyl_bag', 0.9), ob('vinyl_bag', 0.6, alt=[{'name': 'paper_ball', 'conf': 0.4}]), ob('carton')]
app.one_each_assign(objs, 3.5)
chk('13 같은 화면 중복 검출의 진 이름(alt)도 표로 셈', objs[1]['name'] == 'paper_ball')
objs = full()
chk('14 중복 없으면 안 바꿈', app.one_each_assign(objs, 3.5) == 0)
objs = full(yakult=ob('vinyl_bag', 0.6)) + [{'name': 'red_zone', 'is_zone': True, 'conf': 0.9}, {'name': 'plastic cup', 'conf': 0.7}]
objs = [o for o in objs]
app.one_each_assign(objs, 3.5)
chk('15 색종이·모르는 이름은 짝짓기 대상 아님', objs[-2]['name'] == 'red_zone' and objs[-1]['name'] == 'plastic cup')
objs = [ob('vinyl_bag', 0.9), ob('vinyl_bag', 0.6)] + [ob(c) for c in ['carton', 'paper_ball', 'snack_wrapper', 'yakult', 'yogurt_cup']]
chk('16 빠진 이름이 없으면(진짜 7개) 안 바꿈', app.one_each_assign(objs, 3.5) == 0)

print('== 재질별 2개 (기본 방식)')
app.cfg.update({'one_each': dict(app.cfg['one_each'], enabled=True, mode='material')})
objs = full(yakult=ob('vinyl_bag', conf=0.6))           # 비닐 3 (진짜 비닐·과자봉지 + 야쿠르트를 비닐로 봄), 플라스틱 1
n = app.one_each_assign(objs, 3.5)
ch = [o for o in objs if o.get('one_each')]
chk('17 비닐 3 + 플라스틱 1 → 가장 의심스러운 비닐(0.6)이 플라스틱으로', n == 1 and ch[0]['conf'] == 0.6 and ch[0]['category'] == 'plastic'
    and ch[0]['one_each']['material'] == 'vinyl → plastic', ch[0].get('one_each') if ch else None)
objs = [ob('vinyl_bag', 0.9), ob('vinyl_bag', 0.7), ob('carton'), ob('paper_ball'), ob('yakult'), ob('yogurt_cup')]
chk('18 다른 조처럼 같은 종류 비닐 2개 → 재질별 2개라 정상, 안 바꿈', app.one_each_assign(objs, 3.5) == 0 and [o['name'] for o in objs][:2] == ['vinyl_bag', 'vinyl_bag'])
objs = full(carton=ob('paper_ball', 0.9), paper_ball=ob('paper_ball', 0.8))
chk('19 이름만 겹치고 재질 개수는 맞음(종이 2) → 안 바꿈 (이름은 투표·크기 규칙 몫)', app.one_each_assign(objs, 3.5) == 0)
objs = full(yakult=dict(ob('vinyl_bag', conf=0.3), in_zone='vinyl'))
n = app.one_each_assign(objs, 3.5)
chk('20 색종이 안에 이미 놓인 물체는 개수에만 세고 이름은 안 바꿈', not objs[4].get('one_each') and objs[4]['name'] == 'vinyl_bag',
    [(o['name'], o.get('in_zone'), o.get('one_each')) for o in objs])
objs = full(yakult=ob('vinyl_bag', conf=0.6, nv={'vinyl_bag': 1.2, 'yakult': 0.5}), yogurt_cup=ob('yogurt_cup'))
app.one_each_assign(objs, 3.5)
v = [o for o in objs if o.get('name_votes')][0]
chk('21 옮길 재질 안의 이름은 받은 표 순 (yakult 표 있음 → yakult)', v['name'] == 'yakult')
objs = [ob('vinyl_bag', 0.9), ob('vinyl_bag', 0.8), ob('vinyl_bag', 0.5, len_cm=1.22 * 3.5, aspect=1.37), ob('carton'), ob('paper_ball'), ob('yogurt_cup')]
app.one_each_assign(objs, 3.5)
chk('22 표가 없으면 모양으로 (세운 야쿠르트 모양 → yakult)', objs[2]['name'] == 'yakult', objs[2].get('one_each'))
chk('23 야쿠르트 모양 기준 = 세운 병 [1.22, 1.37]', app.cfg['one_each']['shape_ref']['yakult'] == [1.22, 1.37])
print(f'\nSUMMARY {sum(res.values())} / {len(res)}')
os._exit(0)
