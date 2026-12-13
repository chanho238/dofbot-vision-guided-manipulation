# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 인식 모델에 'gripper' 클래스가 있어도 집기 대상에서 빠지는지
# 인식 안 된 덩어리 집기: 1개씩 짝짓기를 켰을 때만, 물체 크기 범위 안일 때만
import sys, os
os.environ['DOFBOT_DASH_DIR'] = WORK + '/data'
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app
app.cfg.update({'exam_set': 'full'})   # 이 시험은 6개 세트(재질별 2개) 기준
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
A = app.auto
logs = []
A.log = lambda **k: logs.append(k.get('event', ''))
Z = 3.5
zones = [{'name': n, 'is_zone': True, 'len_cm': Z, 'wid_cm': Z, 'x': 20, 'y': y} for n, y in (('red_zone', -10), ('green_zone', 0), ('blue_zone', 10))]
def objs_without(*missing):
    names = [c for c in ['carton', 'paper_ball', 'snack_wrapper', 'vinyl_bag', 'yakult', 'yogurt_cup'] if c not in missing]
    return zones + [{'name': n, 'x': 15 + 2 * i, 'y': -12 + 5 * i, 'conf': 0.9, 'category': app.category_of(n)} for i, n in enumerate(names)]
def blob(x=14, y=12, L=3.6, asp=1.08, area=900):
    return {'u': 300, 'v': 200, 'x': x, 'y': y, 'len_cm': L, 'wid_cm': round(L / asp, 1), 'aspect': asp, 'area': area, 'box': [280, 180, 320, 220]}
state = {'ref': True, 'blobs': []}
app.table_changes = lambda objs=None: dict(state)
A._done_names, A._done_list, A.tracks, A._tid_n = set(), [], [], 0
state['blobs'] = [blob()]
chk('1 1개씩 짝짓기 꺼져 있으면(기본) 안 함', A.blob_target(objs_without('snack_wrapper', 'paper_ball')) is None)
app.cfg.update({'one_each': dict(app.cfg['one_each'], enabled=True)})
o = A.blob_target(objs_without('snack_wrapper', 'paper_ball'))
chk('2 남은 {과자봉지, 종이} + 색종이만 한 정사각 덩어리 → paper_ball', o is not None and o['name'] == 'paper_ball' and o['category'] == 'paper' and o.get('tid'), o and o.get('blob'))
state['blobs'] = [blob(L=8.0, asp=2.1)]
o = A.blob_target(objs_without('snack_wrapper', 'paper_ball'))
chk('3 길쭉한 덩어리(색종이 × 2.3) → snack_wrapper', o is not None and o['name'] == 'snack_wrapper', o and o['blob'])
state['blobs'] = [blob(L=17.5, asp=1.5)]
chk('4 너무 크면(색종이 × 5) 안 집음', A.blob_target(objs_without('snack_wrapper', 'paper_ball')) is None and '범위 밖' in logs[-1], logs[-1])
state['blobs'] = [blob(L=1.4, asp=1.0)]
chk('5 너무 작으면(× 0.4) 안 집음', A.blob_target(objs_without('snack_wrapper', 'paper_ball')) is None)
state['blobs'] = [blob(L=9.0, asp=1.1)]
o = A.blob_target(objs_without('vinyl_bag'))
chk('6 모자란 재질이 하나(비닐)면 모양이 애매해도 그 재질', o is not None and o['category'] == 'vinyl', o and (o['name'], o['blob']))
app.cfg.update({'one_each': dict(app.cfg['one_each'], mode='class')})
o = A.blob_target(objs_without('vinyl_bag'))
chk('6b (이름별 방식) 남은 이름 1개면 그 이름', o is not None and o['name'] == 'vinyl_bag' and o['blob']['why'] == '남은 이름 1개')
app.cfg.update({'one_each': dict(app.cfg['one_each'], mode='material')})
state['ref'] = False
chk('7 빈 테이블 사진 없으면 안 함 + 안내', A.blob_target(objs_without('vinyl_bag')) is None and '빈 테이블' in logs[-1])
state['ref'] = True
state['blobs'] = [blob()]
chk('8 실패했던 자리(3cm 안)는 건너뜀', A.blob_target(objs_without('paper_ball'), failed_spots=[(14.5, 12.5)]) is None)
state['blobs'] = [blob(x=-5, y=6)]
chk('9 작업 범위 밖은 건너뜀', A.blob_target(objs_without('paper_ball')) is None)
state['blobs'] = [blob()]
A._done_list = ['paper_ball']
chk('10 이번 판에 옮긴 것(색종이 안에서 안 보여도)은 개수에 셈 → 종이 2 채움', A.blob_target(objs_without('paper_ball')) is None)
A._done_list = []
ob2 = objs_without('paper_ball') + [{'name': 'paper_ball', 'x': 20, 'y': 10, 'conf': 0.9, 'in_zone': 'paper', 'category': 'paper'}]
A._done_list = ['paper_ball']
chk('10b 놓은 종이가 색종이 안에 보이면 두 번 세지 않음 (종이 2)', A.blob_target(ob2) is None)
A._done_list = []
ob = objs_without('paper_ball') + [{'name': 'carton', 'x': 14.5, 'y': 12.2, 'conf': 0.9}]
chk('11 이미 인식된 물체 바로 옆(그림자·가장자리)은 건너뜀', A.blob_target(ob) is None)
state['blobs'] = [blob(L=6.0, asp=1.6)]
nm, why = app.blob_guess(state['blobs'][0], ['yakult', 'yogurt_cup'], Z)
chk('12 남은 이름이 같은 재질(플라스틱 2개) → 모양 애매해도 플라스틱 이름', nm in ('yakult', 'yogurt_cup') and app.category_of(nm) == 'plastic', (nm, why))
nm, why = app.blob_guess(blob(L=30.0, asp=1.0), ['paper_ball', 'vinyl_bag'], None)
chk('13 색종이 크기 모르면 cm 범위(2~14) 사용', nm is None and '범위 밖' in why, why)
app.cfg.update({'blob_pick': dict(app.cfg['blob_pick'], enabled=False)})
state['blobs'] = [blob()]
chk('14 blob_pick 끄면 안 함', A.blob_target(objs_without('paper_ball')) is None)
print(f'\nSUMMARY {sum(res.values())} / {len(res)}')
os._exit(0)
