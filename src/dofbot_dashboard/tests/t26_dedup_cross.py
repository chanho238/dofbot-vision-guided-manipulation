# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 인식 모델에 'gripper' 클래스가 있어도 집기 대상에서 빠지는지
# 같은 물체를 두 이름으로 본 검출 합치기 (세운 야쿠르트 = yakult + vinyl_bag), 붙어 있는 다른 물체는 유지
import sys, os
sys.path.insert(0, ROOT); os.chdir(ROOT)
import core
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cfg = core.Config.__new__(core.Config); cfg.data = __import__('json').loads(__import__('json').dumps(core.DEFAULT_CONFIG))
det = core.Detector.__new__(core.Detector); det.cfg = cfg.data
def sq(x0, y0, x1, y1): return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
# 1) 실측과 같은 유령: 박스 0.9, 마스크 거의 같음
yak = {'name': 'yakult', 'conf': 0.69, 'box': [100, 100, 140, 150], 'poly': sq(101, 101, 139, 149)}
vin = {'name': 'vinyl_bag', 'conf': 0.53, 'box': [100, 102, 141, 151], 'poly': sq(101, 103, 140, 150)}
out = det._dedup_cross([dict(yak), dict(vin)])
chk('1 유령 vinyl_bag 제거, yakult 유지', len(out) == 1 and out[0]['name'] == 'yakult' and out[0]['alt'][0]['name'] == 'vinyl_bag', out)
# 2) 실측과 같은 붙어 있는 다른 물체: 박스 0.33, 마스크 0
car = {'name': 'carton', 'conf': 0.91, 'box': [200, 200, 260, 240], 'poly': sq(200, 200, 260, 220)}
snk = {'name': 'snack_wrapper', 'conf': 0.84, 'box': [220, 210, 280, 250], 'poly': sq(230, 225, 280, 250)}
chk('2 붙어 있는 carton + snack_wrapper 둘 다 유지', len(det._dedup_cross([dict(car), dict(snk)])) == 2)
# 3) 큰 봉지 위 작은 물체: 박스 IoU 낮음 → 유지
bag = {'name': 'vinyl_bag', 'conf': 0.9, 'box': [0, 0, 200, 200], 'poly': sq(0, 0, 200, 200)}
pb = {'name': 'paper_ball', 'conf': 0.8, 'box': [80, 80, 120, 120], 'poly': sq(80, 80, 120, 120)}
chk('3 봉지 위 구겨진 종이 유지', len(det._dedup_cross([dict(bag), dict(pb)])) == 2)
# 4) 박스는 겹치는데 마스크가 다름 (대각선으로 엇갈린 두 물체) → 유지
a = {'name': 'carton', 'conf': 0.9, 'box': [0, 0, 100, 100], 'poly': [[0, 0], [100, 0], [0, 100]]}
b = {'name': 'snack_wrapper', 'conf': 0.8, 'box': [0, 0, 100, 100], 'poly': [[100, 100], [100, 0], [0, 100]]}
chk('4 박스 같아도 마스크 다르면 유지', len(det._dedup_cross([dict(a), dict(b)])) == 2)
# 5) 색종이 위 물체 → 색종이는 대상 아님
z = {'name': 'red_zone', 'conf': 0.99, 'box': [100, 100, 140, 140], 'poly': sq(100, 100, 140, 140)}
y2 = {'name': 'yakult', 'conf': 0.6, 'box': [101, 101, 139, 139], 'poly': sq(101, 101, 139, 139)}
chk('5 색종이 위 야쿠르트 유지', len(det._dedup_cross([dict(z), dict(y2)])) == 2)
# 6) 끄기
det.cfg = dict(det.cfg, dedup_iou=0)
chk('6 dedup_iou=0 이면 그대로', len(det._dedup_cross([dict(yak), dict(vin)])) == 2)
print(f'\nSUMMARY {sum(res.values())} / {len(res)}')
os._exit(0)
