# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t33')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; det = app.detector
app.vision.enabled = False; time.sleep(1.5)    # 시뮬 인식 스레드가 결과를 덮어쓰지 않게 멈춤
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
# 무시 처리: 그리퍼는 목록에서 빠지고 표시용으로만 남음
dets = [{'name': 'gripper', 'box': [100, 100, 200, 180], 'conf': 0.9},
        {'name': 'gripper', 'box': [300, 300, 340, 340], 'conf': 0.3, 'uncertain': True},
        {'name': 'carton', 'box': [400, 100, 460, 160], 'conf': 0.8}]
out = det._drop_ignored(dets)
chk('1 그리퍼는 물체 목록에서 빠짐 (집기 대상 아님)', [d['name'] for d in out] == ['carton'])
chk('1b 표시용으로 기억 (확실한 것·애매한 것 모두 기록)', len(det.last_ignored) == 2 and det.last_ignored_boxes == [[100, 100, 200, 180], [300, 300, 340, 340]])
keep = [d for d in det.last_ignored if not d.get('uncertain')]
img = np.zeros((480, 640, 3), np.uint8)
for _ in range(20):        # 시뮬 인식 스레드가 계속 덮어쓰므로 넣자마자 그리기 (몇 번 시도)
    det.ignored_by_cam = {'top': (time.time(), keep)}
    o = app.draw_overlay(img, 'top', [])
    if o[100, 100:200].max() > 100:
        break
chk('2 위 카메라 화면에 회색 박스가 그려짐', o[100, 100:200].max() > 100 and o[300, 300:340].max() == 0, int(o[100, 100:200].max()))
cfg.data['show_ignored'] = False
det.ignored_by_cam = {'top': (time.time(), keep)}
o2 = app.draw_overlay(img, 'top', [])
chk('3 show_ignored=false 면 안 그림', o2[100, 100:200].max() == 0)
cfg.data['show_ignored'] = True
ok4 = True
for _ in range(5):
    det.ignored_by_cam = {'top': (time.time() - 10, keep)}
    o3 = app.draw_overlay(img, 'top', []); ok4 = ok4 and o3[100, 100:200].max() == 0
chk('4 오래된(3초↑) 결과는 안 그림', ok4)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
