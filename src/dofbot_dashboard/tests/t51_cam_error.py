# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
# ---
# 한 번 난 캡처 오류가 영상이 다시 잘 들어오면 사라지는지 (예전: 모든 탭 위에 '캡처 오류' 가 계속 남음)
import sys, threading, numpy as np
sys.path.insert(0, ROOT); import core
fails = 0
def check(name, ok):
    global fails
    print(('PASS ' if ok else 'FAIL ') + name)
    fails += 0 if ok else 1
def make(kind, plan):
    c = core.Camera.__new__(core.Camera)
    c.kind, c.sim, c.running, c.lock = kind, False, True, threading.Lock()
    c.frame, c.ts, c.error, c.source = None, 0, '', 'CSI'
    c._picam = c._cap = None; c.want_real = False; c._fail_run = 0
    n = [0]
    def ro():
        n[0] += 1
        if n[0] > len(plan):
            c.running = False
            return None
        if plan[n[0] - 1] == 'x':
            raise TimeoutError('frame wait timed out')
        return np.zeros((48, 64, 3), np.uint8) if plan[n[0] - 1] == 'o' else None
    c.read_once = ro; c._try_open = lambda: None
    return c
c = make('top', 'oooox' + 'o' * 40); c.run(); s = c.status()
check('1 복구 30장 뒤 오류 지움', s['error'] == '' and '캡처 오류' in s['last_error'])
c = make('top', 'ooox' + 'o' * 10); c.run(); s = c.status()
check('2 아직 30장 전이면 오류 유지', s['error'].startswith('캡처 오류'))
c = make('top', 'o' * 5); c.error = 'top 카메라 열기 실패 (재시도 1회)'; c.run(); s = c.status()
check('3 열기 실패 문구는 안 지움 (재연결이 지움)', s['error'].startswith('top 카메라 열기 실패'))
c = make('wrist', 'x' + 'o' * 35); c.run()
check('4 손목 카메라도 같음', c.status()['error'] == '')
print('FAIL 0' if not fails else f'FAILS {fails}') if fails else print('ALL OK')
