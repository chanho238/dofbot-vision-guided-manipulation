# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, threading
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
class Pol:
    K = 10; hz = 10
    def infer(s, f, cmd): time.sleep(0.3); return np.tile(np.array(cmd, np.float32), (10, 1))
app.cfg.update({'act': {'steps': 12}})
core.run_act(Pol(), app.cams['wrist'].get, app.arm, app.cfg['act'], threading.Event()); print(core.ACT_STATS)
os._exit(0)
