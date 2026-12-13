"""노트북 '에피소드 불러오기' 셀: 원본 9개가 모두 화면 저장 실패(img_ok=0) → 학습 묶음 0개로 멈춰야 함 (torch 필요)"""
import os, sys, json, csv, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get('DOFBOT_TEST_WORK') or tempfile.mkdtemp(prefix='dofbot_test_')
try:
    import torch  # noqa
except ImportError:
    print('SKIP torch 없음'); sys.exit(0)
nb = json.load(open(os.path.join(ROOT, '..', '..', '03_imitation_learning', 'train_carton.ipynb')))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
core_src = [c for c in cells if 'def load_episode_dash' in c][0]
sel = [c for c in cells if "OBJECT = 'carton'" in c][0]
for i in range(9):
    d = f'{WORK}/eps/ep_{i:03d}'; os.makedirs(d + '/frames', exist_ok=True)
    json.dump({'object': 'carton', 'success': True, 'task': 'grasp'}, open(d + '/meta.json', 'w'))
    with open(d + '/data.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['idx', 't'] + [f'a{k}' for k in range(1, 7)] + ['img_ok', 'joint_ok'])
        for r in range(60):
            w.writerow([r, r / 30] + [90 + r * 0.5] * 6 + [0, 1])
g = {'eps_dir': WORK + '/eps'}
exec(core_src, g)
try:
    exec(sel, g); print('FAIL 학습 묶음 0개인데 통과')
except RuntimeError as e:
    print('PASS 학습 묶음 0개 → 중단:', str(e)[:60])
