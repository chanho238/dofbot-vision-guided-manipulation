# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-02: LLM 재질 보조 — 가짜 claude 명령으로 정상·시간 초과·오류·JSON 깨짐·횟수 제한·벤치마크 확인
import sys, os, time, math, json, signal
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t69')
os.makedirs(WORK + '/data_t69', exist_ok=True)
os.environ.pop('ANTHROPIC_API_KEY', None)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
import llm_assist as LA
cfg = app.cfg; A = app.auto; V = app.vision; arm = app.arm; c = app.app.test_client()
V.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(0.5)
FAKE = os.path.join(ROOT, 'tests', 'fake_claude.py')
FLOG = WORK + '/fake_calls.jsonl'
os.environ['FAKE_CLAUDE_LOG'] = FLOG
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
def fake(mode, ans=None, sleep=None):
    os.environ['FAKE_CLAUDE_MODE'] = mode
    os.environ['FAKE_CLAUDE_ANS'] = json.dumps(ans or {})
    if sleep is not None: os.environ['FAKE_CLAUDE_SLEEP'] = str(sleep)
def fcalls():
    try: return [json.loads(s) for s in open(FLOG)]
    except FileNotFoundError: return []
def alive(pid):
    try: os.kill(pid, 0); return True
    except OSError: return False
def setllm(**kw):
    cfg.update({'llm_assist': dict(LA.conf_of(cfg), **kw)})

img = np.full((480, 640, 3), 90, np.uint8)
cv2.rectangle(img, (280, 180), (320, 220), (200, 200, 230), -1)
items = [{'id': 1, 'u': 300, 'v': 200, 'x': 17.0, 'y': 3.0, 'guess': 'shampoo'}, {'id': 2, 'u': 400, 'v': 250, 'x': 15.0, 'y': -4.0, 'guess': 'cup'}]
setllm(enabled=True, backend='claude_code', claude_bin=FAKE, timeout_s=3, max_calls=2, wait_s=8)
F = WORK + '/llm_q'

print('== 1 한 번 묻기: 정상 · 인자 확인')
fake('ok', {'1': ['paper', 0.92], '2': ['vinyl', 0.8]})
r = LA.ask(cfg, img, items, F, cv2)
fc = fcalls()[-1]
chk('1a 정상 답 (structured_output)', r['ok'] and r['answers'][1]['material'] == 'paper' and r['answers'][2]['material'] == 'vinyl', r)
chk('1b 인자: -p · --output-format json · --json-schema · --allowedTools Read · 사진이 작업 폴더에 있음', fc['problems'] == [] and fc['ids'] == [1, 2], fc['problems'])
chk('1c 번호 원 그린 사진 저장', os.path.isfile(os.path.join(F, r['image'])))
setllm(model='haiku'); fake('ok', {'1': ['paper', 0.9]}); LA.ask(cfg, img, items[:1], F, cv2)
chk('1d 모델 지정 → --model haiku', '--model' in fcalls()[-1]['args'] and fcalls()[-1]['args'][fcalls()[-1]['args'].index('--model') + 1] == 'haiku')
setllm(model='')
fake('text_json', {'1': ['plastic', 0.7], '2': ['paper', 0.6]})
r = LA.ask(cfg, img, items, F, cv2)
chk('1e structured_output 없이 글 속 ```json``` → 읽음', r['ok'] and r['answers'][1]['material'] == 'plastic', r.get('error'))
fake('weird_mat', {'1': ['paper', 0.9]})
r = LA.ask(cfg, img, items[:1], F, cv2)
chk('1f 셋 중 아닌 재질(metal) → unknown (안 씀)', r['ok'] and r['answers'][1]['material'] == 'unknown')

print('== 2 실패 상황: 모두 예외 없이 결과로, 원래 방식으로 계속할 수 있게')
fake('slow', sleep=30)
t0 = time.time(); r = LA.ask(cfg, img, items, F, cv2); dt = time.time() - t0
pid = fcalls()[-1]['pid']; time.sleep(0.3)
chk('2a 시간 초과 (3초) → kind=timeout, 3~6초 안에 돌아옴', not r['ok'] and r['kind'] == 'timeout' and 2.9 <= dt < 6, (r['kind'], round(dt, 2)))
chk('2b 시간 초과한 claude 프로세스는 종료됨 (좀비·남은 프로세스 없음)', not alive(pid), pid)
fake('error'); r = LA.ask(cfg, img, items, F, cv2)
chk('2c 로그인 안 됨·키 오류 (종료 코드 1) → kind=error, 이유 보임', not r['ok'] and r['kind'] == 'error' and 'login' in r['error'], r['error'])
fake('crash'); r = LA.ask(cfg, img, items, F, cv2)
chk('2d 비정상 종료 (139) → error', not r['ok'] and r['kind'] == 'error' and '139' in r['error'], r['error'])
fake('is_error0'); r = LA.ask(cfg, img, items, F, cv2)
chk('2e 종료 코드 0 이지만 is_error → error', not r['ok'] and r['kind'] == 'error', r['error'])
fake('garbage'); r = LA.ask(cfg, img, items, F, cv2)
chk('2f 출력이 JSON 아님 → bad_json', not r['ok'] and r['kind'] == 'bad_json', r['error'])
fake('bad_result'); r = LA.ask(cfg, img, items, F, cv2)
chk('2g 답 글에 JSON 없음 → bad_json', not r['ok'] and r['kind'] == 'bad_json', r['error'])
fake('wrong_ids'); r = LA.ask(cfg, img, items, F, cv2)
chk('2h 물어보지 않은 번호만 답 → bad_json', not r['ok'] and r['kind'] == 'bad_json', r['error'])
setllm(claude_bin='/nonexistent/claude'); r = LA.ask(cfg, img, items, F, cv2); setllm(claude_bin=FAKE)
chk('2i claude 명령 없음 → error (설치 안내)', not r['ok'] and r['kind'] == 'error' and '설치' in r['error'], r['error'])
setllm(backend='api'); r = LA.ask(cfg, img, items, F, cv2); setllm(backend='claude_code')
chk('2j API 방식인데 키 없음 → error (키 출력 안 함)', not r['ok'] and 'ANTHROPIC_API_KEY' in r['error'], r['error'])

print('== 3 실제 시험 흐름 (시뮬): 처음 보는 물체 1개')
for cat, (zx, zy) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (24, 0)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A_pick, A_go, A_av = A.pick_one, A.go_pose, V.analyze_voted
def scenario(mode, ans=None, sleep=None, fail_first=0, obj=None, enabled=True, limit=60):
    fake(mode, ans, sleep)
    setllm(enabled=enabled)
    world = [dict(obj or {'name': 'shampoo_bottle', 'category': 'plastic', 'conf': 0.7}, x=17.0, y=3.0, r=17.3, in_workspace=True,
                  pickable=True, box=[0, 0, 10, 10], u=300, v=200)]
    picks = []
    def wpick(o_, place='bin', hint=None):
        picks.append({'cat': o_['category'], 'llm': o_.get('llm'), 't': round(time.time() - t0, 1)})
        n = len(picks)
        ok_ = n > fail_first
        A.log(event='시도', obj=o_['name'], rid=n, ok=ok_, stage='완료' if ok_ else '빈손')
        if not ok_:
            return {'obj': o_['name'], 'category': o_['category'], 'rid': n, 'ok': False, 'stage': '빈손', 'sec': 1, 'released': False}
        z = app.ZONES[o_['category']]
        world[0] = dict(world[0], x=z['x'], y=z['y'], in_zone=o_['category'], pickable=False)
        return {'obj': o_['name'], 'category': o_['category'], 'rid': n, 'ok': True, 'stage': '완료', 'sec': 1, 'released': True,
                't_lift': 1.0, 'drop_move': {'code': 'ok', 'arrived': True}}
    def av(cam=None):
        out = [dict(w) for w in world]
        V.last_img = img
        return out, img
    A.pick_one = wpick; A.go_pose = lambda *a_, **k_: True; V.analyze_voted = av
    cfg.update({'exam_set': 'custom', 'time_limit_s': limit}); app.exam_n = lambda: 1
    n0 = len(fcalls())
    t0 = time.time(); st_ = A.start(); assert 'ok' in str(st_) or A.running, st_
    while A.running and time.time() - t0 < 50: time.sleep(0.1)
    A.pick_one, A.go_pose, V.analyze_voted = A_pick, A_go, A_av
    logs = [h.get('event', '') for h in A.history]
    return picks, fcalls()[n0:], logs, time.time() - t0

picks, calls, logs, dt = scenario('delay', {'1': ['paper', 0.9]}, sleep=1)
chk('3a LLM 답(paper 0.9) → 종이 구역으로 (우리 기본 판단 plastic 대신)', picks and picks[0]['cat'] == 'paper' and (picks[0]['llm'] or {}).get('used'), picks)
chk('3b 질문은 1번 (답 받은 물체는 다시 안 물음)', len(calls) == 1, len(calls))
chk('3c 기록에 질문·답 남김', any('LLM 재질 보조 질문' in l for l in logs) and any('LLM 재질 답' in l for l in logs), [l for l in logs if 'LLM' in l])
st = app.exam_stats_load()

picks, calls, logs, dt = scenario('delay', {'1': ['paper', 0.4]}, sleep=1)
chk('3d LLM 확신도 0.4 < 0.6 → 안 씀 (plastic 그대로)', picks and picks[0]['cat'] == 'plastic' and (picks[0]['llm'] or {}).get('used') is None, picks)

picks, calls, logs, dt = scenario('slow', sleep=30, fail_first=3)
chk('3e 시간 초과 → 원래 방식(plastic)으로 집기 계속', picks and picks[0]['cat'] == 'plastic', picks)
chk('3f 시간 초과가 시험을 막지 않음: 첫 집기 ≤ 시간 제한(3초)+여유', picks and picks[0]['t'] <= 6, picks[:1])
chk('3g 실패가 반복돼도 질문은 판마다 최대 2번', len(calls) == 2, len(calls))
chk('3g2 답 기다림은 판 전체 합으로 wait_s(8초)까지 — 두 번째 실패 질문은 덜 기다림', picks[1]['t'] - picks[0]['t'] <= 6.5, [p_['t'] for p_ in picks])
chk('3h 실패 기록 (timeout → 원래 방식)', any('LLM 재질 보조 실패 (timeout' in l for l in logs), [l for l in logs if 'LLM' in l])

picks, calls, logs, dt = scenario('garbage')
chk('3i JSON 깨짐 → plastic 으로 계속 · 기록', picks and picks[0]['cat'] == 'plastic' and any('bad_json' in l for l in logs), [l for l in logs if 'LLM' in l])
picks, calls, logs, dt = scenario('error')
chk('3j 로그인 오류 → plastic 으로 계속 · 기록', picks and picks[0]['cat'] == 'plastic' and any('(error' in l for l in logs))

picks, calls, logs, dt = scenario('ok', {'1': ['paper', 0.9]}, enabled=False)
chk('3k 꺼져 있으면 claude 를 전혀 부르지 않음', len(calls) == 0 and picks[0]['cat'] == 'plastic', len(calls))
picks, calls, logs, dt = scenario('ok', {'1': ['paper', 0.9]}, obj={'name': 'yakult', 'category': 'plastic', 'conf': 0.93})
chk('3l 우리가 아는 물체(신뢰도 0.93)는 묻지 않음', len(calls) == 0 and picks[0]['cat'] == 'plastic', len(calls))
picks, calls, logs, dt = scenario('ok', {'1': ['paper', 0.9]}, obj={'name': 'yakult', 'category': 'plastic', 'conf': 0.35})
chk('3m 아는 이름이라도 신뢰도 0.35 < 0.5 → 물어봄', len(calls) == 1 and picks[0]['cat'] == 'paper', (len(calls), picks[:1]))
A.dry_run = False

cfg.update({'task': 'task2'}); setllm(task2=False)
picks, calls, logs, dt = scenario('ok', {'1': ['paper', 0.9]})
chk('3n task2 에서 끄면 task2 시험에서 안 부름', len(calls) == 0 and picks[0]['cat'] == 'plastic', len(calls))
setllm(task2=True)
picks, calls, logs, dt = scenario('ok', {'1': ['paper', 0.9]})
chk('3o task2 에서 켜면 부름 (기본: task1·task2 둘 다)', len(calls) == 1 and picks[0]['cat'] == 'paper', len(calls))
cfg.update({'task': 'task1'})
print('== 4 화면·벤치마크 API')
j = c.get('/api/llm').get_json()
chk('4a 상태: claude 찾음 · 기록', j['claude_found'] and len(j['log']) > 0 and j['api_key'] is False, j['claude_found'])
r = c.post('/api/llm/set', json={'timeout_s': 500}).get_json()
chk('4b 범위 밖 시간 제한 거절', r['ok'] is False)
r = c.post('/api/llm/set', json={'timeout_s': 4, 'max_calls': 1}).get_json()
chk('4c 설정 저장', r['ok'] and LA.conf_of(cfg)['timeout_s'] == 4 and LA.conf_of(cfg)['max_calls'] == 1)
scene = [{'name': 'yakult', 'category': 'plastic', 'conf': 0.95, 'x': 17.0, 'y': 3.0, 'u': 300, 'v': 200},
         {'name': 'tissue_box', 'category': 'plastic', 'conf': 0.6, 'x': 15.0, 'y': -4.0, 'u': 400, 'v': 250}]
V.analyze_voted = lambda cam=None: ([dict(s) for s in scene], img)
fake('ok', {'1': ['plastic', 0.95], '2': ['paper', 0.9]})
r = c.post('/api/llm/test').get_json()
chk('4d 한 번 묻기 (지금 화면 전부)', r['ok'] and [x['material'] for x in r['rows']] == ['plastic', 'paper'], r.get('msg'))
r = c.post('/api/llm/bench/save').get_json()
sid = r['scene']['id']
chk('4e 장면 저장 · 정답 기본값 = 우리 모델 판단', r['ok'] and r['scene']['truth'] == {'1': 'plastic', '2': 'plastic'})
c.post('/api/llm/bench/truth', json={'id': sid, 'truth': {'2': 'paper'}})
time.sleep(1.1); c.post('/api/llm/bench/save')          # 두 번째 장면 (같은 화면)
sc = c.get('/api/llm/bench').get_json()['scenes']
c.post('/api/llm/bench/truth', json={'id': sc[1]['id'], 'truth': {'2': 'paper'}})
V.analyze_voted = A_av
r = c.post('/api/llm/bench/run', json={'repeat': 1}).get_json()
t0 = time.time()
while c.get('/api/llm/bench').get_json()['bench']['running'] and time.time() - t0 < 30: time.sleep(0.2)
b = c.get('/api/llm/bench').get_json()['bench']; s = b['summary']
chk('4f 벤치마크: LLM 100% · 우리 모델 50% · 함께 쓰면 100%', s['llm_acc'] == 100 and s['model_acc'] == 50 and s['combined_acc'] == 100, s)
chk('4g 응답 시간 평균·최대 기록', s['sec_avg'] is not None and s['sec_max'] >= s['sec_avg'] and s['calls'] == 2, s)
fake('slow', sleep=30)
c.post('/api/llm/bench/run', json={'repeat': 1}); t0 = time.time()
while c.get('/api/llm/bench').get_json()['bench']['running'] and time.time() - t0 < 30: time.sleep(0.2)
s = c.get('/api/llm/bench').get_json()['bench']['summary']
chk('4h 벤치마크 시간 초과도 세어 줌 (모델 정답률은 그대로)', s['fail']['timeout'] == 2 and s['llm_acc'] == 0 and s['model_acc'] == 50, s)
fake('garbage')
c.post('/api/llm/bench/run', json={'repeat': 1}); t0 = time.time()
while c.get('/api/llm/bench').get_json()['bench']['running'] and time.time() - t0 < 30: time.sleep(0.2)
s = c.get('/api/llm/bench').get_json()['bench']['summary']
chk('4i 벤치마크 JSON 깨짐 세어 줌 · 함께 쓰면 = 우리 모델', s['fail']['bad_json'] == 2 and s['combined_acc'] == s['model_acc'], s)
r = c.post('/api/llm/bench/delete', json={'id': sid}).get_json()
chk('4j 장면 지우기', r['ok'] and len(c.get('/api/llm/bench').get_json()['scenes']) == 1)

print('== 5 자체 점검 · 기록 · 키 노출 없음')
pf = c.get('/api/preflight').get_json()
row = next((x for x in pf['items'] if x['name'] == 'LLM 재질 보조'), None)
chk('5a 자체 점검에 LLM 줄 (켜짐 · claude 찾음)', row and row['status'] == 'ok', row)
os.environ['ANTHROPIC_API_KEY'] = 'dummy-TESTSECRET'
setllm(backend='api')
txt = json.dumps(c.get('/api/llm').get_json()) + json.dumps(c.get('/api/preflight').get_json())
chk('5b 키 값은 어디에도 안 나옴 (있다/없다만)', 'TESTSECRET' not in txt and c.get('/api/llm').get_json()['api_key'] is True)
os.environ.pop('ANTHROPIC_API_KEY'); setllm(backend='claude_code')
L = [json.loads(s) for s in open(app.P('llm_log.jsonl'))]
chk('5c llm_log.jsonl 에 질문마다 결과·시간·사진 이름', len(L) >= 10 and all('sec' in e and 'image' in e for e in L) and 'TESTSECRET' not in open(app.P('llm_log.jsonl')).read())
h = open(os.path.join(ROOT, 'static/index.html'), encoding='utf-8').read()
chk('5d 화면: 시험 준비 탭에 LLM 카드 · 벤치마크', all(k in h for k in ('id="llm_card"', 'lmBench(1)', 'lmSaveScene()', 'lmTest()')))
rules = c.get('/api/rules').get_json()
chk('5e 규칙 탭에 LLM 재질 보조 스위치', 'llm_assist.enabled' in json.dumps(rules, ensure_ascii=False))

ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
