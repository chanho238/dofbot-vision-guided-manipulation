#!/usr/bin/env python3
# 시험용 가짜 `claude` 명령 — FAKE_CLAUDE_MODE 로 동작을 바꿈. 받은 인자는 FAKE_CLAUDE_LOG 에 한 줄씩 기록
import sys, os, json, time, re
mode = os.environ.get('FAKE_CLAUDE_MODE', 'ok')
ans = json.loads(os.environ.get('FAKE_CLAUDE_ANS', '{}'))         # {"1": ["paper", 0.9]}
log = os.environ.get('FAKE_CLAUDE_LOG')
a = sys.argv[1:]
rec = {'args': a, 'cwd': os.getcwd(), 'pid': os.getpid(), 'mode': mode}
problems = []
if '-p' not in a: problems.append('no -p')
try:
    prompt = a[a.index('-p') + 1]
except Exception:
    prompt = ''
if a[a.index('--output-format') + 1] != 'json' if '--output-format' in a else True: problems.append('output-format')
try:
    json.loads(a[a.index('--json-schema') + 1])
except Exception:
    problems.append('json-schema')
if '--allowedTools' not in a or a[a.index('--allowedTools') + 1] != 'Read': problems.append('allowedTools')
m = re.search(r'Read the image file (\S+)', prompt)
img = m.group(1) if m else None
if not img or not os.path.isfile(img) or os.path.getsize(img) < 1000: problems.append('image not readable in cwd: %s' % img)
ids = [int(x) for x in re.findall(r'\d+', (re.search(r'Objects to classify: ([0-9, ]+)', prompt) or [None, ''])[1] if re.search(r'Objects to classify: ([0-9, ]+)', prompt) else '')]
rec.update(problems=problems, image=img, ids=ids)
if log:
    with open(log, 'a') as f:
        f.write(json.dumps(rec) + '\n')
objs = [{'id': i, 'material': (ans.get(str(i)) or ['unknown', 0.3])[0], 'confidence': (ans.get(str(i)) or ['unknown', 0.3])[1], 'reason': 'fake'} for i in ids]
rec['ask_height'] = 'HEIGHT' in prompt
for o_ in objs:                                      # 높이를 물었으면 3번째 값을 height_cm 으로
    a_ = ans.get(str(o_['id'])) or []
    if rec['ask_height'] and len(a_) > 2:
        o_['height_cm'] = a_[2]
        o_['pose'] = 'standing'
if log:
    with open(log + '.h', 'a') as f:
        f.write(json.dumps({'pid': os.getpid(), 'ask_height': rec['ask_height']}) + '\n')
if problems:
    print(json.dumps({'type': 'result', 'is_error': True, 'result': 'fake: ' + ', '.join(problems)})); sys.exit(1)
if mode == 'slow':
    time.sleep(float(os.environ.get('FAKE_CLAUDE_SLEEP', '30')))
if mode == 'delay':
    time.sleep(float(os.environ.get('FAKE_CLAUDE_SLEEP', '1')))
if mode == 'error':
    print(json.dumps({'type': 'result', 'is_error': True, 'result': 'Invalid API key · Please run /login'})); sys.exit(1)
if mode == 'crash':
    sys.stderr.write('Segmentation fault\n'); sys.exit(139)
if mode == 'is_error0':
    print(json.dumps({'type': 'result', 'is_error': True, 'result': 'Not logged in'})); sys.exit(0)
if mode == 'garbage':
    print('Here is the answer: plastic, paper... (not json'); sys.exit(0)
if mode == 'bad_result':
    print(json.dumps({'type': 'result', 'is_error': False, 'result': 'I think object 1 is plastic.'})); sys.exit(0)
if mode == 'wrong_ids':
    print(json.dumps({'type': 'result', 'is_error': False, 'result': '', 'structured_output': {'objects': [{'id': 99, 'material': 'paper', 'confidence': 0.9}]}})); sys.exit(0)
if mode == 'text_json':       # structured_output 없이 글 속 ```json``` 블록
    print(json.dumps({'type': 'result', 'is_error': False, 'result': 'Sure.\n```json\n' + json.dumps({'objects': objs}) + '\n```', 'total_cost_usd': 0.001})); sys.exit(0)
if mode == 'weird_mat':
    print(json.dumps({'type': 'result', 'is_error': False, 'structured_output': {'objects': [dict(o, material='metal') for o in objs]}})); sys.exit(0)
print(json.dumps({'type': 'result', 'is_error': False, 'result': '', 'structured_output': {'objects': objs}, 'total_cost_usd': 0.002, 'session_id': 'fake'}))
