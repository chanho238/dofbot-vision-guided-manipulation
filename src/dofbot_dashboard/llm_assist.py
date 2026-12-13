# -*- coding: utf-8 -*-
"""12-02 LLM 재질 보조 (외부 Claude) — 처음 보는 물체·자신 없는 물체의 재질(plastic/paper/vinyl)만 물어봄.

원칙
- 위치·집기·놓기·순서는 전부 우리 코드. LLM 은 '번호 붙은 물체의 재질' 한 가지만 답함.
- ▶ 시작 한 번 뒤 사람 개입 없음: 대시보드가 스스로 부름 (claude -p 또는 API).
- 실패(시간 초과·오류·JSON 깨짐·로그인 안 됨)면 LLM 없이 원래 방식(모델 + 소거법)으로 계속.
- 한 판에 부르는 횟수 제한 (max_calls), 응답 대기 시간 제한 (timeout_s) → 무한 반복 없음.
- 모든 질문·답·시간은 llm_log.jsonl 과 llm/ 사진으로 남김 (보고서용).

방식 (backend)
- claude_code : 라즈베리파이에 설치한 Claude Code 를 `claude -p` 로 부름 (구독 로그인 사용, API 키 불필요)
- api         : Claude API 직접 (환경 변수 ANTHROPIC_API_KEY — 키는 코드·설정·로그에 절대 저장 안 함)
"""
import os, re, json, time, math, base64, signal, shutil, subprocess, threading
import urllib.request, urllib.error

MATS = ('plastic', 'paper', 'vinyl')
SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "material": {"type": "string", "enum": ["plastic", "paper", "vinyl", "unknown"]},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                    "height_cm": {"type": "number"},
                    "pose": {"type": "string"},
                },
                "required": ["id", "material", "confidence"],
            },
        }
    },
    "required": ["objects"],
}

DEFAULTS = {
    "enabled": False,
    "backend": "claude_code",        # claude_code | api
    "claude_bin": "claude",          # claude -p 실행 파일 (PATH 에 없으면 ~/.local/bin/claude)
    "model": "",                     # claude_code: 빈칸 = Claude Code 기본 모델 (예: haiku, sonnet)
    "api_model": "claude-haiku-5-5", # api 방식 모델
    "timeout_s": 30.0,               # 한 번 묻는 데 기다리는 최대 시간
    "max_calls": 2,                  # 한 판에 최대 몇 번 묻는지
    "conf_below": 0.8,               # 12-07: 0.5 → 0.8. 우리 모델 신뢰도가 이보다 낮으면 '자신 없음' → 물어봄 (처음 보는 물체는 항상)
    "min_conf": 0.6,                 # LLM 답의 확신도가 이보다 낮으면 안 씀
    "match_cm": 3.0,                 # 답을 물체에 붙일 때 위치 허용 오차
    "wait_s": 20.0,                  # 남은 후보가 모두 '물어본 물체'일 때 답을 기다리는 최대 시간
    "modes": ["auto", "mock"],       # 실제 시험·모의 시험에서만
    "task1": True,                   # 12-07: task1(우리 조 물체)에서 씀
    "task2": True,                   # 12-07: task2(다른 조 물체)에서 씀
    "extra_args": [],                # claude -p 에 덧붙일 인자 (예: ["--model", "haiku"])
    "max_side": 1024,                # 보내는 사진 긴 변 최대 px
}

PROMPT = """You are helping a recycling robot. The image is a top-down camera view of a table.
Numbered circles mark objects. For EACH numbered object, decide its recycling material:
- plastic: rigid or semi-rigid plastic (bottles, cups, containers, lids)
- paper: paper or cardboard (cartons, paper cups, crumpled paper, boxes)
- vinyl: thin flexible film (plastic bags, snack wrappers, ramen packets, cling film)
- unknown: if you cannot tell
Ignore the large colored rectangles (they are drop zones) and the robot arm.
Objects to classify: {ids}
{hints}Answer ONLY with JSON: {{"objects":[{{"id":<number>,"material":"plastic|paper|vinyl|unknown","confidence":<0..1>,"reason":"<short>"{hfield}}}]}}"""

HEIGHT_HINT = """Also estimate each object's HEIGHT above the table in cm as it is placed now (top of the object to the table),
and whether it is "standing" or "lying". Scale reference: each colored paper square is 5 cm wide; the camera looks almost straight down.
Think about what the object is (e.g. a 500 ml bottle standing is about 20 cm tall) and use the 5 cm squares for scale.
"""


POSE_HINT = """Also give each object's pose right now: "upright" (standing, opening/cap facing up), "upside_down" (standing, bottom facing up)
or "lying" (on its side). For a cup: upright = you can see into the opening; upside_down = you see the closed bottom.
"""


def conf_of(cfg):
    c = dict(DEFAULTS)
    c.update(cfg.get('llm_assist') or {})
    return c


def needs_help(o, cfg, is_known):
    """이 물체 재질을 LLM 에 물어볼지: 처음 보는 이름이거나 우리 모델 신뢰도가 낮을 때"""
    if o.get('is_zone') or 'x' not in o or o.get('in_zone'):
        return False
    c = conf_of(cfg)
    return (not is_known(o.get('name'))) or float(o.get('conf', 1.0)) < float(c['conf_below'])


def wants_ask(o, cfg, is_known):
    """물어볼 대상: task2 = 판 위 모든 물체 (재질 + 높이) / task1 = 재질이 애매한 물체만"""
    if o.get('is_zone') or 'x' not in o or o.get('in_zone'):
        return False
    if str(cfg.get('task', 'task1')) == 'task2':
        return True
    return (needs_help(o, cfg, is_known) or bool(o.get('pose_unsure')) or bool(o.get('kind_unsure'))
            or bool(o.get('name_unsure')))      # 12-08: 옮기는 동안 본 재질과 초기 자세에서 본 재질이 다름   # 12-08: 자세·컵 방향 애매도 물어봄


def draw_numbers(img, items, cv2, max_side=1024):
    """번호 원을 그린 사진 (LLM 에게 보낼 것). items: [{'id', 'u', 'v'}]"""
    im = img.copy()
    for it in items:
        u, v = int(round(it['u'])), int(round(it['v']))
        cv2.circle(im, (u, v), 22, (0, 0, 0), 5)
        cv2.circle(im, (u, v), 22, (255, 255, 255), 2)
        txt = str(it['id'])
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x0, y0 = u + 18, v - 18
        cv2.rectangle(im, (x0 - 3, y0 - th - 5), (x0 + tw + 3, y0 + 5), (0, 0, 0), -1)
        cv2.putText(im, txt, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    h, w = im.shape[:2]
    s = float(max_side) / max(h, w)
    if s < 1.0:
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return im


def build_prompt(items, image_path=None, ask_height=False):
    ids = ', '.join(str(it['id']) for it in items)
    hints = ''.join(f"- object {it['id']}: our detector guessed '{it.get('guess')}'\n" for it in items if it.get('guess'))
    if hints:
        hints = 'Our own detector guesses (may be wrong):\n' + hints
    if ask_height:
        hints += HEIGHT_HINT
    else:
        hints += POSE_HINT                     # 12-08: 자세 애매한 물체 → 선(standing)/누움(lying) 도 물어봄
    p = PROMPT.format(ids=ids, hints=hints, hfield=',"height_cm":<number>,"pose":"standing|lying"' if ask_height else ',"pose":"upright|upside_down|lying"')
    if image_path:
        p = f"Read the image file {image_path} (use the Read tool), then answer.\n" + p
    return p


def _extract_json(text):
    """답 글에서 JSON 찾기 (```json 블록·앞뒤 설명 허용)"""
    if not isinstance(text, str):
        return None
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.S)
    cands = [m.group(1)] if m else []
    i = text.find('{')
    while i >= 0:
        depth = 0
        for j in range(i, len(text)):
            if text[j] == '{':
                depth += 1
            elif text[j] == '}':
                depth -= 1
                if depth == 0:
                    cands.append(text[i:j + 1])
                    break
        i = text.find('{', i + 1)
        if len(cands) > 6:
            break
    for s in cands:
        try:
            d = json.loads(s)
            if isinstance(d, dict) and 'objects' in d:
                return d
        except Exception:
            continue
    return None


def validate(d, ids):
    """답 검사 → {id: {'material','confidence','reason'}}. 형식이 틀리면 ValueError"""
    if not isinstance(d, dict) or not isinstance(d.get('objects'), list):
        raise ValueError('JSON 형식이 다름 (objects 목록 없음)')
    out = {}
    for e in d['objects']:
        if not isinstance(e, dict):
            continue
        try:
            i = int(e.get('id'))
        except Exception:
            continue
        if i not in ids:
            continue
        m = str(e.get('material', '')).strip().lower()
        if m in ('plastics',):
            m = 'plastic'
        if m in ('cardboard',):
            m = 'paper'
        if m in ('film', 'plastic film', 'plastic_bag', 'bag'):
            m = 'vinyl'
        if m not in MATS + ('unknown',):
            m = 'unknown'
        try:
            cf = max(0.0, min(1.0, float(e.get('confidence', 0))))
        except Exception:
            cf = 0.0
        out[i] = {'material': m, 'confidence': round(cf, 2), 'reason': str(e.get('reason', ''))[:200]}
        try:
            hcm = float(e.get('height_cm'))
            if 0.3 <= hcm <= 40:
                out[i]['height_cm'] = round(hcm, 1)        # 12-07 task2: 대략 높이 (cm)
        except (TypeError, ValueError):
            pass
        ps = str(e.get('pose', '')).strip().lower()
        ps = {'inverted': 'upside_down', 'upside down': 'upside_down', 'upside-down': 'upside_down'}.get(ps, ps)
        if ps in ('standing', 'lying', 'upright', 'upside_down'):
            out[i]['pose'] = ps
    if not out:
        raise ValueError('물어본 번호에 대한 답이 하나도 없음')
    return out


def _kill(p):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        p.wait(timeout=2)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass


def call_claude_code(c, image_path, items, workdir, ask_height=False):
    """claude -p 로 묻기 → (answers, raw_info). 실패면 예외 (호출한 쪽이 원래 방식으로 계속)"""
    exe = c['claude_bin']
    found = shutil.which(exe) or (exe if os.path.isfile(exe) else None)
    if not found:
        home_bin = os.path.expanduser('~/.local/bin/claude')
        found = home_bin if exe == 'claude' and os.path.isfile(home_bin) else None
    if not found:
        raise RuntimeError(f"claude 명령을 찾지 못함 ({exe}) — 라즈베리파이에 Claude Code 설치·로그인 필요")
    rel = os.path.basename(image_path)
    prompt = build_prompt(items, rel, ask_height)
    args = [found, '-p', prompt, '--output-format', 'json', '--json-schema', json.dumps(SCHEMA),
            '--allowedTools', 'Read']
    if c.get('model'):
        args += ['--model', str(c['model'])]
    args += [str(a) for a in (c.get('extra_args') or [])]
    env = dict(os.environ)
    p = subprocess.Popen(args, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                         text=True, env=env, start_new_session=True)
    try:
        out, err = p.communicate(timeout=float(c['timeout_s']))
    except subprocess.TimeoutExpired:
        _kill(p)
        raise TimeoutError(f"{float(c['timeout_s']):.0f}초 안에 답이 없음")
    if p.returncode != 0:
        msg = (out or '').strip()[-300:] or (err or '').strip()[-300:]
        try:
            j = json.loads(out)
            msg = str(j.get('result') or msg)[:300]
        except Exception:
            pass
        raise RuntimeError(f"claude 종료 코드 {p.returncode}: {msg}")
    try:
        j = json.loads(out)
    except Exception:
        raise ValueError('claude 출력이 JSON 이 아님: ' + (out or '')[:200])
    if isinstance(j, list):              # 일부 버전: 메시지 목록 → 마지막 result
        j = next((m for m in reversed(j) if isinstance(m, dict) and m.get('type') == 'result'), {})
    if j.get('is_error'):
        raise RuntimeError('claude 오류: ' + str(j.get('result'))[:300])
    d = j.get('structured_output')
    if not isinstance(d, dict):
        d = _extract_json(j.get('result'))
    if d is None:
        raise ValueError('답에서 JSON 을 찾지 못함: ' + str(j.get('result'))[:200])
    info = {'cost_usd': j.get('total_cost_usd'), 'session': j.get('session_id'),
            'structured': isinstance(j.get('structured_output'), dict)}
    return d, info


def call_api(c, image_path, items, url='https://api.anthropic.com/v1/messages', ask_height=False):
    key = os.environ.get('ANTHROPIC_API_KEY', '').strip()
    if not key:
        raise RuntimeError('환경 변수 ANTHROPIC_API_KEY 가 없음')
    with open(image_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()
    body = {'model': c['api_model'], 'max_tokens': 600,
            'messages': [{'role': 'user', 'content': [
                {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': b64}},
                {'type': 'text', 'text': build_prompt(items, None, ask_height)}]}]}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method='POST',
                                 headers={'x-api-key': key, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=float(c['timeout_s'])) as r:
            j = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'API 오류 {e.code}: ' + e.read().decode(errors='ignore')[:200])
    except (TimeoutError, OSError) as e:
        if 'timed out' in str(e) or isinstance(e, TimeoutError):
            raise TimeoutError(f"{float(c['timeout_s']):.0f}초 안에 답이 없음")
        raise RuntimeError(f'연결 실패: {e}')
    text = ''.join(b.get('text', '') for b in j.get('content', []) if b.get('type') == 'text')
    d = _extract_json(text)
    if d is None:
        raise ValueError('답에서 JSON 을 찾지 못함: ' + text[:200])
    return d, {'usage': j.get('usage'), 'structured': False}


def ask(cfg, img, items, folder, cv2, tag='q', ask_height=None):
    """한 번 묻기. items: [{'id','u','v','guess'?}] → dict(ok, answers{id:{...}}, sec, error, kind, image)
    예외를 밖으로 던지지 않음 (언제나 결과 dict)"""
    c = conf_of(cfg)
    if ask_height is None:
        ask_height = str(cfg.get('task', 'task1')) == 'task2'     # 12-07: task2 에서만 높이도 물음
    os.makedirs(folder, exist_ok=True)
    name = f"{tag}_{time.strftime('%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
    path = os.path.join(folder, name)
    t0 = time.monotonic()
    res = {'ok': False, 'answers': {}, 'error': None, 'kind': None, 'image': name, 'backend': c['backend'],
           'asked': [it['id'] for it in items]}
    try:
        im = draw_numbers(img, items, cv2, int(c.get('max_side', 1024)))
        cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if c['backend'] == 'api':
            d, info = call_api(c, path, items, ask_height=ask_height)
        else:
            d, info = call_claude_code(c, path, items, folder, ask_height)
        res['ask_height'] = bool(ask_height)
        res['answers'] = validate(d, {it['id'] for it in items})
        res['info'] = info
        res['ok'] = True
    except TimeoutError as e:
        res['error'], res['kind'] = str(e), 'timeout'
    except ValueError as e:
        res['error'], res['kind'] = str(e), 'bad_json'
    except Exception as e:
        res['error'], res['kind'] = str(e)[:400], 'error'
    res['sec'] = round(time.monotonic() - t0, 2)
    return res


class Assist:
    """한 판(run) 동안의 LLM 질문 상태: 배경 스레드로 묻고, 답을 위치로 물체에 붙임"""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset(None)

    def reset(self, run):
        with getattr(self, 'lock', threading.Lock()):
            self.run, self.calls, self.labels, self.pending, self.thread = run, 0, [], None, None
            self.last = None
            self.asked_xy = []
            self.waited = 0.0                 # 이번 판에 답을 기다린 시간 합 (wait_s 가 판 전체 상한)

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, cfg, run, img, objs, is_known, folder, cv2, log, mode, task='task1'):
        """물어볼 물체가 있고 횟수가 남았으면 배경에서 묻기 시작. 시작했으면 True"""
        c = conf_of(cfg)
        if not c['enabled'] or mode not in (c.get('modes') or []) or img is None:
            return False
        if not c.get(task if task in ('task1', 'task2') else 'task1', True):
            return False                     # 이 과제(task1/task2)에서는 안 씀
        if run != self.run:
            self.reset(run)
        if self.busy() or self.calls >= int(c['max_calls']):
            return False
        tol = float(c['match_cm'])
        need = [o for o in objs if wants_ask(o, cfg, is_known) and 'u' in o and 'v' in o
                and not self.match(o, tol)]
        # 같은 자리를 이미 물어봤는데 답이 '모름'·낮은 확신이면 다시 묻지 않음 (같은 질문 반복 방지)
        need = [o for o in need if not any(math.hypot(o['x'] - x, o['y'] - y) <= tol for x, y in self.asked_xy)]
        if not need:
            return False
        items = [{'id': k + 1, 'u': o['u'], 'v': o['v'], 'x': o['x'], 'y': o['y'],
                  'guess': o.get('name') + (f" or {o['transit_name']}" if o.get('transit_name') else '')}
                 for k, o in enumerate(need[:8])]
        self.calls += 1
        self.pending = {'t0': time.monotonic(), 'items': items}
        cfg_snap = {'llm_assist': c, 'task': cfg.get('task', 'task1')}

        def work():
            r = ask(cfg_snap, img, items, folder, cv2, tag=f'run{run}')
            with self.lock:
                if self.run != run:
                    return
                for it in items:
                    a = r['answers'].get(it['id'])
                    if a:
                        self.asked_xy.append((it['x'], it['y']))      # 답을 받은 자리는 다시 묻지 않음 (실패한 질문만 다시)
                        self.labels.append({'x': it['x'], 'y': it['y'], 'guess': it.get('guess'), **a})
                self.last = dict(r, items=items, t=time.time())
                self.pending = None
            try:
                log(r, items)
            except Exception:
                pass
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        return True

    def match(self, o, tol):
        best, bd = None, tol
        for l in self.labels:
            d = math.hypot(o['x'] - l['x'], o['y'] - l['y'])
            if d <= bd:
                best, bd = l, d
        return best

    def apply(self, objs, cfg, is_known, run, category_of=None):
        """답을 물체에 붙임: 물어볼 대상이고 확신도 ≥ min_conf 이고 재질이 셋 중 하나면 category 를 바꿈. 바꾼 수"""
        c = conf_of(cfg)
        if not c['enabled'] or run is None or run != self.run or not self.labels:
            return 0
        n = 0
        with self.lock:
            for o in objs:
                if not wants_ask(o, cfg, is_known):
                    continue
                l = self.match(o, float(c['match_cm']))
                if not l:
                    continue
                o['llm'] = {'material': l['material'], 'confidence': l['confidence'], 'reason': l.get('reason', '')}
                if l.get('height_cm') is not None:
                    o['llm']['height_cm'] = l['height_cm']      # 12-07 task2 높이 (집기 접근·천천히 시작 높이에만)
                if l.get('pose'):
                    o['llm']['pose'] = l['pose']
                if not needs_help(o, cfg, is_known):
                    continue                     # 재질은 우리 모델이 자신 있으면 그대로 (높이만 붙임)
                if l['material'] in MATS and l['confidence'] >= float(c['min_conf']):
                    if o.get('category') != l['material']:
                        o['llm']['was'] = o.get('category')
                        o['category'] = l['material']
                        n += 1
                    o['llm']['used'] = True
        return n

    def wait(self, max_s, stop_evt=None):
        """답을 기다림 (최대 max_s). 답이 왔으면 True"""
        t0 = time.monotonic()
        while self.busy() and time.monotonic() - t0 < max_s:
            if stop_evt is not None and stop_evt.is_set():
                break
            time.sleep(0.1)
        return not self.busy()


def bench_score(answers, items, truth):
    """벤치마크 한 장면 채점 → [{'id','truth','llm','model','llm_ok','model_ok','conf'}]"""
    rows = []
    for it in items:
        a = answers.get(it['id']) or {}
        t = truth.get(str(it['id'])) or truth.get(it['id'])
        th = truth.get('h_' + str(it['id']))
        rows.append({'id': it['id'], 'truth': t, 'llm': a.get('material'), 'conf': a.get('confidence'),
                     'h_llm': a.get('height_cm'), 'h_truth': th, 'h_persp': it.get('h_persp'),
                     'model': it.get('model_cat'), 'name': it.get('guess'),
                     'llm_ok': bool(t and a.get('material') == t), 'model_ok': bool(t and it.get('model_cat') == t)})
    return rows
