"""대시보드 회귀 시험 한 번에 돌리기 (시뮬 모드, 실제 팔·카메라 안 씀)
    cd ~/dofbot_dashboard && python3 tests/run_all.py            # 전부
    python3 tests/run_all.py t15 t14                             # 이름에 들어간 것만
통과 기준: 각 시험이 오류 없이 끝나고 'FAIL' 줄이 없음. 실패한 시험은 tests/logs/<이름>.txt 를 보세요.
※ 시험마다 대시보드를 새로 띄우므로 실행 중인 app.py 는 먼저 끄세요 — 포트·카메라를 같이 쓰면 충돌"""
import os, sys, subprocess, tempfile, time, glob
here = os.path.dirname(os.path.abspath(__file__))
logs = os.path.join(here, 'logs'); os.makedirs(logs, exist_ok=True)
names = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(here, 't[0-9]*.py')))
want = sys.argv[1:]
if want:
    names = [n for n in names if any(w in n for w in want)]
bad = []
for n in names:
    work = tempfile.mkdtemp(prefix=f'dofbot_{n}_')
    t0 = time.time()
    env = dict(os.environ, DOFBOT_TEST_WORK=work)
    try:
        p = subprocess.run([sys.executable, '-u', os.path.join(here, n + '.py')], cwd=work, env=env,
                           capture_output=True, text=True, timeout=600)
        out, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (e.stdout or '') if isinstance(e.stdout, str) else '', 'timeout'
    open(os.path.join(logs, n + '.txt'), 'w').write(out)
    fails = [l for l in out.splitlines() if l.startswith('FAIL')]
    tb = 'Traceback' in out
    passes = sum(1 for l in out.splitlines() if l.startswith('PASS'))
    ok = rc == 0 and not fails and not tb
    if not ok:
        bad.append(n)
    print(f"{'✅' if ok else '❌'} {n:34s} {time.time() - t0:5.1f}s  PASS {passes}" + (f"  FAIL {len(fails)}" if fails else '')
          + (f'  rc={rc}' if rc != 0 else '') + ('  Traceback' if tb else ''))
    for l in fails[:3]:
        print('     ', l[:120])
print(f"\n{len(names) - len(bad)}/{len(names)} 통과" + (f" — 실패: {', '.join(bad)} (tests/logs/ 참고)" if bad else ''))
sys.exit(1 if bad else 0)
