# 간소화 ACT (Action Chunking Transformer, CVAE 제외) - 손목 영상 + 관절 상태 -> 앞으로 K 스텝 관절 명령
# 대시보드 core.ActPolicy 형식: 입력 image(1,3,H,W, RGB 0~1) / state(1,6, 정규화) -> 출력 (1,K,6, 정규화), meta {K,H,W,hz,cams,mean,std}
import os, glob, json, time, math, random, sys
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0); random.seed(0)
D = os.path.expanduser('~/act_build/data'); O = os.path.expanduser('~/act_build/out'); os.makedirs(O, exist_ok=True)
K, HZ, EPOCHS, BS = 20, 10, int(os.environ.get('EPOCHS', 60)), 32
MODE = os.environ.get('MODE', 'seg')            # seg = 집기 구간만 (하이브리드용) / full = 에피소드 전체

eps = []
for f in sorted(glob.glob(D + '/*.npz')):
    z = np.load(f); n = os.path.basename(f)[:-4]
    s, e = [int(v) for v in z['seg']]
    if MODE == 'seg' and s < 0:
        continue
    rng = (s, e) if MODE == 'seg' else (0, len(z['state']))
    eps.append({'name': n, 'color': n.split('_')[0], 'S': z['state'], 'A': z['action'], 'I': z['wrist'][..., ::-1].copy(),
                'valid': z['valid'], 'rng': rng})
import cv2
RH, RW = int(os.environ.get('RH', 48)), int(os.environ.get('RW', 64))   # Pi CPU 학습용으로 이미지 축소
for e in eps:
    if e['I'].shape[1:3] != (RH, RW):
        e['I'] = np.stack([cv2.resize(x, (RW, RH), interpolation=cv2.INTER_AREA) for x in e['I']])
# 검증: 색(재질)마다 마지막 에피소드 1개씩 빼 둠 (학습에 안 씀)
val_names = set()
for c in ('blue', 'green', 'red'):
    cs = [e['name'] for e in eps if e['color'] == c and e['valid'][e['rng'][0]:e['rng'][1]].mean() > 0.9]   # 손목 영상 있는 것만
    if cs:
        val_names.add(cs[-1])
tr = [e for e in eps if e['name'] not in val_names]; va = [e for e in eps if e['name'] in val_names]
allv = np.concatenate([np.concatenate([e['S'], e['A']]) for e in tr])
mean = allv.mean(0).astype(np.float32); std = (allv.std(0) + 1e-3).astype(np.float32)

def samples(es):
    out = []
    for ei, e in enumerate(es):
        a, b = e['rng']
        for t in range(a, b):
            if e['valid'][t]:
                out.append((ei, t))
    return out

def batch(es, idx, aug=False):
    imgs, sts, acts, masks = [], [], [], []
    for ei, t in idx:
        e = es[ei]; T = len(e['A'])
        im = e['I'][t].astype(np.float32) / 255.0
        if aug:
            im = np.clip(im * random.uniform(0.8, 1.2) + random.uniform(-0.06, 0.06), 0, 1)
            dx, dy = random.randint(-4, 4), random.randint(-3, 3)
            im = np.roll(np.roll(im, dx, 1), dy, 0)
        imgs.append(im.transpose(2, 0, 1))
        sts.append((e['S'][t] - mean) / std)
        j = np.arange(t, t + K); m = (j < T).astype(np.float32); j = j.clip(0, T - 1)
        acts.append((e['A'][j] - mean) / std); masks.append(m)
    f = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
    return f(imgs), f(sts), f(acts), f(masks)

class MHA(nn.Module):
    """주의(attention)를 행렬곱으로 직접 계산 (Pi ARM 에서 nn.MultiheadAttention 이 매우 느려서)"""
    def __init__(self, d, h):
        super().__init__(); self.h = h
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
    def forward(self, x, mem=None):
        mem = x if mem is None else mem
        B, N, D = x.shape; M = mem.shape[1]; h = self.h; dh = D // h
        q = self.q(x).reshape(B, N, h, dh).transpose(1, 2)
        k = self.k(mem).reshape(B, M, h, dh).transpose(1, 2)
        v = self.v(mem).reshape(B, M, h, dh).transpose(1, 2)
        a = torch.softmax(torch.matmul(q, k.transpose(2, 3)) / math.sqrt(dh), -1)
        return self.o(torch.matmul(a, v).transpose(1, 2).reshape(B, N, D))

class EncL(nn.Module):
    def __init__(self, d, h=4):
        super().__init__(); self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d); self.a = MHA(d, h)
        self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)); self.dr = nn.Dropout(0.1)
    def forward(self, x):
        x = x + self.dr(self.a(self.n1(x)))
        return x + self.dr(self.f(self.n2(x)))

class DecL(nn.Module):
    def __init__(self, d, h=4):
        super().__init__(); self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa, self.ca = MHA(d, h), MHA(d, h)
        self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)); self.dr = nn.Dropout(0.1)
    def forward(self, x, mem):
        x = x + self.dr(self.sa(self.n1(x)))
        x = x + self.dr(self.ca(self.n2(x), mem))
        return x + self.dr(self.f(self.n3(x)))

class ACTLite(nn.Module):
    def __init__(self, K=20, d=96, H=48, W=64):
        super().__init__()
        c = lambda i, o, k, s: nn.Sequential(nn.Conv2d(i, o, k, s, k // 2), nn.BatchNorm2d(o), nn.ReLU())
        self.cnn = nn.Sequential(c(3, 16, 5, 2), c(16, 32, 3, 2), c(32, 64, 3, 2), c(64, d, 3, 2))
        hh, ww = math.ceil(H / 16), math.ceil(W / 16)
        self.pos = nn.Parameter(torch.zeros(1, hh * ww + 1, d)); nn.init.normal_(self.pos, std=0.02)
        self.st = nn.Linear(6, d)
        self.enc = nn.ModuleList([EncL(d) for _ in range(2)])
        self.q = nn.Parameter(torch.zeros(1, K, d)); nn.init.normal_(self.q, std=0.02)
        self.dec = nn.ModuleList([DecL(d) for _ in range(2)])
        self.nf = nn.LayerNorm(d); self.out = nn.Linear(d, 6)
    def forward(self, image, state):
        f = self.cnn(image).flatten(2).transpose(1, 2)
        x = torch.cat([self.st(state)[:, None], f], 1) + self.pos
        for l in self.enc:
            x = l(x)
        y = self.q.expand(image.shape[0], -1, -1)
        for l in self.dec:
            y = l(y, x)
        return self.out(self.nf(y))

H, W = eps[0]['I'].shape[1:3]
net = ACTLite(K, int(os.environ.get('DM', 96)), H, W)
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
str_, sva = samples(tr), samples(va)
steps_per = max(1, len(str_) // BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EPOCHS * steps_per)
print('MODE', MODE, 'train eps', len(tr), 'val eps', sorted(val_names), 'train samples', len(str_), 'val samples', len(sva), 'params', sum(p.numel() for p in net.parameters()), flush=True)

def evaluate():
    net.eval(); err_first, err_all, base_first, base_all = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(sva), 128):
            im, st, ac, m = batch(va, sva[i:i + 128])
            p = net(im, st) * torch.tensor(std) + torch.tensor(mean)
            g = ac * torch.tensor(std) + torch.tensor(mean)
            s0 = st * torch.tensor(std) + torch.tensor(mean)
            e = (p - g).abs(); b = (s0[:, None, :] - g).abs()         # 기준선: 지금 자세 그대로 유지
            mm = m[..., None]
            err_first.append(e[:, 0]); base_first.append(b[:, 0])
            err_all.append((e * mm).sum((0, 1)) / mm.sum().clamp(min=1)); base_all.append((b * mm).sum((0, 1)) / mm.sum().clamp(min=1))
    net.train()
    ef = torch.cat(err_first).mean(0); bf = torch.cat(base_first).mean(0)
    ea = torch.stack(err_all).mean(0); ba = torch.stack(base_all).mean(0)
    return {'first_deg': ef.tolist(), 'first_mean': float(ef.mean()), 'chunk_deg': ea.tolist(), 'chunk_mean': float(ea.mean()),
            'base_first_mean': float(bf.mean()), 'base_chunk_mean': float(ba.mean()), 'base_chunk_deg': ba.tolist()}

BUDGET = float(os.environ.get('BUDGET_MIN', 120)) * 60
if os.environ.get('SMOKE'):
    str_, sva = str_[:64], sva[:32]
hist = []; t0 = time.time(); best = 1e9
for ep in range(EPOCHS):
    if ep > 0 and time.time() - t0 > BUDGET:
        print('시간 예산 도달 → 학습 종료', ep, flush=True); break
    random.shuffle(str_); tl = []
    for i in range(0, len(str_) - BS + 1, BS):
        im, st, ac, m = batch(tr, str_[i:i + BS], aug=True)
        loss = ((net(im, st) - ac).abs() * m[..., None]).sum() / (m.sum() * 6)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        tl.append(float(loss))
    ev = evaluate()
    hist.append({'epoch': ep + 1, 'train_l1': float(np.mean(tl)), **{k: ev[k] for k in ('first_mean', 'chunk_mean', 'base_first_mean', 'base_chunk_mean')}, 'sec': round(time.time() - t0)})
    print(hist[-1], flush=True)
    if ev['chunk_mean'] < best or ep == 0:
        best = ev['chunk_mean']; torch.save(net.state_dict(), O + '/best_' + MODE + '.pt'); best_ev = ev
json.dump({'mode': MODE, 'K': K, 'H': H, 'W': W, 'hist': hist, 'best': best_ev, 'val_eps': sorted(val_names),
           'train_eps': [e['name'] for e in tr], 'train_samples': len(str_), 'val_samples': len(sva),
           'mean': mean.tolist(), 'std': std.tolist()}, open(O + '/train_' + MODE + '.json', 'w'), indent=1)
# 검증 에피소드 1개: 예측(첫 스텝) vs 실제 명령 곡선 (보고서 그림용)
net.load_state_dict(torch.load(O + '/best_' + MODE + '.pt')); net.eval(); curves = {}
with torch.no_grad():
    for e in va:
        a, b = e['rng']; idx = [(va.index(e), t) for t in range(a, b) if e['valid'][t]]
        im, st, ac, m = batch(va, idx)
        p = net(im, st) * torch.tensor(std) + torch.tensor(mean)
        curves[e['name']] = {'t': [t for _, t in idx], 'pred': p[:, 0].round(decimals=1).tolist(), 'true': e['A'][[t for _, t in idx]].round(1).tolist(), 'state': e['S'][[t for _, t in idx]].round(1).tolist()}
json.dump(curves, open(O + '/curves_' + MODE + '.json', 'w'))
# ONNX 내보내기 (대시보드 형식)
net.cpu().eval()
torch.onnx.export(net, (torch.zeros(1, 3, H, W), torch.zeros(1, 6)), O + '/act_' + MODE + '.onnx', input_names=['image', 'state'], output_names=['actions'], opset_version=14)
json.dump({'K': K, 'H': int(H), 'W': int(W), 'hz': HZ, 'cams': ['wrist'], 'mean': mean.tolist(), 'std': std.tolist(),
           'model': 'ACT-lite (CNN + Transformer enc/dec, CVAE 제외)', 'mode': MODE, 'trained_on': 'act_data 11-23 조이스틱 시연',
           'val_chunk_mae_deg': round(best, 2)}, open(O + '/act_' + MODE + '_meta.json', 'w'), indent=1)
import onnxruntime as ort
s = ort.InferenceSession(O + '/act_' + MODE + '.onnx', providers=['CPUExecutionProvider'])
im, st, ac, m = batch(va, sva[:1]); po = s.run(None, {'image': im.numpy(), 'state': st.numpy()})[0]
with torch.no_grad():
    pt = net(im, st).numpy()
print('ONNX max diff', float(np.abs(po - pt).max()), flush=True)
print('DONE', flush=True)
