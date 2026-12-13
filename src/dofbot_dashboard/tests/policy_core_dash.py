# 정책 학습 핵심 코드 — 대시보드 녹화용 (카메라 최대 속도로 저장된 에피소드를 10Hz 로 다시 뽑아 학습)
import os, glob, json, csv, math, random
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

H, W = 120, 160      # 정책 입력 이미지 크기
K = 10               # action chunk 길이 (10Hz -> 1초)
ADIM = 6


def load_episode(ep_dir):
    with open(os.path.join(ep_dir, 'data.csv')) as f:
        rows = list(csv.DictReader(f))
    acts, imgs = [], []
    for r in rows:
        p = os.path.join(ep_dir, 'frames', f"{int(r['idx']):06d}.jpg")
        if r['img_ok'] != '1' or not os.path.exists(p):
            continue
        img = cv2.imread(p)
        img = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        imgs.append(img)
        acts.append([float(r[f'a{i}']) for i in range(1, 7)])
    acts = np.array(acts, np.float32)
    imgs = np.stack(imgs) if imgs else np.zeros((0, H, W, 3), np.uint8)
    # 앞뒤 대기 구간 잘라내기 (움직이기 전/후 5프레임만 남김)
    if len(acts) > 1:
        moving = np.where(np.abs(np.diff(acts, axis=0)).max(1) > 0)[0]
        if len(moving):
            s, e = max(0, moving[0] - 5), min(len(acts), moving[-1] + 7)
            acts, imgs = acts[s:e], imgs[s:e]
    return imgs, acts


def load_episode_segments(ep_dir, hz=10, offset=0.0, max_gap_s=None):
    """시연을 '시간 공백' 기준으로 나눈 조각들 [(imgs, acts), ...]
    - 10Hz 로 다시 뽑을 때 가장 가까운 줄이 max_gap_s(기본 0.75/hz) 보다 멀면 그 칸은 버림
      (예전엔 2초 공백의 경계 사진 두 장이 10Hz 21칸으로 늘어남)
    - 공백 앞뒤는 다른 조각 → 행동 묶음(K 스텝)이 공백을 가로지르지 않음"""
    return _load_dash(ep_dir, hz, offset, max_gap_s, split=True)


def load_episode_dash(ep_dir, hz=10, offset=0.0, max_gap_s=None):
    """(호환) 조각을 이어 붙인 것 — 학습에는 load_episode_segments 를 쓰세요"""
    segs = _load_dash(ep_dir, hz, offset, max_gap_s, split=True)
    if not segs:
        return np.zeros((0, H, W, 3), np.uint8), np.zeros((0, ADIM), np.float32)
    return np.concatenate([s[0] for s in segs]), np.concatenate([s[1] for s in segs])


def _frames_ok(ep_dir):
    d = os.path.join(ep_dir, 'frames')
    if not os.path.isdir(d):
        return False
    vid = any(os.path.exists(os.path.join(ep_dir, 'wrist' + e)) for e in ('.avi', '.mp4'))
    if not vid:
        return True
    try:
        return bool(json.load(open(os.path.join(d, '.extract.json'))).get('complete'))
    except Exception:
        return False                       # 영상에서 덜 뽑힌 폴더 → 원본 영상을 씀


def _load_dash(ep_dir, hz=10, offset=0.0, max_gap_s=None, split=True):
    """대시보드 녹화(카메라 최대 속도, 보통 20~30fps)를 실행 속도(hz, 기본 10Hz)에 맞게 다시 뽑기.
    이미지(frames/000000.jpg)와 영상(wrist.avi·mp4) 저장 둘 다 읽음.
    offset(0~1): 시작 시점을 1/hz 의 몇 분의 1 만큼 밀어서 → 같은 시연에서 서로 다른 10Hz 데이터 여러 벌"""
    with open(os.path.join(ep_dir, 'data.csv')) as f:
        all_rows = list(csv.DictReader(f))
    # 화면 저장 실패(img_ok=0)·관절 측정 실패(joint_ok=0) 줄은 뺌 → 다른 장면과 정답 동작이 짝지어지지 않게
    # + 앞 줄과 같은 손목 사진(dup=1: 카메라 멈춤·중복)도 뺌 → 센서가 멈춘 구간에서 학습 줄이 늘지 않음
    rows = [r for r in all_rows if r.get('img_ok', '1') == '1' and r.get('joint_ok', '1') == '1' and r.get('dup', '0') != '1']
    if len(rows) < 2:
        return []
    ts = np.array([float(r['t']) for r in rows])
    want = np.arange(ts[0] + offset / hz, ts[-1] + 1e-6, 1.0 / hz)
    pick = np.clip(np.searchsorted(ts, want), 0, len(ts) - 1)
    pick = [p - 1 if p > 0 and abs(ts[p - 1] - w) < abs(ts[p] - w) else p for p, w in zip(pick, want)]
    gap = max_gap_s if max_gap_s is not None else 0.75 / hz      # 카메라 30fps 녹화면 가까운 줄은 0.02초 안
    seg_id, sid, prev = [], 0, None
    for p, w in zip(pick, want):
        if abs(ts[p] - w) > gap:
            seg_id.append(None)            # 이 칸 근처에 실제 줄이 없음 (공백) → 버리고 다음 조각
            sid += 1 if prev is not None else 0
            prev = None
            continue
        seg_id.append(sid)
        prev = sid
    acts, imgs = [], []
    # 영상으로 저장한 에피소드(wrist.avi / wrist.mp4)면 필요한 프레임만 영상에서 바로 꺼냄 (영상 프레임 번호 = idx)
    vid = next((os.path.join(ep_dir, 'wrist' + e) for e in ('.avi', '.mp4')
                if os.path.exists(os.path.join(ep_dir, 'wrist' + e))), None)
    vframes = {}
    use_vid = vid and not _frames_ok(ep_dir)
    has_vcol = any(r.get('vid') not in (None, '') for r in all_rows)
    def vidx(r):                           # 새 형식: 줄마다 적힌 영상 번호 / 옛 형식: 줄 번호 = 영상 번호
        return int(r['vid']) if has_vcol and r.get('vid') not in (None, '', '-1') else (None if has_vcol else int(r['idx']))
    if use_vid:
        if not has_vcol:                   # 옛 형식: 디코딩 프레임 수가 줄 수와 다르면 어긋났을 수 있어 통째로 뺌
            cap, dec = cv2.VideoCapture(vid), 0
            while cap.grab():
                dec += 1
            cap.release()
            if dec != len(all_rows):
                print(f'⚠ {os.path.basename(ep_dir)}: 영상 {dec}장 ≠ 줄 {len(all_rows)}개 → 관절·화면 어긋남 가능, 이 시연은 뺌')
                return []
        need = set(v for v in (vidx(rows[p]) for p in pick) if v is not None)
        cap, k = cv2.VideoCapture(vid), 0
        while need and k <= max(need):
            ok, fr = cap.read()
            if not ok:
                break
            if k in need:
                vframes[k] = fr
            k += 1
        cap.release()
    sids = []
    for p, s_ in zip(pick, seg_id):
        if s_ is None:
            continue
        r = rows[p]
        if use_vid:
            v = vidx(r)
            img = vframes.get(v) if v is not None else None
        else:
            img = cv2.imread(os.path.join(ep_dir, 'frames', f"{int(r['idx']):06d}.jpg"))
        if img is None:
            continue
        imgs.append(cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        acts.append([float(r[f'a{i}']) for i in range(1, 7)])
        sids.append(s_)
    out = []
    for s_ in sorted(set(sids)):
        ix = [k for k, v in enumerate(sids) if v == s_]
        a_ = np.array([acts[k] for k in ix], np.float32)
        i_ = np.stack([imgs[k] for k in ix]) if ix else np.zeros((0, H, W, 3), np.uint8)
        out.append((i_, a_))
    if out:                                # 앞 대기는 첫 조각, 뒤 대기는 마지막 조각에서 잘라내기
        i0, a0 = out[0]
        mv = np.where(np.abs(np.diff(a0, axis=0)).max(1) > 0)[0] if len(a0) > 1 else []
        if len(mv):
            out[0] = (i0[max(0, mv[0] - 3):], a0[max(0, mv[0] - 3):])
        i1, a1 = out[-1]
        mv = np.where(np.abs(np.diff(a1, axis=0)).max(1) > 0)[0] if len(a1) > 1 else []
        if len(mv):
            out[-1] = (i1[:mv[-1] + 5], a1[:mv[-1] + 5])
    return [s for s in out if len(s[1]) > 0]


def find_episodes(root, object_name=None, only_success=True, only_checked=False):
    """only_success: meta.success=True 만 / only_checked: 대시보드에서 닫힘·들어올림 화면을 보고 성공 표시한 것만"""
    eps = []
    for d in sorted(glob.glob(os.path.join(root, '**', 'ep_*'), recursive=True)):
        mp = os.path.join(d, 'meta.json')
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp))
        if object_name and m.get('object') != object_name:
            continue
        if only_success and m.get('success') is not True:
            continue
        if only_checked and not m.get('success_checked'):
            continue
        if (m.get('qa') or {}).get('level') == 'bad':
            continue                       # 대시보드 검사에서 '나쁨'(관절·화면 어긋남 등)
        eps.append(d)
    return eps


class ChunkDataset(torch.utils.data.Dataset):
    """입력: (이미지_t, 명령값_t) / 정답: 명령값_{t+1..t+K} (끝은 마지막 값으로 채우고 mask=0)"""
    def __init__(self, episodes, mean, std, augment=False):
        self.items = []
        self.eps = episodes
        self.mean, self.std = mean, std
        self.augment = augment
        for e, (imgs, acts) in enumerate(episodes):
            for t in range(len(acts) - 1):
                self.items.append((e, t))
        self.jitter = torchvision.transforms.ColorJitter(0.3, 0.3, 0.3, 0.03)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e, t = self.items[i]
        imgs, acts = self.eps[e]
        T = len(acts)
        idx = np.arange(t + 1, t + 1 + K)
        mask = (idx < T).astype(np.float32)
        idx = np.minimum(idx, T - 1)
        target = (acts[idx] - self.mean) / self.std
        state = (acts[t] - self.mean) / self.std
        img = torch.from_numpy(imgs[t]).permute(2, 0, 1).float() / 255.0
        if self.augment:
            pad = 8
            img = F.pad(img[None], (pad, pad, pad, pad), mode='replicate')[0]
            dx, dy = random.randint(0, 2 * pad), random.randint(0, 2 * pad)
            img = img[:, dy:dy + H, dx:dx + W]
            img = self.jitter(img)
        return img, torch.from_numpy(state), torch.from_numpy(target.astype(np.float32)), torch.from_numpy(mask)


class Policy(nn.Module):
    """ResNet18(ImageNet 사전학습) 이미지 특징 + 현재 명령값 -> 완전연결층 -> 앞으로 K스텝 관절 명령 (행동 묶음)
    ※ 원 논문·LeRobot 의 ACT(Action Chunking with Transformers)는 Transformer 인코더·디코더 + CVAE 구조예요.
      이 모델은 ACT 의 '행동 묶음 예측 + temporal ensemble' 아이디어만 쓴 경량 기준선 (Pi 5 CPU 실행용)."""
    def __init__(self, k=K, adim=ADIM, pretrained=True):
        super().__init__()
        weights = 'IMAGENET1K_V1' if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        r.fc = nn.Identity()
        self.enc = r
        self.state_mlp = nn.Sequential(nn.Linear(adim, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(512 + 64, 512), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(512, k * adim))
        self.k, self.adim = k, adim
        self.register_buffer('im_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('im_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image, state):
        x = (image - self.im_mean) / self.im_std
        f = self.enc(x)
        s = self.state_mlp(state)
        return self.head(torch.cat([f, s], 1)).view(-1, self.k, self.adim)


def train(episodes, epochs=60, batch=64, lr=3e-4, val_ratio=0.1, device=None, pretrained=True, log=print, val_episodes=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    all_acts = np.concatenate([a for _, a in episodes])
    mean = all_acts.mean(0).astype(np.float32)
    std = np.maximum(all_acts.std(0), 1.0).astype(np.float32)
    if val_episodes is not None:          # 검증용 에피소드를 따로 받으면 그대로 사용 (같은 시연이 양쪽에 섞이지 않게)
        tr_eps, val_eps = list(episodes), list(val_episodes)
        if not val_eps:
            log('⚠ 검증 시연 없이 학습 (val = train 점수, 과적합을 못 봐요)')
    else:
        # 주의: episodes 에 같은 시연을 여러 offset 으로 뽑은 묶음이 섞여 있으면 여기서 나누면 같은 원본이 양쪽에 들어가요
        log('⚠ val_episodes 를 안 줘서 묶음 단위로 나눔 — 같은 시연의 여러 offset 이면 검증 점수가 부풀어요')
        idx = list(range(len(episodes)))
        random.Random(0).shuffle(idx)
        nv = max(1, int(len(idx) * val_ratio)) if len(idx) > 1 else 0
        val_eps = [episodes[i] for i in idx[:nv]]
        tr_eps = [episodes[i] for i in idx[nv:]]
    tr = torch.utils.data.DataLoader(ChunkDataset(tr_eps, mean, std, True), batch_size=batch, shuffle=True,
                                     num_workers=2, drop_last=False)
    va = torch.utils.data.DataLoader(ChunkDataset(val_eps, mean, std, False), batch_size=batch) if val_eps else None
    model = Policy(pretrained=pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def run(loader, training):
        model.train(training)
        tot, n = 0.0, 0
        with torch.set_grad_enabled(training):
            for img, st, tg, mk in loader:
                img, st, tg, mk = img.to(device), st.to(device), tg.to(device), mk.to(device)
                pred = model(img, st)
                loss = ((pred - tg).abs().mean(-1) * mk).sum() / mk.sum().clamp(min=1)   # L1, 패딩 제외
                if training:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                tot += loss.item() * len(img)
                n += len(img)
        return tot / max(n, 1)

    best, best_state = 1e9, None
    for ep in range(epochs):
        tl = run(tr, True)
        vl = run(va, False) if va else tl
        sched.step()
        if vl < best:
            best, best_state = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        # 정규화 해제한 평균 관절 오차(도)도 같이 보여줌
        log(f'epoch {ep+1:3d}  train {tl:.4f}  val {vl:.4f}  (val 평균오차 약 {vl*float(std.mean()):.1f}°)')
    model.load_state_dict(best_state)
    model.eval().cpu()
    return model, mean, std


def export_onnx(model, mean, std, out_dir, hz=10):
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, 'policy.onnx')
    args = (torch.zeros(1, 3, H, W), torch.zeros(1, ADIM))
    kw = dict(input_names=['image', 'state'], output_names=['actions'], opset_version=13)
    try:
        torch.onnx.export(model, args, onnx_path, dynamo=False, **kw)
    except TypeError:          # 예전 PyTorch 버전
        torch.onnx.export(model, args, onnx_path, **kw)
    meta = dict(H=H, W=W, K=K, hz=hz, mean=mean.tolist(), std=std.tolist())
    json.dump(meta, open(os.path.join(out_dir, 'policy_meta.json'), 'w'), indent=2)
    return onnx_path
