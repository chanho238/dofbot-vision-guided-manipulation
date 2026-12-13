"""물체만 색을 바꾼 학습 사본 만들기 (YOLO 분할 데이터셋, train 만)

색종이 구역(red/green/blue_zone)은 색으로만 구분되므로 이미지 전체 색상(Hue) 증강을 쓰면 구역 인식이 망가져요.
이 스크립트는 라벨 다각형(마스크) 안쪽, 그것도 '바꿔도 되는 물체'만 색상을 돌리고, 구역·그리퍼·테이블은 그대로 둬요.

사용 (Colab 또는 PC, Roboflow 에서 'YOLOv8/YOLO11 Segmentation' 형식으로 받은 폴더):
    python recolor_objects.py --data /content/dataset --copies 2
    → train/images/<이름>__rc1.jpg, train/labels/<이름>__rc1.txt ... 가 추가됨 (라벨은 그대로 복사)

옵션
    --copies N        사진 한 장당 사본 수 (기본 2, 원본의 2~3배 이하 권장)
    --classes a,b     색을 바꿀 클래스 (기본: 구역·그리퍼를 뺀 전부)
    --exclude a,b     색을 바꾸지 않을 클래스 (기본: red_zone,green_zone,blue_zone,gripper)
    --hue 0.5         색상 변화 최대 폭 (0~0.5, 0.5 = 색상환 반 바퀴)
    --sat 0.3         채도 변화 폭 (±30%)
    --p 0.7           물체마다 색을 바꿀 확률 (일부는 원래 색 유지)
    --tint 0.4        물체마다 '흰·회색 부분에 색 입히기' 확률. 흰색은 채도가 0이라 Hue 를 돌려도 안 바뀌어요
                      (요거트컵처럼 흰 물체 → 다른 조의 색 있는 라벨 흉내)
    --tint_exclude yakult
                      색 입히기에서 뺄 클래스 (기본: yakult). 모든 조가 같은 65ml 흰 반투명 용기라 색이 다를 일이 없고,
                      색을 입히면 '흰 반투명' 단서가 사라져 누운 야쿠르트를 비닐로 보는 경향이 커졌어요
    --dry             파일을 만들지 않고 몇 장 만들지만 출력
    --split valid --to valid_rc
                      검증용 '색 바꾼 valid' 를 따로 만들기 (원본 valid 는 그대로, 새 폴더에 사본만).
                      data.yaml 의 val 을 [valid/images, valid_rc/images] 로 두면 '색이 달라도 맞히는지'가
                      best.pt 선택 기준에 들어가요 (안 그러면 원래 색 val 만 보고 1 epoch 째를 고를 수 있음)
기본(train)일 때 valid / test 는 건드리지 않아요.
"""
import argparse
import glob
import os
import random

import cv2
import numpy as np


def load_names(data_dir):
    p = os.path.join(data_dir, 'data.yaml')
    names = None
    try:
        import yaml
        with open(p) as f:
            y = yaml.safe_load(f)
        names = y.get('names')
    except Exception:
        txt = open(p).read()
        for line in txt.splitlines():
            if line.strip().startswith('names:'):
                inner = line.split('[', 1)[1].rsplit(']', 1)[0]
                names = [x.strip().strip("'\"") for x in inner.split(',') if x.strip()]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    if not names:
        raise SystemExit('data.yaml 에서 names 를 못 읽었어요')
    return list(names)


def read_labels(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        v = line.split()
        if len(v) < 7:            # 분할 다각형이 아니면(박스 5개 값) 건너뜀
            continue
        k = int(float(v[0]))
        pts = np.array([float(x) for x in v[1:]], np.float32).reshape(-1, 2)
        out.append((k, pts))
    return out


def recolor(img, polys, rng, hue, sat, p, tint=0.0, tint_mask=None):
    """polys: [(정규화 다각형)] → 다각형마다 다른 색상으로"""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    changed = 0
    for i, pts in enumerate(polys):
        tint_ok = tint_mask is None or tint_mask[i]
        if rng.random() > p:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(pts * [w, h]).astype(np.int32)], 255)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))          # 가장자리 1px 은 그대로 (배경 번짐 방지)
        sel = m > 0
        if not sel.any():
            continue
        dh = int(round(rng.uniform(-hue, hue) * 180))       # OpenCV Hue 는 0~179
        hsv[..., 0][sel] = (hsv[..., 0][sel] + dh) % 180
        s = rng.uniform(1 - sat, 1 + sat)
        hsv[..., 1][sel] = np.clip(hsv[..., 1][sel] * s, 0, 255)
        if tint_ok and tint > 0 and rng.random() < tint:
            # 흰·회색(채도 낮음) 픽셀에 무작위 색 입히기. 아주 밝은 반사광(V 245↑)은 그대로
            low = sel & (hsv[..., 1] < 50) & (hsv[..., 2] < 245)
            if low.any():
                hsv[..., 0][low] = rng.randrange(180)
                hsv[..., 1][low] = int(rng.uniform(70, 190))
        changed += 1
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='data.yaml 이 있는 데이터셋 폴더')
    ap.add_argument('--copies', type=int, default=2)
    ap.add_argument('--classes', default='')
    ap.add_argument('--exclude', default='red_zone,green_zone,blue_zone,gripper')
    ap.add_argument('--hue', type=float, default=0.5)
    ap.add_argument('--sat', type=float, default=0.3)
    ap.add_argument('--p', type=float, default=0.7)
    ap.add_argument('--tint', type=float, default=0.4)
    ap.add_argument('--tint_exclude', default='yakult')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--split', default='train', help='원본 폴더 (train / valid)')
    ap.add_argument('--to', default='', help='사본을 넣을 폴더 (기본: 같은 폴더). 예: valid_rc')
    a = ap.parse_args()

    names = load_names(a.data)
    exclude = {x.strip() for x in a.exclude.split(',') if x.strip()}
    if a.classes:
        target = {x.strip() for x in a.classes.split(',') if x.strip()} - exclude
    else:
        target = set(names) - exclude
    target_idx = {i for i, n in enumerate(names) if n in target}
    tint_ex = {x.strip() for x in a.tint_exclude.split(',') if x.strip()}
    print('색을 바꿀 클래스:', sorted(target))
    print('그대로 둘 클래스:', sorted(set(names) - target))

    if a.split != 'train' and not a.to:
        raise SystemExit('train 이 아닌 폴더는 --to 로 새 폴더를 지정하세요 (원본 검증 사진을 섞지 않게)')
    tr_img = os.path.join(a.data, a.split, 'images')
    tr_lab = os.path.join(a.data, a.split, 'labels')
    out_img = os.path.join(a.data, a.to, 'images') if a.to else tr_img
    out_lab = os.path.join(a.data, a.to, 'labels') if a.to else tr_lab
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lab, exist_ok=True)
    imgs = sorted(p for p in glob.glob(os.path.join(tr_img, '*')) if '__rc' not in os.path.basename(p))
    rng = random.Random(a.seed)
    made = skipped = 0
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = os.path.join(tr_lab, stem + '.txt')
        labs = read_labels(lp)
        polys = [pts for k, pts in labs if k in target_idx]
        tmask = [names[k] not in tint_ex for k, pts in labs if k in target_idx]
        if not polys:
            skipped += 1
            continue
        if a.dry:
            made += a.copies
            continue
        img = cv2.imread(ip)
        if img is None:
            skipped += 1
            continue
        for c in range(1, a.copies + 1):
            out, n = recolor(img, polys, rng, a.hue, a.sat, a.p, a.tint, tmask)
            if n == 0:
                continue
            cv2.imwrite(os.path.join(out_img, f'{stem}__rc{c}.jpg'), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(lp) as f_in, open(os.path.join(out_lab, f'{stem}__rc{c}.txt'), 'w') as f_out:
                f_out.write(f_in.read())
            made += 1
    print(f'원본 {len(imgs)}장 → 사본 {made}장 {"(예상)" if a.dry else "추가"} · 바꿀 물체 없는 사진 {skipped}장')
    print('valid / test 는 그대로예요. 이 폴더로 학습하거나, Roboflow 에서 학습하려면 train 폴더를 다시 업로드하세요.')


if __name__ == '__main__':
    main()
