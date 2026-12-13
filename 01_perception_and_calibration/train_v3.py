"""v3 학습 한 번에: 데이터셋 복사 → 물체 색 증강(train) → 색 바꾼 검증(valid_rc) → 학습 → 물체별 평가

    python train_v3.py --data "./dataset" --start weights_v1.pt
    (옵션: --compare weights_v2.pt  → v2 와 같은 표로 비교)

- 원본 데이터셋은 건드리지 않아요: <data>_v3 폴더에 복사해서 작업
- data_v3.yaml: val = [valid/images, valid_rc/images] → '색이 달라도 맞히는지'가 best.pt 선택 기준에 들어감
- 조기 종료 사실상 끔 (patience = epochs)
결과: runs/segment/v3/weights/best.pt (+ last.pt), 마지막에 물체별 표 출력
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from recolor_objects import load_names  # noqa: E402


def run(args):
    print('\n$ ' + ' '.join(args), flush=True)
    subprocess.run(args, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='Roboflow 에서 받은 YOLO Segmentation 폴더 (data.yaml 있는 곳)')
    ap.add_argument('--start', default='weights_v1.pt', help='이어서 학습할 가중치 (v1 권장)')
    ap.add_argument('--compare', default='', help='비교할 이전 모델 (예: weights_v2.pt)')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=16, help='GPU 메모리 부족(out of memory)이면 8 로')
    ap.add_argument('--workers', type=int, default=4, help='Windows 에서 멈추면 0')
    ap.add_argument('--copies', type=int, default=3)
    ap.add_argument('--tint', type=float, default=0.4)
    ap.add_argument('--tint_exclude', default='yakult', help='색 입히기에서 뺄 클래스 (쉼표). 빈 값이면 전부')
    ap.add_argument('--name', default='v3')
    ap.add_argument('--lr0', type=float, default=0.0002,
                    help='v1 에서 이어 학습할 땐 낮게 (기본 자동 0.0007 + warmup 이면 1 epoch 에 성능이 흔들려 1 epoch 째가 best 로 뽑힘)')
    ap.add_argument('--warmup', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--skip_prep', action='store_true', help='이미 <data>_v3 를 만들었으면 준비 단계 건너뜀')
    ap.add_argument('--out_suffix', default='_v3', help='작업 폴더 이름 끝 (다른 증강 설정을 따로 두려면 바꾸기, 예: _v3y)')
    a = ap.parse_args()

    src = os.path.abspath(a.data.rstrip('/\\'))
    dst = src + a.out_suffix
    py = sys.executable
    if not a.skip_prep:
        if os.path.exists(dst):
            raise FileExistsError(f"Choose a new --out_suffix or inspect and reuse with --skip_prep: {dst}")
        print(f'복사: {src} → {dst}')
        shutil.copytree(src, dst)
        run([py, os.path.join(HERE, 'recolor_objects.py'), '--data', dst, '--copies', str(a.copies), '--tint', str(a.tint),
             '--tint_exclude', a.tint_exclude])
        run([py, os.path.join(HERE, 'recolor_objects.py'), '--data', dst, '--split', 'valid', '--to', 'valid_rc',
             '--copies', '1', '--p', '1', '--tint', '0.5', '--tint_exclude', a.tint_exclude])
    names = load_names(dst)
    yaml_p = os.path.join(dst, 'data_v3.yaml')
    with open(yaml_p, 'w', encoding='utf-8') as f:
        f.write(f"path: {dst.replace(os.sep, '/')}\n")
        f.write('train: train/images\n')
        f.write('val:\n  - valid/images\n  - valid_rc/images\n')
        if os.path.isdir(os.path.join(dst, 'test', 'images')):
            f.write('test: test/images\n')
        f.write(f'nc: {len(names)}\n')
        f.write('names: [' + ', '.join(f"'{n}'" for n in names) + ']\n')
    print('data_v3.yaml:\n' + open(yaml_p, encoding='utf-8').read())

    from ultralytics import YOLO
    import torch
    print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '없음 (CPU 로 학습 — 매우 느림)')
    model = YOLO(a.start)
    model.train(data=yaml_p, epochs=a.epochs, patience=a.epochs, imgsz=640, batch=a.batch, workers=a.workers,
                device=0 if torch.cuda.is_available() else 'cpu', optimizer='AdamW', lr0=a.lr0, lrf=0.1,
                warmup_epochs=a.warmup, seed=a.seed, deterministic=False,
                hsv_h=0.0, hsv_s=0.2, hsv_v=0.4, flipud=0.5, fliplr=0.5, degrees=10, scale=0.6,
                copy_paste=0.3, mosaic=1.0, close_mosaic=10, name=a.name, exist_ok=True, plots=True)
    best = os.path.join(str(model.trainer.save_dir), 'weights', 'best.pt')
    last = os.path.join(str(model.trainer.save_dir), 'weights', 'last.pt')
    print('\n완료:', best)

    for tag, w in [('v3 best', best), ('v3 last', last)] + ([('비교', a.compare)] if a.compare else []):
        if w and os.path.exists(w):
            print(f'\n===== {tag}: {w}')
            for sp in ('test', 'valid'):     # test = 학습·검증에 안 쓴 녹화 → 이 표로 고르세요
                if os.path.isdir(os.path.join(dst, sp, 'images')):
                    print(f'--- {sp}')
                    run([py, os.path.join(HERE, 'eval_by_class.py'), '--model', w, '--data', dst, '--split', sp,
                         '--tint_exclude', a.tint_exclude])


if __name__ == '__main__':
    main()
