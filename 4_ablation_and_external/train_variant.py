"""Resumable stage-2 fine-tuning of one variant (the recipe of 1_training/08_geometry_consistent_finetune.ipynb).

    python train_variant.py --variant full --epochs 15

Outputs go to artifacts/training/<variant>/ : latest.pth (resume point and final EMA weights), history.csv (losses and seconds per epoch),
config.json, done.json (total training time). If the run is interrupted, start the same command again: it resumes from latest.pth.
"""
import argparse
import copy
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import rgc_data as D
import rgc_losses as L
import rgc_model as M
from variants import DEFAULT_EPOCHS, VARIANTS

SOURCE_RUN = D.V2_ARTIFACTS / 'training' / 'offset_scale_v2'
OUT_ROOT = D.HERE / 'artifacts' / 'training'
PHYSICAL_BATCH_SIZE, EFFECTIVE_BATCH_SIZE = 2, 16
ACCUM_STEPS = EFFECTIVE_BATCH_SIZE // PHYSICAL_BATCH_SIZE
BACKBONE_LR, HEAD_LR, WEIGHT_DECAY, WARMUP_EPOCHS, GRAD_CLIP, EMA_DECAY = 1e-5, 5e-5, 1e-4, 3, 1., .999


def checkpoint_epoch(path):
    m = re.search(r'epoch_(\d+)', path.name)
    return int(m.group(1)) if m else -1


def train(variant, epochs=DEFAULT_EPOCHS, workers=2, steps_per_epoch=D.STEPS_PER_EPOCH, out_root=OUT_ROOT, smoke=False, seed=D.SEED):
    assert variant in VARIANTS, f'unknown variant {variant}; choose from {list(VARIANTS)}'
    loss_cfg = VARIANTS[variant]['loss']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run_dir = Path(out_root) / variant
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = run_dir / 'latest.pth'

    train_manifest, _ = D.load_structured1_split()
    train_ds = D.FullImageNormalizedWindowDataset(train_manifest, steps_per_epoch, True, seed)
    loader = DataLoader(train_ds, batch_size=PHYSICAL_BATCH_SIZE, shuffle=False, num_workers=workers, pin_memory=device.type == 'cuda')

    torch.manual_seed(seed)
    model = M.FourHeadOffsetScaleModel().to(device)
    start_epoch, history, resume = 0, [], None
    for candidate in (latest, latest.with_name('latest.prev.pth')):      # the previous good checkpoint is the fallback after a power cut
        if candidate.exists():
            try:
                resume = torch.load(candidate, map_location=device, weights_only=False)
                break
            except Exception as error:
                print('!! cannot read', candidate.name, '(', error, ')', flush=True)
    if resume is not None:
        assert resume.get('variant') == variant and int(resume.get('epochs', epochs)) == int(epochs), \
            'latest.pth belongs to another variant or another number of epochs; use a new --out_root or delete the folder'
        model.load_state_dict(resume['model_state_dict'])
        start_epoch, history = int(resume['epoch']), resume.get('history', [])
        print('Resuming', variant, 'after epoch', start_epoch)
    else:
        sources = sorted(SOURCE_RUN.glob('checkpoint_epoch_*.pth'), key=checkpoint_epoch)
        assert sources, f'no stage-1 checkpoint in {SOURCE_RUN}'
        payload = torch.load(sources[-1], map_location=device, weights_only=False)
        model.load_state_dict(payload['ema_state_dict'], strict=True)
        torch.manual_seed(seed)
        M.reset_module(model.centroid_head)          # same as notebook 08: the centroid target changed, so the head restarts
        print('Warm start from', sources[-1].name, '(EMA weights), centroid head reset')

    backbone = list(model.backbone.parameters())
    ids = {id(p) for p in backbone}
    heads = [p for p in model.parameters() if id(p) not in ids]
    optimizer = torch.optim.AdamW([{'params': backbone, 'lr': BACKBONE_LR}, {'params': heads, 'lr': HEAD_LR}], weight_decay=WEIGHT_DECAY)

    def lr_factor(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        return .5 * (1 + math.cos(math.pi * (epoch - WARMUP_EPOCHS) / max(1, epochs - WARMUP_EPOCHS)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    if resume is not None:
        ema_model.load_state_dict(resume['ema_state_dict'])
        optimizer.load_state_dict(resume['optimizer_state_dict'])
        scheduler.load_state_dict(resume['scheduler_state_dict'])
        scaler.load_state_dict(resume['scaler_state_dict'])

    @torch.no_grad()
    def update_ema():
        for a, b in zip(ema_model.parameters(), model.parameters()):
            a.mul_(EMA_DECAY).add_(b, alpha=1 - EMA_DECAY)
        for a, b in zip(ema_model.buffers(), model.buffers()):
            a.copy_(b)

    def move(batch):
        return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

    if not smoke:
        (run_dir / 'config.json').write_text(json.dumps({'variant': variant, 'epochs': epochs, 'loss': loss_cfg, 'steps_per_epoch': steps_per_epoch,
                                                         'source': str(SOURCE_RUN), 'note': VARIANTS[variant]['note']}, indent=2))
    total_start = time.time()
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = []
        for step, batch in enumerate(tqdm(loader, desc=f'{variant} epoch {epoch + 1}/{epochs}', mininterval=60)):
            batch = move(batch)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                pred = model(batch['image'])
                loss, stats = L.compute_loss(pred, batch, loss_cfg, model.max_offset)
                scaled = loss / ACCUM_STEPS
            scaler.scale(scaled).backward()
            if (step + 1) % ACCUM_STEPS == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                update_ema()
            running.append({k: float(v.detach()) for k, v in stats.items()})
        scheduler.step()
        row = {'epoch': epoch + 1, **{f'train_{k}': float(np.mean([z[k] for z in running])) for k in running[0]},
               'epoch_seconds': time.time() - epoch_start}
        history.append(row)
        print({k: round(v, 4) for k, v in row.items()}, flush=True)
        if smoke:
            continue
        pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
        import os
        tmp = latest.with_name('latest.pth.tmp')
        with open(tmp, 'wb') as handle:                         # written and forced to disk BEFORE it replaces the good file
            torch.save({'epoch': epoch + 1, 'variant': variant, 'epochs': epochs, 'model_state_dict': model.state_dict(),
                        'ema_state_dict': ema_model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(), 'scaler_state_dict': scaler.state_dict(), 'history': history,
                        'config': {'loss': loss_cfg}}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if latest.exists():
            latest.replace(latest.with_name('latest.prev.pth'))   # keep the previous epoch as a fallback
        tmp.replace(latest)
    if not smoke:
        seconds = float(sum(r['epoch_seconds'] for r in history))
        (run_dir / 'done.json').write_text(json.dumps({'variant': variant, 'epochs': epochs, 'training_seconds_all_epochs': seconds,
                                                       'training_hours_all_epochs': seconds / 3600,
                                                       'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, indent=2))
    print('Finished', variant, 'in %.1f min (this session)' % ((time.time() - total_start) / 60))
    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=list(VARIANTS))
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--steps_per_epoch', type=int, default=D.STEPS_PER_EPOCH)
    parser.add_argument('--out_root', default=str(OUT_ROOT))
    parser.add_argument('--smoke', action='store_true', help='timing probe: nothing is saved')
    parser.add_argument('--seed', type=int, default=D.SEED, help='window sampling and head initialisation; the default reproduces the runs of notebook 02')
    args = parser.parse_args()
    train(args.variant, args.epochs, args.workers, args.steps_per_epoch, args.out_root, args.smoke, args.seed)
