"""One-GPU pretrained ResNet-18 baseline with masked labels and resumable state."""
import argparse
import fcntl
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights

from engine.data import HERE, ROOT, NCLASS, Images, coverage, ids_sha256, manifest_rows, ordered_training_rows, seed_worker
from engine.metrics import masked_average_precision
from engine.models import build_resnet18, make_model, set_training_mode
from engine.objectives import masked_bce_loss, masked_bce_sum
from engine.optim import build_optimizer

class AllocationPause(RuntimeError):
    """An epoch is saved; continue in the next allocation."""


def check_allocation_time(epoch_seconds=600):
    deadline = os.environ.get('OI7_ALLOCATION_DEADLINE')
    if deadline and float(deadline) - time.time() < max(300, epoch_seconds * 1.5) + 120:
        raise AllocationPause('Saved epoch boundary; insufficient time for another complete epoch')


def evaluate(model, loader, device, names, prediction_path=None, class_ids=None, *, min_positive=10, min_negative=10):
    model.eval()
    loss_sum = observed = 0.0
    scores, labels, masks = [], [], []
    with torch.no_grad():
        for images, targets, mask in loader:
            images, targets, mask = images.to(device), targets.to(device), mask.to(device)
            logits = model(images)
            loss_sum += masked_bce_sum(logits, targets, mask).item()
            observed += mask.sum().item()
            scores.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(targets.cpu().numpy())
            masks.append(mask.cpu().numpy())
    scores, labels, masks = map(np.concatenate, (scores, labels, masks))
    if prediction_path is not None:
        image_ids = [row['id'] for row in loader.dataset.rows]
        assert len(image_ids) == len(scores), 'Prediction and image ID counts differ'
        temp = prediction_path.with_suffix('.tmp')
        with temp.open('wb') as file:
            np.savez_compressed(file, image_ids=np.asarray(image_ids),
                                class_ids=np.asarray(class_ids), scores=scores.astype(np.float32),
                                labels=labels.astype(np.uint8), masks=masks.astype(np.uint8))
        os.replace(temp, prediction_path)
    return {'loss': loss_sum / observed if observed else None, 'observed_labels': int(observed),
            **masked_average_precision(scores, labels, masks, names, min_positive=min_positive, min_negative=min_negative)}


def read_config(path):
    config = yaml.safe_load(Path(path).read_text())
    assert config['model'] == 'resnet18' and config['pretrained'] is True
    assert config['weights'] == 'IMAGENET1K_V1' and config['num_classes'] == NCLASS
    assert config['data']['sampling'] == 'stable_blake2b_prefix'
    assert config['training']['mode'] in ('linear_probe', 'partial_layer4', 'full_finetune')
    assert config['evaluation']['metric'] == 'masked_map'
    if 'seed' in config['training']:
        assert isinstance(config['training']['seed'], int) and config['training']['seed'] >= 0
    for key in ('train_manifest', 'val_manifest'):
        assert (HERE / config['data'][key]).is_file()
    return config


def validate_resume_config(saved, requested):
    """Permit an identical config or a strict increase of training.epochs only."""
    if saved == requested:
        return False
    old_epochs = saved['training']['epochs']
    new_epochs = requested['training']['epochs']
    expected = {**saved, 'training': {**saved['training'], 'epochs': new_epochs}}
    if (type(old_epochs) is not int or type(new_epochs) is not int or
            new_epochs <= old_epochs or requested != expected):
        raise ValueError('Resume permits only an increase of training.epochs; all other configuration must match')
    return True


def configured_training(config_path, resume):
    config = read_config(config_path)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one GPU is required'
    preflight_name = ('phase5_partial_layer4_cpu_preflight.json'
                      if config['training']['mode'] == 'partial_layer4'
                      else 'phase5_cpu_preflight.json')
    preflight_path = HERE / config.get('preflight_report', f'reports/{preflight_name}')
    preflight = json.loads(preflight_path.read_text())
    assert preflight['passed'], 'CPU preflight must pass'
    train_path = HERE / config['data']['train_manifest']
    val_path = HERE / config['data']['val_manifest']
    ordered = ordered_training_rows(manifest_rows(train_path), config['data']['seed'])
    selected = ordered[:config['data']['subset_size']]
    selection = json.loads((HERE / 'manifests/selection.json').read_text())
    names = [entry['name'] for entry in selection['classes']]
    run_dir = HERE / config['output_dir']
    run_dir.mkdir(parents=True, exist_ok=True)
    run_lock = (run_dir / '.training.lock').open('a')
    try:
        fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f'Another process is already training in {run_dir}') from error
    resolved = {**config, 'train_ids_sha256': ids_sha256(selected),
                'train_manifest_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
                'validation_manifest_sha256': hashlib.sha256(val_path.read_bytes()).hexdigest()}
    overlay_path = None
    if config['data'].get('mask_overlay'):
        overlay_path = HERE / config['data']['mask_overlay']
        resolved['mask_overlay_sha256'] = hashlib.sha256(overlay_path.read_bytes()).hexdigest()
        with np.load(overlay_path, allow_pickle=False) as overlay:
            assert int(overlay['mask_seed']) == config['data']['mask_seed']
    expected = preflight['configs'][config['experiment']]
    check_keys = ['train_ids_sha256', 'train_manifest_sha256', 'validation_manifest_sha256']
    if overlay_path is not None:
        check_keys.append('mask_overlay_sha256')
    for key in check_keys:
        assert resolved[key] == expected[key], f'{key} changed after CPU preflight'
    config_file = run_dir / 'resolved_config.json'
    previous_config = None
    if config_file.exists():
        previous_config = json.loads(config_file.read_text())
        if resume:
            validate_resume_config(previous_config, resolved)
        else:
            assert previous_config == resolved, 'Existing run has different configuration'
    else:
        config_file.write_text(json.dumps(resolved, indent=2) + '\n')
    seed = config['training'].get('seed', config['data']['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    generator = torch.Generator().manual_seed(seed)
    training = config['training']
    common = {'batch_size': training['batch_size'], 'num_workers': training['workers'],
              'pin_memory': True, 'worker_init_fn': seed_worker}
    train_loader = DataLoader(Images(train_path, True, rows=selected, mask_overlay=overlay_path), shuffle=True,
                              generator=generator, **common)
    effective_masks = train_loader.dataset.mask_override
    if effective_masks is None:
        effective_masks = np.asarray([r['mask'] for r in selected])
    observed_training_labels = int(effective_masks.sum())
    if 'expected_observed_labels' in config['data']:
        assert observed_training_labels == config['data']['expected_observed_labels']
    val_loader = DataLoader(Images(val_path, False), shuffle=False, **common)
    device = torch.device('cuda:0')
    model = make_model(config).to(device)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_memory = torch.cuda.get_device_properties(0).total_memory
    print(json.dumps({'experiment': config['experiment'], 'gpu_name': gpu_name,
                      'gpu_total_memory_bytes': gpu_total_memory,
                      'mask_seed': config['data'].get('mask_seed'),
                      'observed_training_labels': observed_training_labels,
                      'slurm_job_id': os.environ.get('SLURM_JOB_ID')}), flush=True)
    optimizer = build_optimizer(model, training)
    start_epoch, best_map = 0, -1.0
    optimizer_steps_total = 0
    elapsed_before_resume = 0.0
    checkpoint = run_dir / 'last.pt'
    if resume:
        # RNG byte tensors must remain on CPU. Model/optimizer loaders copy
        # parameter state to the model device as appropriate.
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        validate_resume_config(state['config'], resolved)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        optimizer_steps_total = int(state.get('optimizer_steps_total', max(
            (int(s.get('step', 0)) for s in optimizer.state.values()), default=0)))
        generator.set_state(state['generator'].cpu())
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        start_epoch, best_map = state['epoch'] + 1, state['best_map']
        elapsed_before_resume = float(state.get('record', {}).get('elapsed_seconds', 0.0))
        if previous_config is not None and previous_config != resolved:
            archived = run_dir / f"resolved_config_epochs_{previous_config['training']['epochs']:03d}.json"
            if archived.exists():
                assert json.loads(archived.read_text()) == previous_config
            else:
                archived.write_text(json.dumps(previous_config, indent=2) + '\n')
            temp_config = run_dir / 'resolved_config.tmp'
            temp_config.write_text(json.dumps(resolved, indent=2) + '\n')
            os.replace(temp_config, config_file)
        print(json.dumps({'resumed': True, 'checkpoint_epoch': start_epoch,
                          'optimizer_steps_total': optimizer_steps_total,
                          'target_epochs': training['epochs'],
                          'optimizer_learning_rates': [g['lr'] for g in optimizer.param_groups]}), flush=True)
        metrics_file = run_dir / 'metrics.jsonl'
        previous = ([json.loads(line) for line in metrics_file.read_text().splitlines()]
                    if metrics_file.exists() else [])
        previous = {item['epoch']: item for item in previous if item['epoch'] <= start_epoch}
        if 'record' in state:
            previous[state['record']['epoch']] = state['record']
        temp_metrics = run_dir / 'metrics.tmp'
        temp_metrics.write_text(''.join(json.dumps(previous[key]) + '\n' for key in sorted(previous)))
        os.replace(temp_metrics, metrics_file)
    start = time.monotonic()
    for epoch in range(start_epoch, training['epochs']):
        prior_record = state.get('record') if 'state' in locals() else None
        check_allocation_time(prior_record['train_seconds'] + prior_record['validation_seconds']
                              if prior_record else (600 if len(selected) >= 50000 else 300))
        set_training_mode(model, training['mode'])
        torch.cuda.reset_peak_memory_stats()
        epoch_start = time.monotonic()
        loss_sum = observed = 0.0
        optimizer_steps = skipped_all_unknown_batches = 0
        for images, targets, mask in train_loader:
            images, targets, mask = images.to(device), targets.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            count = mask.sum()
            if count.item() == 0:
                skipped_all_unknown_batches += 1
                continue
            loss = masked_bce_loss(logits, targets, mask)
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            optimizer_steps_total += 1
            loss_sum += loss.detach().item() * count.item()
            observed += count.item()
        torch.cuda.synchronize()
        if 'expected_optimizer_steps_per_epoch' in training:
            assert optimizer_steps == training['expected_optimizer_steps_per_epoch'], (
                f'Optimizer-step mismatch: {optimizer_steps}; skipped {skipped_all_unknown_batches} batches')
        train_seconds = time.monotonic() - epoch_start
        prediction_path = run_dir / f'validation_predictions_epoch_{epoch + 1:03d}.npz'
        val_start = time.monotonic()
        val = evaluate(model, val_loader, device, names, prediction_path=prediction_path,
                       class_ids=[item['id'] for item in selection['classes']],
                       min_positive=config['evaluation'].get('min_positive', 10),
                       min_negative=config['evaluation'].get('min_negative', 10))
        torch.cuda.synchronize()
        validation_seconds = time.monotonic() - val_start
        elapsed = elapsed_before_resume + time.monotonic() - start
        current_map = val['masked_map'] if val['masked_map'] is not None else -1.0
        improved = current_map > best_map
        best_map = max(best_map, current_map)
        record = {'epoch': epoch + 1, 'train_loss': loss_sum / observed if observed else None,
                  'optimizer_steps': optimizer_steps, 'optimizer_steps_total': optimizer_steps_total,
                  'skipped_all_unknown_batches': skipped_all_unknown_batches,
                  'validation': val, 'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                  'train_seconds': train_seconds, 'train_images_per_second': len(selected) / train_seconds,
                  'validation_seconds': validation_seconds,
                  'elapsed_seconds': elapsed, 'gpu_hours': elapsed / 3600,
                  'gpu_name': gpu_name, 'gpu_total_memory_bytes': gpu_total_memory,
                  'train_images': len(selected), 'validation_images': len(val_loader.dataset),
                  'validation_predictions': str(prediction_path)}
        state = {'epoch': epoch, 'best_map': best_map, 'config': resolved,
                 'optimizer_steps_total': optimizer_steps_total,
                 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'generator': generator.get_state(), 'python_rng': random.getstate(),
                 'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state(), 'record': record}
        temp = run_dir / 'last.tmp'
        torch.save(state, temp)
        os.replace(temp, checkpoint)
        if improved:
            temp_best = run_dir / 'best.tmp'
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'config': resolved}, temp_best)
            os.replace(temp_best, run_dir / 'best.pt')
        metrics_file = run_dir / 'metrics.jsonl'
        existing = ([json.loads(line) for line in metrics_file.read_text().splitlines()]
                    if metrics_file.exists() else [])
        records = {item['epoch']: item for item in existing}
        records[record['epoch']] = record
        temp_metrics = run_dir / 'metrics.tmp'
        temp_metrics.write_text(''.join(json.dumps(records[key]) + '\n' for key in sorted(records)))
        os.replace(temp_metrics, metrics_file)
        print(json.dumps({'experiment': config['experiment'], 'epoch': epoch + 1,
                          'train_loss': record['train_loss'], 'validation_loss': val['loss'],
                          'optimizer_steps': optimizer_steps, 'optimizer_steps_total': optimizer_steps_total,
                          'masked_map': val['masked_map'], 'gpu_hours': record['gpu_hours']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    configured_training(args.config, args.resume)
