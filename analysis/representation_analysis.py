"""Read-only checkpoint analysis. No training, test access or downloads.

Stages: prepare (metadata/checkpoint audit), smoke (CPU only), extract, compare.
Primary extraction refuses unavailable first-three-epoch checkpoints. Smoke may
use explicitly labelled diagnostic checkpoints, never substitutes them silently.
"""
import argparse
from scipy.stats import spearmanr
import csv
import hashlib
import inspect
import itertools
import json
import os
import resource
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from engine.models import build_resnet18
import torchvision.models.resnet as resnet_source

from engine.train import HERE, ROOT, Images, make_model, set_training_mode, ids_sha256

LAYERS = ('layer1', 'layer2', 'layer3', 'layer4', 'avgpool')
DIMS = (64, 128, 256, 512, 512)
STAGES = ('conv1', 'bn1', 'relu', 'maxpool', *LAYERS[:-1], 'avgpool', 'fc')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    os.replace(tmp, path)


def csv_rows(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    return [json.loads(x) for x in Path(path).open()]


def load_weights(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def baseline(config):
    # Read cached official ImageNet weights directly: never attempt a download.
    model = build_resnet18()
    model.load_state_dict(load_weights(Path(config['pretrained_weights']).expanduser()), strict=True)
    return model.eval()


def model_for_checkpoint(path):
    state = load_weights(path)
    model = build_resnet18(num_classes=18)
    model.load_state_dict(state['model'], strict=True)
    return model.eval(), state


def validation_audit(config):
    path = HERE/config['validation_manifest']
    rows = read_rows(path)
    ids = [r['id'] for r in rows]
    assert len(ids) == len(set(ids)) == 41620
    assert all(r['split'] == 'validation' for r in rows)
    classes = json.loads((HERE/'manifests/selection.json').read_text())['classes']
    values = np.asarray([r['values'] for r in rows], dtype=np.uint8)
    masks = np.asarray([r['mask'] for r in rows], dtype=np.uint8)
    assert values.shape == masks.shape == (41620, 18)
    assert np.isin(values, [0, 1]).all() and np.isin(masks, [0, 1]).all()
    db = sqlite3.connect(f"file:{HERE/config['validation_database']}?mode=ro", uri=True)
    try:
        assert db.execute('SELECT class_id,name FROM classes ORDER BY position').fetchall() == [(c['id'], c['name']) for c in classes]
        assert {r[0] for r in db.execute("SELECT id FROM images WHERE split='validation'")} == set(ids)
        # Reuse the existing project's SQL query without changing its DB/files.
        blocks = (HERE/'classwise_performance.sql').read_text().split('-- QUERY: ')[1:]
        query = dict(block.split('\n', 1) for block in blocks)['validation_support']
        sql_support = db.execute(query, {'image_count': len(rows)}).fetchall()
        counts = []
        for j, c in enumerate(classes):
            positive = int((values[:, j]*masks[:, j]).sum())
            negative = int(((1-values[:, j])*masks[:, j]).sum())
            assert (positive, negative) == tuple(sql_support[j][2:4])
            counts.append({'class_id': c['id'], 'class_name': c['name'], 'positive': positive,
                'negative': negative, 'unknown': len(rows)-positive-negative,
                'support_status': 'supported' if min(positive, negative) >= config['minimum_class_support'] else 'insufficient_support'})
        # Exact row-level equality, including unknown masks, with the read-only DB.
        index = {image_id: i for i, image_id in enumerate(ids)}
        class_index = {c['id']: j for j, c in enumerate(classes)}
        db_values = np.zeros_like(values)
        db_masks = np.zeros_like(masks)
        for image_id, class_id, value in db.execute("SELECT id,class_id,value FROM labels WHERE split='validation'"):
            i, j = index[image_id], class_index[class_id]
            db_values[i, j], db_masks[i, j] = value, 1
        assert np.array_equal(masks, db_masks)
        assert np.array_equal(values*masks, db_values*db_masks)
    finally:
        db.close()
    return rows, classes, counts


def checkpoint_audit(config):
    models = {}
    for name, directory in config['models'].items():
        folder = HERE/directory
        metrics = [r for r in read_rows(folder/'metrics.jsonl') if 1 <= r['epoch'] <= config['comparison_epochs']]
        assert [r['epoch'] for r in metrics] == [1, 2, 3]
        best = max(metrics, key=lambda r: r['validation']['masked_map'])
        desired = best['epoch']
        candidates = []
        for path in sorted(folder.rglob('*.pt')):
            state = load_weights(path)
            cfg = state.get('config', {})
            epoch = int(state.get('epoch', -1))+1
            candidates.append({'path': str(path.resolve()), 'epoch': epoch,
                'seed': cfg.get('training', {}).get('seed', cfg.get('data', {}).get('seed')),
                'mode': cfg.get('training', {}).get('mode')})
        eligible = [c for c in candidates if c['epoch'] == desired and c['seed'] == config['training_seed']]
        diagnostic = next(c for c in candidates if Path(c['path']).name == 'best.pt')
        models[name] = {'requested_epoch': desired, 'selection_map': best['validation']['masked_map'],
            'available_checkpoints': candidates, 'checkpoint': eligible[0]['path'] if eligible else None,
            'status': 'ready' if eligible else 'missing_requested_epoch_weights',
            'diagnostic_checkpoint': diagnostic['path'], 'diagnostic_epoch': diagnostic['epoch']}
    return models


def structure_report(config):
    model = baseline(config)
    model.fc = torch.nn.Linear(512, 18)
    shapes = {}
    handles = []
    for name in STAGES:
        def hook(_module, inputs, output, name=name):
            shapes[name] = {'input': list(inputs[0].shape), 'output': list(output.shape)}
        handles.append(getattr(model, name).register_forward_hook(hook))
    with torch.inference_mode():
        model(torch.zeros(1, 3, 224, 224))
    for h in handles:
        h.remove()
    result = []
    for name in STAGES:
        module = getattr(model, name)
        total = sum(p.numel() for p in module.parameters())
        result.append({'stage': name, **shapes[name], 'total_parameters': total,
            'linear_probe_trainable': total if name == 'fc' else 0,
            'partial_layer4_trainable': total if name in ('layer4', 'fc') else 0,
            'full_finetune_trainable': total})
    sources = {}
    for function in (make_model, set_training_mode, resnet_source.ResNet._forward_impl,
                     resnet_source.BasicBlock.forward):
        sources[function.__qualname__] = {'file': inspect.getsourcefile(function),
            'line': inspect.getsourcelines(function)[1], 'source': inspect.getsource(function)}
    actual_modes = {}
    for mode in ('linear_probe', 'partial_layer4', 'full_finetune'):
        candidate = make_model({'training': {'mode': mode, 'seed': 42}, 'data': {'seed': 42}})
        set_training_mode(candidate, mode)
        actual_modes[mode] = {'trainable_parameters': sum(p.numel() for p in candidate.parameters() if p.requires_grad),
            'trainable_parameter_names': [n for n, p in candidate.named_parameters() if p.requires_grad],
            'batchnorm_training_flags': {n: m.training for n, m in candidate.named_modules() if isinstance(m, torch.nn.BatchNorm2d)}}
        field = {'linear_probe': 'linear_probe_trainable', 'partial_layer4': 'partial_layer4_trainable',
                 'full_finetune': 'full_finetune_trainable'}[mode]
        for row in result:
            assert sum(p.numel() for p in getattr(candidate, row['stage']).parameters() if p.requires_grad) == row[field]
    return {'stages': result, 'sources': sources, 'actual_modes': actual_modes,
        'total_18class_parameters': sum(p.numel() for p in model.parameters()),
        'pretrained_1000class_head_parameters': 512*1000+1000,
        'buffers_are_not_parameters': 'BN running_mean/running_var/num_batches_tracked reported separately.'}


class PooledFeatures:
    """Hooks observe the actual torchvision forward; never replace its classifier."""
    def __init__(self, model):
        self.cache = {}
        self.handles = []
        for name in LAYERS:
            def hook(_module, _inputs, output, name=name):
                self.cache[name] = output.mean((2, 3)).detach()
            self.handles.append(getattr(model, name).register_forward_hook(hook))

    def close(self):
        for h in self.handles:
            h.remove()


def extract_model(model, rows, output, device, batch_size):
    output.mkdir(parents=True, exist_ok=False)
    arrays = {name: np.lib.format.open_memmap(output/f'{name}.npy', mode='w+',
        dtype=np.float32, shape=(len(rows), dim)) for name, dim in zip(LAYERS, DIMS)}
    model.to(device).eval()
    data = Images(HERE/'manifests/official_validation.jsonl', False, rows=rows)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=6 if device.type == "cuda" else 0)
    observer = PooledFeatures(model)
    offset = 0
    start = time.monotonic()
    try:
        with torch.inference_mode():
            for images, labels, masks in loader:
                assert labels.shape == masks.shape == (len(images), 18)
                logits = model(images.to(device))
                assert torch.isfinite(logits).all()
                for name, dim in zip(LAYERS, DIMS):
                    features = observer.cache[name].cpu().numpy()
                    assert features.shape == (len(images), dim) and np.isfinite(features).all()
                    arrays[name][offset:offset+len(images)] = features
                offset += len(images)
        assert offset == len(rows)
        assert np.allclose(arrays['layer4'], arrays['avgpool'], rtol=1e-6, atol=1e-6)
        for a in arrays.values():
            a.flush()
    finally:
        observer.close()
    return {'images': offset, 'elapsed_seconds': time.monotonic()-start,
        'model_parameters_trainable_during_extraction': False,
        'images_per_second': offset/(time.monotonic()-start),
        'device': str(device), 'layer4_GAP_equals_avgpool': True}


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.all(norms > 1e-12), 'Zero-norm feature: cosine distance undefined; investigate before analysis'
    return x/np.maximum(norms, 1e-12)


def linear_cka(x, y):
    """Biased, feature-space linear CKA; never materializes an N-by-N Gram matrix."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    x = x-x.mean(0)
    y = y-y.mean(0)
    cross = np.linalg.norm(x.T@y, 'fro')**2
    denominator = np.linalg.norm(x.T@x, 'fro')*np.linalg.norm(y.T@y, 'fro')
    return float(np.clip(cross/denominator, 0, 1)) if denominator > 1e-12 else None


def class_distances(x, values, masks, classes, minimum):
    """Exact mean cosine distances via sums, including overlap-aware class pairs."""
    u = normalized(x)
    positive = (values == 1) & (masks == 1)
    negative = (values == 0) & (masks == 1)
    rows = []
    def within(v):
        n = len(v)
        if n < 2:
            return None
        return float(np.clip(1-(np.square(v.sum(0)).sum()-np.square(v).sum())/(n*(n-1)), 0, 2))
    for j, c in enumerate(classes):
        p, n = u[positive[:, j]], u[negative[:, j]]
        enough = min(len(p), len(n)) >= minimum
        rows.append({'class_id': c['id'], 'class_name': c['name'],
            'positive': len(p), 'negative': len(n), 'unknown': len(u)-len(p)-len(n),
            'positive_intra_cosine_distance': within(p) if len(p) >= minimum else None,
            'negative_intra_cosine_distance': within(n) if len(n) >= minimum else None,
            'positive_negative_cosine_distance': float(np.clip(1-p.mean(0)@n.mean(0), 0, 2)) if enough else None,
            'status': 'supported' if enough else 'insufficient_verified_positive_or_negative'})
    between = []
    for j, k in itertools.combinations(range(len(classes)), 2):
        a, b = positive[:, j], positive[:, k]
        overlap = int((a & b).sum())
        pairs = int(a.sum())*int(b.sum())-overlap
        enough = min(int(a.sum()), int(b.sum())) >= minimum and pairs > 0
        numerator = u[a].sum(0)@u[b].sum(0)-np.square(u[a & b]).sum()
        between.append({'class_a': classes[j]['name'], 'class_b': classes[k]['name'],
            'positive_a': int(a.sum()), 'positive_b': int(b.sum()),
            'shared_positive_images': overlap, 'cross_image_pairs': pairs,
            'mean_cosine_distance': float(np.clip(1-numerator/pairs, 0, 2)) if enough else None,
            'status': 'supported' if enough else 'insufficient_positive_support'})
    return rows, between


def prepare(config, out):
    rows, classes, support = validation_audit(config)
    models = checkpoint_audit(config)
    blockers = [name for name, item in models.items() if item['status'] != 'ready']
    count = len(rows)
    estimates = {'validation_images': count, 'models': 5,
        'pooled_all_layers_float32_bytes': count*sum(DIMS)*4*5,
        'avgpool_only_float32_bytes': count*512*4*5,
        'unpooled_maps_float32_bytes': count*(64*56*56+128*28*28+256*14*14+512*7*7+512)*4*5,
        'recommended_host_memory_GiB': 8, 'proposed_gpu_batch_size': 32,
        'gpu_memory_planning_GiB': '2-4 estimate; measure in inference job, not measured on CPU.',
        'feature_storage_budget_GB': 2, 'cpu_compare_cka_rows': config['cka_sample_size']}
    report = {'primary_protocol_ready': not blockers, 'blockers': blockers, 'models': models,
        'validation_manifest_sha256': sha(HERE/config['validation_manifest']),
        'validation_ids_sha256': ids_sha256(rows), 'support': support,
        'estimates': estimates, 'structure': structure_report(config),
        'sql_audit': 'Read-only existing validation DB; exact row-level observed labels and masks agree.',
        'unknown_policy': 'Unknown labels excluded from every class grouping and distance statistic.',
        'cka': 'Fixed image-ID hash subset, biased centered linear CKA in feature space.',
        'pca': 'One common PCA basis fitted to pretrained avgpool features; no class-specific fitting.'}
    save_json(out/'preparation.json', report)
    csv_rows(out/'validation_support.csv', support)
    return report


def run_extraction(config, out, report, smoke, device, batch_size):
    rows, classes, _ = validation_audit(config)
    assert sha(HERE/config['validation_manifest']) == report['validation_manifest_sha256']
    assert ids_sha256(rows) == report['validation_ids_sha256']
    if not smoke:
        assert report['primary_protocol_ready'], f"Missing requested checkpoint weights: {report['blockers']}"
    if smoke:
        rows = sorted(rows, key=lambda r: hashlib.sha256(f"{config['analysis_seed']}:{r['id']}".encode()).digest())[:config['cpu_smoke_images']]
        assert device == 'cpu'
    extraction = out/('cpu_smoke' if smoke else 'features')
    assert not extraction.exists(), 'Use a new analysis output directory; never overwrite features'
    extraction.mkdir(parents=True)
    metadata = {'scope': 'CPU plumbing diagnostic; not a full validation scientific result' if smoke else 'full_validation_primary',
        'ids': [r['id'] for r in rows], 'class_ids': [c['id'] for c in classes],
        'values': [r['values'] for r in rows], 'masks': [r['mask'] for r in rows], 'models': {},
        'preprocessing': str(Images(HERE/config['validation_manifest'], False, rows=rows).transform)}
    weights = baseline(config).state_dict()
    invariance = {}
    for name in ('pretrained', *config['models']):
        if name == 'pretrained':
            model = baseline(config)
            checkpoint = Path(config['pretrained_weights']).expanduser()
            epoch = None
            role = 'ImageNet reference'
        else:
            info = report['models'][name]
            checkpoint = info['checkpoint'] or info['diagnostic_checkpoint']
            model, state = model_for_checkpoint(checkpoint)
            epoch = state['epoch']+1
            role = 'primary' if info['checkpoint'] else 'diagnostic_only_wrong_epoch'
            cfg = state['config']
            assert cfg['training'].get('seed', cfg['data']['seed']) == config['training_seed']
            assert cfg['validation_manifest_sha256'] == report['validation_manifest_sha256']
            # Actual parameters and BN buffers, not requires_grad flags loaded from a file.
            changed = {}
            params = dict(model.named_parameters())
            for stage in ('conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4'):
                keys = [k for k in weights if k.startswith(stage+'.')]
                changed[stage] = {'different_parameter_tensors': sum(not torch.equal(model.state_dict()[k], weights[k]) for k in keys if k in params),
                    'different_buffer_tensors': sum(not torch.equal(model.state_dict()[k], weights[k]) for k in keys if k not in params),
                    'max_abs_change': max(float((model.state_dict()[k]-weights[k]).abs().max()) for k in keys)}
            invariance[name] = changed
            if name == 'A':
                assert all(v['max_abs_change'] == 0 for v in changed.values()), 'A backbone or BN buffers changed'
            if name == 'D':
                assert all(v['max_abs_change'] == 0 for k, v in changed.items() if k != 'layer4'), 'D changed frozen backbone'
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        original_sha = sha(checkpoint)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        info = extract_model(model, rows, extraction/name, torch.device(device), batch_size)
        if device == 'cuda':
            torch.cuda.synchronize()
            info['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            info['gpu_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        assert sha(checkpoint) == original_sha, 'Checkpoint changed during analysis'
        metadata['models'][name] = {**info, 'checkpoint': checkpoint,
            'checkpoint_sha256': original_sha, 'epoch': epoch, 'role': role}
        print(json.dumps({'model': name, **metadata['models'][name]}), flush=True)
        del model
    # Equal model inputs and eval preprocessing are checked independently of hooks.
    data = Images(HERE/config['validation_manifest'], False, rows=rows)
    assert torch.equal(data[0][0], data[0][0])
    delta = {}
    for layer in LAYERS:
        a = np.load(extraction/'pretrained'/f'{layer}.npy', mmap_mode='r')
        b = np.load(extraction/'A'/f'{layer}.npy', mmap_mode='r')
        delta[layer] = float(np.max(np.abs(a-b)))
        assert np.allclose(a, b, atol=1e-6, rtol=1e-6)
    metadata['pretrained_A_feature_max_abs_difference'] = delta
    metadata['weight_and_BN_buffer_changes'] = invariance
    metadata['peak_process_RSS_KiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save_json(extraction/'metadata.json', metadata)
    print('Extraction verification PASS', flush=True)


def compare(config, extraction):
    metadata = json.loads((extraction/'metadata.json').read_text())
    classes = json.loads((HERE/'manifests/selection.json').read_text())['classes']
    assert metadata['class_ids'] == [c['id'] for c in classes]
    values, masks = np.asarray(metadata['values']), np.asarray(metadata['masks'])
    names = list(metadata['models'])
    subset = sorted(range(len(values)), key=lambda i: hashlib.sha256(f"{config['analysis_seed']}:{metadata['ids'][i]}".encode()).digest())[:config['cka_sample_size']]
    pairs, distances, between = [], [], []
    per_image_path = extraction/'same_image_cosine.csv'
    with per_image_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['layer', 'model_a', 'model_b', 'image_id', 'cosine_similarity'])
        writer.writeheader()
        for layer in LAYERS:
            arrays = {name: np.load(extraction/name/f'{layer}.npy', mmap_mode='r') for name in names}
            for name, x in arrays.items():
                a, b = class_distances(x, values, masks, classes, config['minimum_class_support'])
                distances += [{'model': name, 'layer': layer, **r} for r in a]
                between += [{'model': name, 'layer': layer, **r} for r in b]
            for a, b in itertools.combinations(names, 2):
                similarities = []
                for start in range(0, len(values), 2048):
                    x = normalized(arrays[a][start:start+2048])
                    y = normalized(arrays[b][start:start+2048])
                    sims = np.clip((x*y).sum(1), -1, 1)
                    similarities.extend(sims.tolist())
                    writer.writerows({'layer': layer, 'model_a': a, 'model_b': b,
                        'image_id': metadata['ids'][start+i], 'cosine_similarity': float(s)} for i, s in enumerate(sims))
                pairs.append({'layer': layer, 'model_a': a, 'model_b': b,
                    'images': len(values), 'cosine_mean': float(np.mean(similarities)),
                    'cosine_p05': float(np.quantile(similarities, .05)),
                    'linear_CKA': linear_cka(arrays[a][subset], arrays[b][subset]),
                    'cka_images': len(subset)})
    csv_rows(extraction/'layer_similarity.csv', pairs)
    csv_rows(extraction/'class_distances.csv', distances)
    csv_rows(extraction/'between_class_distances.csv', between)
    if metadata['scope'] == 'full_validation_primary':
        compare_ap(config, extraction, metadata, distances)
    make_pca(config, extraction, metadata, classes)
    save_json(extraction/'analysis_protocol.json', {'scope': metadata['scope'],
        'cka_ids': [metadata['ids'][i] for i in subset], 'cka_estimator': 'biased centered linear CKA',
        'class_support_minimum': config['minimum_class_support'],
        'intra_distance': 'Exact mean cosine distance over distinct pairs of verified positives or verified negatives.',
        'inter_distance': 'Verified positive-vs-negative within a class; also positive sets between classes, excluding identical-image pairs.',
        'multilabel_caveat': 'Class sets overlap; distances are descriptive, not exclusive category boundaries. Co-occurrence/background not controlled.',
        'zero_norm_policy': 'Fail explicitly on zero embeddings because cosine is undefined.',
        'pca': 'Common pretrained reference covariance basis; projections do not establish causes or classification quality.'})


def compare_ap(config, folder, metadata, distances):
    # Compare the geometric class separation with AP from the exact same checkpoint.
    geometry = {(r['model'], r['layer'], r['class_name']): r for r in distances}
    metrics = {}
    score_checks = []
    for model, run in config['models'].items():
        info = metadata['models'][model]
        records = read_rows(HERE/run/'metrics.jsonl')
        best = max((r for r in records if r['epoch'] <= config['comparison_epochs']),
                   key=lambda r: r['validation']['masked_map'])
        assert info['role'] == 'primary' and best['epoch'] == info['epoch']
        metrics[model] = {r['class']: r for r in best['validation']['per_class']}
        state = load_weights(info['checkpoint'])
        assert state['epoch'] + 1 == info['epoch']
        assert sha(info['checkpoint']) == info['checkpoint_sha256']
        head = state['model']
        embedding = np.load(folder/model/'avgpool.npy', mmap_mode='r')
        scores = 1/(1+np.exp(-(embedding @ head['fc.weight'].numpy().T + head['fc.bias'].numpy())))
        pred_path = HERE/run/f"validation_predictions_epoch_{info['epoch']:03d}.npz"
        with np.load(pred_path, allow_pickle=False) as pred:
            assert pred['image_ids'].tolist() == metadata['ids']
            assert pred['class_ids'].tolist() == metadata['class_ids']
            assert np.array_equal(pred['masks'], metadata['masks'])
            assert np.array_equal(pred['labels'], metadata['values'])
            diff = np.abs(scores-pred['scores'])
            score_checks.append(dict(model=model, epoch=info['epoch'],
                                     max_abs=float(diff.max()), mean_abs=float(diff.mean())))
            # Kernels and batch sizes may differ across GPU types.
            assert diff.mean() < 0.001 and diff.max() < 0.03, score_checks[-1]
    csv_rows(folder/'checkpoint_prediction_checks.csv', score_checks)
    def margin(row):
        return row['positive_negative_cosine_distance'] - 0.5*(
            row['positive_intra_cosine_distance'] + row['negative_intra_cosine_distance'])
    changes, correlations = [], []
    for a, b in itertools.combinations(metrics, 2):
        for layer in LAYERS:
            rows = []
            for name in metrics[a]:
                left, right = [geometry[m, layer, name] for m in (a, b)]
                if any(r['status'] != 'supported' for r in (left, right)):
                    continue
                for m, g in ((a, left), (b, right)):
                    assert all(g[k] == metrics[m][name][k] for k in ('positive','negative','unknown'))
                ap_a, ap_b = [metrics[m][name]['average_precision'] for m in (a,b)]
                rows.append(dict(model_a=a, model_b=b, layer=layer, class_name=name,
                    positive=left['positive'], negative=left['negative'], unknown=left['unknown'],
                    ap_a=ap_a, ap_b=ap_b, delta_ap_pp=100*(ap_b-ap_a),
                    margin_a=margin(left), margin_b=margin(right),
                    delta_margin=margin(right)-margin(left)))
            changes.extend(rows)
            x = [r['delta_margin'] for r in rows]
            y = [r['delta_ap_pp'] for r in rows]
            rho = float(spearmanr(x, y).statistic) if len(set(x))>1 and len(set(y))>1 else None
            correlations.append(dict(model_a=a, model_b=b, layer=layer, classes=len(rows),
                                     spearman_rho=rho))
    csv_rows(folder/'ap_separation_changes.csv', changes)
    csv_rows(folder/'ap_separation_correlations.csv', correlations)


def make_pca(config, extraction, metadata, classes):
    from PIL import Image, ImageDraw
    arrays = {name: np.load(extraction/name/'avgpool.npy', mmap_mode='r') for name in metadata['models']}
    reference = np.asarray(arrays['pretrained'], dtype=np.float64)
    mean = reference.mean(0)
    centered = reference-mean
    covariance = centered.T@centered/max(len(reference)-1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    basis = eigenvectors[:, -2:][:, ::-1]
    projections = {name: np.asarray((x-mean)@basis, dtype=np.float32) for name, x in arrays.items()}
    np.savez(extraction/'pca_projection.npz', **projections, basis=basis, mean=mean,
             pretrained_explained_variance_ratio=eigenvalues[-2:][::-1]/max(eigenvalues.sum(), 1e-12))
    plot_ids = sorted(range(len(reference)), key=lambda i: hashlib.sha256(metadata['ids'][i].encode()).digest())[:config['plot_sample_size']]
    labels, masks = np.asarray(metadata['values']), np.asarray(metadata['masks'])
    coords = np.concatenate(list(projections.values()))
    limits = np.stack([coords.min(0)-1, coords.max(0)+1])
    plots = extraction/'pca'; plots.mkdir(exist_ok=True)
    for j, c in enumerate(classes):
        fig = Image.new('RGB', (1110, 640), 'white')
        draw = ImageDraw.Draw(fig)
        draw.text((18, 8), f"{c['name']} | common pretrained PCA | {metadata['scope']}", fill='black')
        for panel, (name, points) in enumerate(projections.items()):
            left, top = 22+365*(panel%3), 62+281*(panel//3)
            draw.rectangle((left, top, left+320, top+222), outline='gray')
            scaled = (points-limits[0])/(limits[1]-limits[0])
            pos = np.flatnonzero((masks[:, j] == 1) & (labels[:, j] == 1))
            neg = np.flatnonzero((masks[:, j] == 1) & (labels[:, j] == 0))
            # Display all scarce observed samples first, deterministic capped subsets otherwise.
            for indices, color, title in ((plot_ids, 'lightgray', 'context (all labels)'),
                    (neg[:config['plot_sample_size']], 'royalblue', 'verified negative'),
                    (pos[:config['plot_sample_size']], 'crimson', 'verified positive')):
                for px, py in scaled[indices]:
                    xx, yy = left+320*px, top+222*(1-py)
                    draw.ellipse((xx-2, yy-2, xx+2, yy+2), fill=color)
            draw.text((left, top-19), f'{name}   P={len(pos)}   N={len(neg)}', fill='black')
        draw.text((18, 612), 'Horizontal: PC1   Vertical: PC2   |   Gray: context   Blue: verified negative   Red: verified positive', fill='black')
        fig.save(plots/f'{j:02d}.png')


def math_checks():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 5))
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    assert abs(linear_cka(x, x)-1) < 1e-12
    assert abs(linear_cka(x, x@q*3+9)-1) < 1e-12
    assert linear_cka(np.ones((20, 5)), x) is None
    y = rng.normal(size=(20, 7))
    h = np.eye(20)-np.ones((20, 20))/20
    k, l = h@(x@x.T)@h, h@(y@y.T)@h
    assert np.isclose(linear_cka(x, y), (k*l).sum()/(np.linalg.norm(k)*np.linalg.norm(l)))
    values = np.array([[1, 1], [1, 0], [0, 1], [0, 0], [1, 1]])
    masks = np.array([[1, 1], [1, 1], [1, 1], [1, 1], [0, 0]])
    classes = [{'id': 'a', 'name': 'a'}, {'id': 'b', 'name': 'b'}]
    z = x[:5]
    rows, between = class_distances(z, values, masks, classes, 2)
    u = normalized(z)
    assert np.isclose(rows[0]['positive_intra_cosine_distance'], 1-u[0]@u[1])
    assert np.isclose(rows[0]['positive_negative_cosine_distance'], np.mean(1-u[:2]@u[2:4].T))
    # Unknown image may change arbitrarily, without changing class statistics.
    altered = z.copy(); altered[4] *= -100
    r2, b2 = class_distances(altered, values, masks, classes, 2)
    assert rows == r2 and between == b2
    expected = [1-u[i]@u[j] for i in [0, 1] for j in [0, 2] if i != j]
    assert np.isclose(between[0]['mean_cosine_distance'], np.mean(expected))
    return 'PASS: CKA identity/orthogonal invariance/degenerate input; exact pair distances; unknown exclusion; shared-image exclusion.'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('prepare', 'smoke', 'extract', 'compare'), required=True)
    parser.add_argument('--config', type=Path, default=HERE/'configs/representation_seed123.json')
    parser.add_argument('--output', type=Path, default=HERE/'reports/representation_seed123')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'prepare':
        result = prepare(config, args.output)
        print(json.dumps({'primary_protocol_ready': result['primary_protocol_ready'], 'blockers': result['blockers']}), flush=True)
    elif args.stage in ('smoke', 'extract'):
        report = json.loads((args.output/'preparation.json').read_text())
        print(math_checks(), flush=True)
        run_extraction(config, args.output, report, args.stage == 'smoke', args.device, args.batch_size)
    else:
        print(math_checks(), flush=True)
        extraction = args.output/'features'
        if not extraction.exists(): extraction = args.output/'cpu_smoke'
        compare(config, extraction)


if __name__ == '__main__':
    main()
