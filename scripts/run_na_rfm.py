"""NA-RFM adaptation on the existing trained MNIST model; GPU runner for DSMLP.

This changes the original paper's dataset/backbone and is not a benchmark
replication. The null-label branch is the unconditional backbone. CFG baselines
also use this same checkpoint. No generator training occurs in this script.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import run_mnist as baseline
import matplotlib.pyplot as plt
import numpy as np
import torch
from metrics import gaussian, frechet
from na_rfm import fit_pca, fit_rfm, collect_activations, sample_steered


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_net(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    net = baseline.mg.UNet(ch=checkpoint['ch']).to(device).eval().requires_grad_(False)
    net.load_state_dict(checkpoint['state'])
    return net


def balanced_indices(labels, count, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = []
    for digit in range(10):
        candidates = torch.where(labels == digit)[0]
        if count > len(candidates):
            raise ValueError('Requested more examples than available in a class.')
        indices.append(candidates[torch.randperm(len(candidates), generator=generator)[:count]])
    return torch.cat(indices)


def pixels(dataset, indices):
    return dataset.data[indices, None].float() / 127.5 - 1


def sync(device):
    if device.startswith('cuda'):
        torch.cuda.synchronize()


def prepare(args, net, model_hash):
    dataset = baseline.mnist_dataset()
    indices = balanced_indices(dataset.targets, args.fit_per_class, args.fit_seed)
    images, labels = pixels(dataset, indices), dataset.targets[indices]
    module = net.get_submodule(args.block)
    start = time.perf_counter()
    all_pca = fit_pca(images, args.pca_rank)
    class_pca = {digit: fit_pca(images[labels == digit], args.pca_rank) for digit in range(10)}
    activations = collect_activations(net, module, images, args.learn_ratio, args.batch, args.fit_seed)
    directions, fitting = [], {}
    for digit in range(10):
        target = torch.where(labels == digit)[0]
        background = torch.where(labels != digit)[0]
        generator = torch.Generator().manual_seed(args.fit_seed + digit)
        background = background[torch.randperm(len(background), generator=generator)[:len(target)]]
        selected = torch.cat([target, background])
        binary = torch.where(labels[selected] == digit, 1., -1.)
        result = fit_rfm(activations[selected].to(args.device), binary.to(args.device),
                         args.rfm_iterations, args.top_k, args.reg, args.bandwidth,
                         args.fit_seed + digit)
        directions.append(result.pop('direction'))
        fitting[str(digit)] = result
        print(f'RFM digit {digit}: selected iteration {result["selected_iteration"]}', flush=True)
    sync(args.device)
    config = {key: getattr(args, key) for key in ['fit_per_class', 'fit_seed', 'block',
              'pca_rank', 'learn_ratio', 'rfm_iterations', 'top_k', 'reg', 'bandwidth']}
    assets = dict(all_pca=all_pca, class_pca=class_pca, directions=torch.stack(directions),
                  block=args.block, model_sha256=model_hash, fit_indices=indices,
                  fit_images=images, fit_config=config, fitting=fitting,
                  preparation_seconds=time.perf_counter() - start,
                  implementation='local NA-RFM MNIST adaptation, scalar normalization, trace-normalized AGOP')
    baseline.save_checkpoint(args.output / 'steering.pt', assets)
    baseline.save_json(args.output / 'fit_metrics.json', dict(config=config, fitting=fitting,
                       preparation_seconds=assets['preparation_seconds'], model_sha256=model_hash))
    return assets


def evaluate(args, net, model_hash, assets):
    if assets['model_sha256'] != model_hash:
        raise ValueError('Steering assets were fitted to a different checkpoint.')
    dataset = baseline.mnist_dataset(False)
    indices = balanced_indices(dataset.targets, args.n_reference // 10, args.reference_seed)
    reference = pixels(dataset, indices)
    evaluator = baseline.load_evaluator(args.device)
    logits, features = baseline.extract(evaluator, reference, args.device, args.batch)
    real_stats = gaussian(features)
    evaluator_accuracy = float((logits.argmax(1) == dataset.targets[indices]).float().mean())
    labels = torch.arange(args.n_eval) % 10
    protocol = dict(model_sha256=model_hash, assets_sha256=sha256(args.output / 'steering.pt'),
                    n_eval=args.n_eval, n_reference=args.n_reference, steps=args.steps, batch=args.batch,
                    seeds=args.seeds, reference_seed=args.reference_seed, reference_split='MNIST test',
                    na_strength=args.na_strength, rfm_strength=args.rfm_strength,
                    amplification=args.amplification, na_end=args.na_end,
                    rfm_low=args.rfm_low, rfm_high=args.rfm_high,
                    device=args.device, torch_version=str(torch.__version__))
    protocol_path = args.output / 'evaluation_protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Output already contains another evaluation protocol. Use a new --output directory.')
    baseline.save_json(protocol_path, protocol)
    methods = ['unconditional', 'conditional', 'cfg2', 'na_only', 'rfm_only', 'na_rfm']
    records, grid = [], {}
    for seed in args.seeds:
        for method in methods:
            result_path = args.output / f'{method}_seed{seed}.json'
            sample_path = args.output / f'{method}_seed{seed}.npz'
            if result_path.exists() and sample_path.exists():
                records.append(json.loads(result_path.read_text()))
                if seed == args.seeds[0]:
                    with np.load(sample_path) as saved:
                        grid[method] = torch.from_numpy(saved['images'][:10])
                continue
            # Untimed warm-up avoids charging first-call initialization to one method.
            with torch.no_grad():
                net(torch.zeros(1, 1, 28, 28, device=args.device),
                    torch.zeros(1, device=args.device), torch.full((1,), 10, device=args.device))
            sync(args.device); start = time.perf_counter()
            if method in ['unconditional', 'conditional', 'cfg2']:
                weight = dict(unconditional=0, conditional=1, cfg2=2)[method]
                images, nfe = baseline.mg.sample(net, len(labels), labels, args.device,
                                                steps=args.steps, w=weight, seed=seed, batch=args.batch)
            else:
                images, nfe = sample_steered(net, assets, labels, steps=args.steps, batch=args.batch,
                    seed=seed, na_strength=args.na_strength if method != 'rfm_only' else 0,
                    rfm_strength=args.rfm_strength if method != 'na_only' else 0,
                    amplification=args.amplification, na_end=args.na_end,
                    rfm_low=args.rfm_low, rfm_high=args.rfm_high)
            sync(args.device); seconds = time.perf_counter() - start
            logits, features = baseline.extract(evaluator, images, args.device, args.batch)
            distances = []
            for chunk in images.split(args.batch):
                distances.append(torch.cdist(chunk.flatten(1), assets['fit_images'].flatten(1)).min(1).values)
            per_class = [float((logits.argmax(1)[labels == c] == c).float().mean()) for c in range(10)]
            record = dict(method=method, seed=seed, n_images=len(labels), accuracy=float(np.mean(per_class)),
                          classifier_feature_fd=frechet(*gaussian(features), *real_stats),
                          sampling_seconds=seconds, seconds_per_image=seconds / len(images),
                          nfe=nfe, nearest_fit_pixel_median=float(torch.cat(distances).median()),
                          within_digit_pixel_variance=float(torch.stack([
                              images[labels == c].var(0, unbiased=False).mean() for c in range(10)]).mean()),
                          accuracy_per_class=per_class)
            np.savez_compressed(sample_path, images=images.numpy(), labels=labels.numpy())
            baseline.save_json(result_path, record)
            records.append(record)
            if seed == args.seeds[0]:
                grid[method] = images[:10]
            print(record, flush=True)
    columns = ['accuracy', 'classifier_feature_fd', 'seconds_per_image',
               'nearest_fit_pixel_median', 'within_digit_pixel_variance', 'nfe']
    summaries = []
    for method in methods:
        rows = [r for r in records if r['method'] == method]
        summary = dict(method=method, n_seeds=len(rows))
        for column in columns:
            values = np.array([r[column] for r in rows])
            summary[column + '_mean'] = float(values.mean())
            summary[column + '_sd'] = float(values.std(ddof=1)) if len(values) > 1 else None
        summaries.append(summary)
    baseline.save_json(args.output / 'evaluation.json', dict(protocol=protocol, results=records,
        summary=summaries, evaluator_reference_accuracy=evaluator_accuracy,
        preparation_seconds=assets['preparation_seconds'],
        note='MNIST adaptation; held-out test feature reference; no claim to reproduce published NA-RFM benchmarks.'))
    with (args.output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    baseline.save_grid(grid, args.output / 'sample_grid.png')
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ['accuracy', 'classifier_feature_fd'],
                               ['Requested-digit accuracy', 'Held-out classifier-feature FD']):
        means = [r[metric + '_mean'] for r in summaries]
        errors = [r[metric + '_sd'] or 0 for r in summaries]
        ax.bar(methods, means, yerr=errors, capsize=3)
        ax.tick_params(axis='x', rotation=35); ax.set_title(title)
    figure.tight_layout(); figure.savefig(args.output / 'comparison.png', dpi=180); plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'evaluate', 'all'])
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'artifacts/mnist/epoch003.pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/na_rfm_mnist')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--allow-cpu', action='store_true')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--fit-per-class', type=int, default=100)
    parser.add_argument('--fit-seed', type=int, default=123)
    parser.add_argument('--reference-seed', type=int, default=456)
    parser.add_argument('--block', default='d3')
    parser.add_argument('--pca-rank', type=int, default=64)
    parser.add_argument('--learn-ratio', type=float, default=0.2)
    parser.add_argument('--rfm-iterations', type=int, default=3)
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--reg', type=float, default=1e-3)
    parser.add_argument('--bandwidth', type=float, default=1.)
    parser.add_argument('--n-eval', type=int, default=1000)
    parser.add_argument('--n-reference', type=int, default=2000)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028])
    parser.add_argument('--na-strength', type=float, default=1.)
    parser.add_argument('--rfm-strength', type=float, default=0.1)
    parser.add_argument('--amplification', type=float, default=1.)
    parser.add_argument('--na-end', type=float, default=1.)
    parser.add_argument('--rfm-low', type=float, default=0.05)
    parser.add_argument('--rfm-high', type=float, default=1.5)
    args = parser.parse_args()
    if args.device == 'cpu' and not args.allow_cpu:
        parser.error('Choose a GPU kernel, or explicitly pass --allow-cpu.')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}. Set --checkpoint to your saved epoch003.pt, or train it with scripts/run_mnist.py.')
    if (args.batch < 1 or args.fit_per_class < 10 or args.n_eval < 20 or args.n_eval % 10
            or args.n_reference < 20 or args.n_reference > 10000 or args.n_reference % 10
            or args.steps < 2 or len(set(args.seeds)) != len(args.seeds)):
        parser.error('Use batch >0, fit-per-class >=10, distinct seeds, steps >=2, and balanced counts divisible by 10.')
    if not all(math.isfinite(v) for v in [args.na_strength, args.rfm_strength, args.amplification]):
        parser.error('Guidance strengths must be finite.')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.output.mkdir(parents=True, exist_ok=True)
    model_hash = sha256(args.checkpoint)
    net = load_net(args.checkpoint, args.device)
    path = args.output / 'steering.pt'
    if args.stage in ['prepare', 'all']:
        if path.exists():
            raise FileExistsError('Steering assets already exist. Use evaluate to resume, or choose a fresh --output directory.')
        assets = prepare(args, net, model_hash)
    else:
        assets = torch.load(path, map_location='cpu', weights_only=True)
    if args.stage in ['evaluate', 'all']:
        evaluate(args, net, model_hash, assets)


if __name__ == '__main__':
    main()
