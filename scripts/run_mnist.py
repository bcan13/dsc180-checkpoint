"""Train the course U-Net from scratch, evaluate CFG, or reproduce pretrained demos.

Architecture and sampler: supplied guidance_mnist.ipynb (src/mnist_guidance_lab.py).
New training code uses clean-image MSE on the lab's cosine noise path.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import mnist_guidance_lab as mg
from metrics import gaussian, frechet

WEIGHTS = ROOT / 'dsc180-d32-mnist-guidance-lab'
FILES = {
    'generator.pt': ('https://drive.google.com/uc?export=download&id=1ET8_47MTKGwFr2hbG7eEyQwfLhqw3ql3',
                     'ec413c1df3fdaf1321059a9fbde2265fa10c6499b6c7e0b9031b218e74f99bb6'),
    'evaluator.pt': ('https://drive.google.com/uc?export=download&id=1RkocEim9ejow8n76WI0LGpNF18K5FxlW',
                     '05e955d1c14856991785c408f9a818b5d887cdc2c5142d63eac134367f50b7fe'),
}


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def save_checkpoint(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def load_evaluator(device):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    mg.fetch({'evaluator.pt': FILES['evaluator.pt']}, WEIGHTS)
    ck = torch.load(WEIGHTS / 'evaluator.pt', map_location='cpu', weights_only=True)
    model = mg.Evaluator().to(device).eval().requires_grad_(False)
    model.load_state_dict(ck['state'])
    return model


def save_grid(rows, path):
    mg.grid(rows)
    plt.gcf().savefig(path, dpi=160, bbox_inches='tight')
    plt.close('all')


def demo(args, device):
    """Supplied pretrained exercise only: never presented as our trained checkpoint."""
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    mg.fetch(FILES, WEIGHTS)
    net, evaluator = mg.load_models(WEIGHTS, device)
    out = ROOT / 'artifacts/local_demo'
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed, target, alternative in [(7, 7, 1), (23, 3, 8)]:
        rows = {}
        for digit in [alternative, target]:
            labels = torch.full((40,), digit)
            images, _ = mg.sample(net, 40, labels, device, w=1, seed=seed)
            rows[f'digit {digit}, w=1'] = images
        save_grid(rows, out / f'condition_seed{seed}.png')
        rows = {}
        for w in [0, 1, 2, 5]:
            labels = torch.full((40,), target)
            images, nfe = mg.sample(net, 40, labels, device, w=w, seed=seed)
            row = dict(seed=seed, target=target, w=w, n=40, nfe=nfe,
                       **mg.diagnostics(evaluator, images, labels, device))
            print(row, flush=True)
            results.append(row)
            rows[f'w={w}'] = images
        save_grid(rows, out / f'guidance_seed{seed}_digit{target}.png')
    with open(out / 'metrics.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    save_json(out / 'metrics.json', {'source': 'supplied pretrained generator; inference only', 'results': results})


def mnist_dataset(train=True):
    from torchvision.datasets import MNIST
    from torchvision.transforms import Compose, Normalize, ToTensor
    return MNIST(ROOT / 'data', train=train, download=True,
                 transform=Compose([ToTensor(), Normalize((0.5,), (0.5,))]))


def train(args, device):
    if device == 'cpu' and not args.allow_cpu:
        raise RuntimeError('Training requires a GPU. Use --allow-cpu only for a deliberate CPU run.')
    dataset = mnist_dataset()
    if len(dataset) != 60_000:
        raise RuntimeError('Checkpoint training requires all 60,000 training digits.')
    torch.manual_seed(args.seed)
    out = ROOT / 'artifacts/mnist'
    out.mkdir(parents=True, exist_ok=True)
    config = dict(ch=32, emb=256, epochs=args.epochs, batch=args.batch, lr=2e-4,
                  label_dropout=0.1, seed=args.seed, dataset='MNIST training split', n_train=len(dataset),
                  objective='clean-image MSE', path='cosine', time='uniform [0,1)', ema_decay=0.999,
                  initialized_from='random weights; no supplied generator loaded')
    net = mg.UNet(ch=config['ch']).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(net.parameters(), lr=config['lr'])
    start, history, step = 0, [], 0
    latest = out / 'training_state.pt'
    if latest.exists() and not args.restart:
        ck = torch.load(latest, map_location='cpu', weights_only=True)
        for key in ['ch', 'emb', 'batch', 'lr', 'label_dropout', 'seed', 'ema_decay']:
            if ck['config'][key] != config[key]:
                raise ValueError(f'Resume configuration differs: {key}. Use a separate folder or --restart.')
        net.load_state_dict(ck['state']); ema.load_state_dict(ck['ema'])
        optimizer.load_state_dict(ck['optimizer'])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor): state[k] = v.to(device)
        start, history, step = ck['epoch'], ck['history'], ck['step']
        print(f'Resuming after epoch {start}', flush=True)
    save_json(out / 'config.json', config)
    for epoch in range(start, args.epochs):
        # Epoch-specific RNG makes epoch-boundary restart reproducible.
        torch.manual_seed(args.seed + epoch)
        loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        net.train(); total, count, dropped = 0.0, 0, 0
        tic = time.time()
        for x1, labels in loader:
            x1, labels = x1.to(device), labels.to(device)
            mask = torch.rand(len(labels), device=device) < 0.1
            y = labels.masked_fill(mask, 10)
            t = torch.rand(len(labels), device=device)
            a, sigma = mg.alpha_sigma(t[:, None, None, None])
            xt = a * x1 + sigma * torch.randn_like(x1)
            loss = F.mse_loss(net(xt, t, y), x1)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            step += 1
            with torch.no_grad():
                decay = min(0.999, (1 + step) / (10 + step))
                for pe, p in zip(ema.parameters(), net.parameters()): pe.lerp_(p, 1 - decay)
            total += loss.item() * len(x1); count += len(x1); dropped += int(mask.sum())
        row = dict(epoch=epoch+1, step=step, loss=total/count, label_dropout_observed=dropped/count,
                   seconds=time.time()-tic)
        history.append(row); print(row, flush=True)
        save_checkpoint(latest, dict(state=net.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                                     epoch=epoch+1, step=step, history=history, config=config))
        save_checkpoint(out / f'epoch{epoch+1:03d}.pt', dict(state=ema.state_dict(), ch=32, config=config,
                                                          epoch=epoch+1, step=step))
        save_json(out / 'training_history.json', history)
        plt.plot([r['epoch'] for r in history], [r['loss'] for r in history], marker='o')
        plt.xlabel('Epoch'); plt.ylabel('Clean-image MSE'); plt.tight_layout()
        plt.savefig(out / 'training_loss.png', dpi=160); plt.close()
    print('Training complete. Next: python scripts/run_mnist.py evaluate', flush=True)


@torch.no_grad()
def extract(evaluator, images, device, batch):
    logits, feats = [], []
    for i in range(0, len(images), batch):
        lo, fe = evaluator(images[i:i+batch].to(device))
        logits.append(lo.cpu()); feats.append(fe.cpu())
    return torch.cat(logits), torch.cat(feats)


def evaluate(args, device):
    out = ROOT / 'artifacts/mnist'
    path = Path(args.checkpoint) if args.checkpoint else out / f'epoch{args.epochs:03d}.pt'
    ck = torch.load(path, map_location='cpu', weights_only=True)
    net = mg.UNet(ch=ck['ch']).to(device).eval().requires_grad_(False)
    net.load_state_dict(ck['state'])
    evaluator = load_evaluator(device)
    dataset = mnist_dataset()
    all_features = []
    for images, _ in DataLoader(dataset, batch_size=args.batch, num_workers=0):
        _, feats = extract(evaluator, images, device, args.batch)
        all_features.append(feats)
    real_stats = gaussian(torch.cat(all_features))
    test_correct, test_count = 0, 0
    for images, truth in DataLoader(mnist_dataset(train=False), batch_size=args.batch, num_workers=0):
        logits, _ = extract(evaluator, images, device, args.batch)
        test_correct += int((logits.argmax(1) == truth).sum()); test_count += len(truth)
    labels = torch.arange(args.n_eval) % 10
    results, rows = [], {}
    for w in [0, 1, 2, 4]:
        images, nfe = mg.sample(net, args.n_eval, labels, device, steps=32, w=w, seed=2026, batch=args.batch)
        logits, feats = extract(evaluator, images, device, args.batch)
        result = dict(w=w, n_images=args.n_eval, accuracy=float((logits.argmax(1)==labels).float().mean()),
                      classifier_feature_fid=frechet(*gaussian(feats), *real_stats), nfe=nfe)
        print(result, flush=True); results.append(result)
        # The displayed row requests one fixed digit, preserving paired noise across w.
        grid_images, _ = mg.sample(net, 10, torch.full((10,), 7), device, steps=32, w=w, seed=2026, batch=args.batch)
        rows[f'digit 7, w={w}'] = grid_images
        np.savez_compressed(out / f'samples_w{w}_n{args.n_eval}.npz', images=images.numpy(), labels=labels.numpy())
    metadata = dict(checkpoint=str(path.name), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    epoch=ck['epoch'], config=ck['config'], n_real=60_000, reference_split='training',
                    feature_extractor='course frozen MNIST evaluator, 128-dimensional ReLU features',
                    reference_normalization='grayscale [-1,1]', evaluator_real_test_accuracy=test_correct/test_count,
                    seed=2026, steps=32, results=results)
    save_json(out / 'cfg_metrics.json', metadata)
    with open(out / 'cfg_metrics.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    save_grid(rows, out / 'cfg_grid.png')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot([r['w'] for r in results], [r['accuracy'] for r in results], marker='o')
    axes[0].set(xlabel='w', ylabel='Requested-label accuracy', ylim=(0, 1))
    axes[1].plot([r['w'] for r in results], [r['classifier_feature_fid'] for r in results], marker='o')
    axes[1].set(xlabel='w', ylabel='Classifier-feature FID')
    fig.suptitle(f'MNIST: {args.n_eval} generated images per w, 60,000 reference digits')
    fig.tight_layout(); fig.savefig(out / 'cfg_metrics.png', dpi=160); plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['demo', 'train', 'evaluate'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--n-eval', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint')
    parser.add_argument('--restart', action='store_true')
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.n_eval < 20 or args.n_eval % 10:
        parser.error('Use positive epochs/batch and n-eval >=20 divisible by 10.')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    plt.show = lambda: None
    dict(demo=demo, train=train, evaluate=evaluate)[args.action](args, args.device)


if __name__ == '__main__': main()
