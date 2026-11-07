"""Execute the supplied CIFAR notebook with saved figures and completed trajectory exercise."""
import argparse
import ast
import contextlib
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
import torch

FIGURE_NAMES = {7:'unconditional', 9:'trajectory_unconditional', 11:'conditional', 15:'cfg_pretrained',
                17:'trajectory_conditioned', 23:'fid_illustration', 27:'cfg_metrics',
                31:'training_curves', 33:'nearest_training', 35:'cfg_trained'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['samples', 'sweep', 'train', 'all'], default='all')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--n-eval', type=int, default=1000)
    parser.add_argument('--steps', type=int, default=20_000)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/cifar')
    parser.add_argument('--smoke', action='store_true', help='Reduced protocol; never submission results.')
    args = parser.parse_args()
    if args.n_eval < 20 or args.n_eval % 10 or args.batch < 1 or args.steps < 5 or args.steps % 5:
        parser.error('Require n-eval >=20 divisible by 10, positive batch, and steps >=5 divisible by 5.')
    if args.device != 'cuda' and not args.smoke:
        parser.error('Use Colab CUDA for the required run; --smoke explicitly permits CPU testing.')
    if args.smoke:
        args.output = ROOT / 'artifacts/cifar_smoke'
        args.n_eval, args.steps = 20, 5
    args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    out = args.output
    os.environ.update(LAB_DEVICE=args.device, LAB_N_EVAL=str(args.n_eval), LAB_STEPS=str(args.steps))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    notebook_path = ROOT / 'dsc180-d32-cifar10-edm-lab/cifar10_edm_lab.ipynb'
    notebook = json.loads(notebook_path.read_text())
    namespace = {'__name__':'__checkpoint_cifar__'}
    manifest_path = out / f'run_{args.stage}.json'
    manifest = dict(stage=args.stage, complete=False, smoke=args.smoke, n_eval=args.n_eval,
                    steps=args.steps, batch=args.batch, device=args.device, torch_version=str(torch.__version__),
                    notebook_sha256=hashlib.sha256(notebook_path.read_bytes()).hexdigest(), completed_cells=[])
    protocol = {key:manifest[key] for key in ['smoke','n_eval','steps','batch','notebook_sha256']}
    protocol_path = out / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Output directory uses a different protocol. Select a new --output directory.')
    protocol_path.write_text(json.dumps(protocol, indent=2))
    def write_manifest(): manifest_path.write_text(json.dumps(manifest, indent=2))
    def save_figures(cell):
        for sequence, number in enumerate(plt.get_fignums(), 1):
            fig = plt.figure(number)
            fig.savefig(out / f'{FIGURE_NAMES.get(cell, "cell"+str(cell))}_{sequence:02d}.png', dpi=160, bbox_inches='tight')
        plt.close('all')
    plt.show = lambda: None
    cells = [1,3,5,7,9,11,13,15,17]
    if args.stage in ['sweep','all']: cells += [19,21,23,26,27]
    if args.stage == 'train': cells = [1,3,5,7,9,15,19,21]
    if args.stage in ['train','all']: cells += [29,31,33,35]
    original_dir = Path.cwd()
    os.chdir(ROOT)
    write_manifest()
    try:
        for index in cells:
            source = ''.join(notebook['cells'][index]['source'])
            if index == 1:
                source += f'\nQUICK = {args.smoke!r}\nBATCH = {args.batch}\n'
            if index == 3:
                source = source.replace('DL, OUT = Path("downloads"), Path("outputs")', f'DL, OUT = Path("downloads"), Path({str(out)!r})')
            if index == 17:
                source = '''labels = torch.full((3,), CLASSES.index('cat'))
trajectory_metrics = {}
for weight in [1, 4]:
    images, hist = edm_sample(lambda x, s: D_cfg(x, s, labels, weight), n=3, seed=2, record=True)
    show_trajectory(hist, title=f'Cat, w={weight}, seed=2: paired starting noise')
    # Save raw histories too, to support the visual answers after the GPU run.
    torch.save(hist, OUT / f'trajectory_w{weight}.pt')
    trajectory_metrics[str(weight)] = [dict(sigma=float(s), estimate_change_to_final=float((estimate-images.cpu()).square().mean().sqrt())) for s,x,estimate in hist]
(OUT / 'trajectory_metrics.json').write_text(json.dumps(trajectory_metrics, indent=2))
'''
            if index == 26 and args.smoke:
                source = source.replace('n_ref = 1000 if QUICK else len(train_images)', 'n_ref = 1000')
            if index == 29: source = (ROOT / 'src/cifar_training.py').read_text()
            if args.stage == 'train' and index in [7,9,15]:
                # Load sampler/plotting definitions without repeating pretrained grids.
                tree = ast.parse(source)
                source = ast.unparse(ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)], type_ignores=[]))
            if index == 33:
                source = 'nearest_metrics = {}\n' + source.replace(
                    '    d_test, _ = nearest(test_images[:100], x_train)',
                    '    d_test, _ = nearest(test_images[:100], x_train)\n'
                    '    nearest_metrics[str(n)] = dict(generated_median=float(d_gen.median()), test_median=float(d_test.median()))')
                source += '\n(OUT / "nearest_metrics.json").write_text(json.dumps(nearest_metrics, indent=2))\n'
            print(f'Executing CIFAR cell {index} ({args.stage})', flush=True)
            started = time.time()
            exec(compile(source, f'{notebook_path.name}:cell{index}', 'exec'), namespace)
            save_figures(index)
            manifest['completed_cells'].append(index); write_manifest()
            print(f'Cell {index}: {time.time()-started:.1f}s', flush=True)
        manifest['complete'] = True
    except BaseException as error:
        manifest['error'] = str(error)
        raise
    finally:
        write_manifest(); os.chdir(original_dir)


if __name__ == '__main__': main()
