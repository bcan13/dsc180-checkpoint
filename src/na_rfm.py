"""Small PyTorch NA-RFM adaptation for the course MNIST denoiser.

Algorithm reference: Wang, Belkin, and Wang, arXiv:2602.11395v2, sections 3.2--3.4.
Original implementation here; this is not the authors' benchmark reproduction.
The RFM uses a scalar-normalized activation space and trace-normalized AGOP
metrics. No diffusion weights are updated. All fitting is offline.
"""
from contextlib import contextmanager
import math

import torch


def fit_pca(images, rank=64):
    """Sample-covariance PCA, retaining at most n-1 nonzero components."""
    x = images.detach().flatten(1).double()
    if len(x) < 2 or rank < 1 or not torch.isfinite(x).all():
        raise ValueError('PCA needs >=2 finite images and positive rank.')
    mean = x.mean(0)
    _, singular, vectors = torch.linalg.svd(x - mean, full_matrices=False)
    rank = min(rank, len(x) - 1, x.shape[1])
    return dict(mean=mean.float().cpu(), basis=vectors[:rank].T.float().cpu(),
                variance=(singular[:rank].square() / (len(x) - 1)).float().cpu())


def pca_denoise(images, sigma, stats):
    """Gaussian posterior mean for x_clean + sigma * epsilon (paper Eq. 7)."""
    x = images.flatten(1)
    mean = stats['mean'].to(x)
    basis, variance = stats['basis'].to(x), stats['variance'].to(x)
    shrink = variance / (variance + sigma ** 2).clamp_min(torch.finfo(x.dtype).eps)
    return (mean + (((x - mean) @ basis) * shrink) @ basis.T).reshape_as(images)


def laplace_kernel(x, centers, factor=None, bandwidth=1.0):
    """M = factor.T @ factor, or identity for the first RFM iteration."""
    if bandwidth <= 0:
        raise ValueError('Kernel bandwidth must be positive.')
    a, b = (x, centers) if factor is None else (x @ factor.T, centers @ factor.T)
    distance = torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist')
    return torch.exp(-distance / bandwidth), distance


def kernel_gradients(x, centers, coefficients, factor=None, bandwidth=1.0):
    """Analytic input gradients of Laplacian kernel ridge regression.

    The radial kernel is nondifferentiable at a center; choose its symmetric
    zero subgradient there. This also excludes self terms from the AGOP.
    """
    kernel, distance = laplace_kernel(x, centers, factor, bandwidth)
    weights = kernel * coefficients[None, :] / distance.clamp_min(1e-12)
    weights = weights.masked_fill(distance <= 1e-12, 0)
    gradient = -(weights.sum(1, keepdim=True) * x - weights @ centers) / bandwidth
    return gradient if factor is None else (gradient @ factor.T) @ factor


def _stratified_split(labels, seed):
    generator = torch.Generator().manual_seed(seed)
    train, validation = [], []
    for value in [-1, 1]:
        indices = torch.where(labels.cpu() == value)[0]
        if len(indices) < 5:
            raise ValueError('RFM needs >=5 target and >=5 background examples.')
        indices = indices[torch.randperm(len(indices), generator=generator)]
        n_validation = max(1, len(indices) // 5)
        validation.append(indices[:n_validation]); train.append(indices[n_validation:])
    return torch.cat(train), torch.cat(validation)


def fit_rfm(activations, labels, iterations=3, top_k=3, reg=1e-3,
            bandwidth=1.0, seed=0):
    """Learn one target-vs-background direction; select iteration by validation MSE.

    Activations are centered and divided by one training-derived scalar, so
    the learned direction remains in the original activation coordinates.
    Low-rank factors avoid constructing the activation-dimension squared AGOP.
    """
    x = activations.detach().flatten(1).double()
    y = labels.to(x).flatten()
    if iterations < 1 or top_k < 1 or reg <= 0 or not torch.isfinite(x).all():
        raise ValueError('Require finite features, positive iterations/top_k/reg.')
    if len(y) != len(x) or not torch.all((y == -1) | (y == 1)):
        raise ValueError('Labels must be one +/-1 value per activation.')
    train_index, validation_index = _stratified_split(y, seed)
    train_index, validation_index = train_index.to(x.device), validation_index.to(x.device)
    mean = x[train_index].mean(0)
    scale = (x[train_index] - mean).norm(dim=1).mean().clamp_min(1e-12)
    x = (x - mean) / scale
    train, validation = x[train_index], x[validation_index]
    y_train, y_validation = y[train_index], y[validation_index]
    factor, best, history = None, None, []
    for iteration in range(iterations):
        kernel, _ = laplace_kernel(train, train, factor, bandwidth)
        coefficients = torch.linalg.solve(kernel + reg * torch.eye(len(train), device=x.device, dtype=x.dtype), y_train)
        prediction = laplace_kernel(validation, train, factor, bandwidth)[0] @ coefficients
        mse = float((prediction - y_validation).square().mean())
        accuracy = float(((prediction >= 0) == (y_validation >= 0)).double().mean())
        gradients = kernel_gradients(train, train, coefficients, factor, bandwidth)
        history.append(dict(iteration=iteration + 1, validation_mse=mse,
                            validation_balanced_accuracy=accuracy))
        if best is None or mse < best['mse']:
            best = dict(mse=mse, gradients=gradients.clone(), iteration=iteration + 1)
        norm = gradients.norm()
        if not torch.isfinite(norm) or norm <= 1e-12:
            raise ValueError('Degenerate RFM gradients; cannot construct a direction.')
        # Constant trace d prevents the recursive metric scale from collapsing.
        factor = gradients / norm * math.sqrt(x.shape[1])
    gradients = best['gradients']
    values, vectors = torch.linalg.eigh(gradients @ gradients.T / len(gradients))
    keep = torch.where(values > values.max().clamp_min(1e-12) * 1e-10)[0].flip(0)[:top_k]
    if len(keep) == 0:
        raise ValueError('RFM has no nonzero AGOP eigendirections.')
    values = values[keep]
    directions = (gradients.T @ vectors[:, keep]) / (len(gradients) * values).sqrt()[None, :]
    correlation = ((train @ directions) * (y_train - y_train.mean())[:, None]).sum(0)
    signs = torch.where(correlation < 0, -1.0, 1.0)
    direction = (directions * (values / values.sum() * signs)[None, :]).sum(1)
    direction = (direction / direction.norm()).float().cpu()
    return dict(direction=direction.reshape(activations.shape[1:]), history=history,
                selected_iteration=best['iteration'], n_train=len(train), n_validation=len(validation),
                metric_normalization='trace equals activation dimension',
                activation_normalization='training mean and scalar mean L2 norm')


@contextmanager
def activation_edit(module, directions, strength):
    """Temporary per-example edits; always remove hooks, including on failure."""
    def edit(_module, _inputs, output):
        direction = directions.to(output)
        if direction.shape != output.shape:
            raise ValueError('Steering directions must match the activation batch shape.')
        norm = output.flatten(1).norm(dim=1).reshape(-1, *([1] * (output.ndim - 1)))
        return output + strength * norm * direction
    handle = module.register_forward_hook(edit)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def collect_activations(net, module, images, ratio=0.2, batch=64, seed=0):
    """Collect forward-noised activations using null labels only."""
    if ratio <= 0 or batch < 1:
        raise ValueError('Require positive noise ratio and batch size.')
    device = next(net.parameters()).device
    t = 2 / math.pi * math.atan(1 / ratio)
    alpha, sigma = math.sin(t * math.pi / 2), math.cos(t * math.pi / 2)
    noise = torch.randn(images.shape, generator=torch.Generator().manual_seed(seed))
    outputs = []
    def capture(_module, _inputs, output):
        outputs.append(output.detach().cpu())
    handle = module.register_forward_hook(capture)
    try:
        for start in range(0, len(images), batch):
            x = (alpha * images[start:start+batch] + sigma * noise[start:start+batch]).to(device)
            net(x, torch.full((len(x),), t, device=device), torch.full((len(x),), 10, device=device))
    finally:
        handle.remove()
    return torch.cat(outputs)


@torch.no_grad()
def sample_steered(net, assets, labels, steps=32, batch=64, seed=2026,
                   na_strength=1.0, rfm_strength=0.1, amplification=1.0,
                   na_end=1.0, rfm_low=0.05, rfm_high=1.5):
    """Deterministic course DDIM path, with the null-label branch as backbone.

    Windows use sigma/alpha, rather than the raw cosine noise coefficient.
    At t=0 the PCA difference has limit mu_target - mu_all. Per-example
    evaluation counts include the extra pass in each active RFM step.
    """
    labels = torch.as_tensor(labels, dtype=torch.long, device='cpu')
    if labels.ndim != 1 or len(labels) < 1 or (labels < 0).any() or (labels > 9).any():
        raise ValueError('Supply a nonempty vector of digit labels 0--9.')
    if steps < 1 or batch < 1 or not 0 <= rfm_low <= rfm_high or na_end <= 0:
        raise ValueError('Invalid steps, batch size, or noise windows.')
    if not all(math.isfinite(v) for v in [na_strength, rfm_strength, amplification, na_end, rfm_low, rfm_high]):
        raise ValueError('Guidance parameters must be finite.')
    device = next(net.parameters()).device
    noise = torch.randn((len(labels), 1, 28, 28), generator=torch.Generator().manual_seed(seed))
    module = net.get_submodule(assets['block'])
    directions = assets['directions']
    times = torch.linspace(0, 1, steps + 1, device=device)
    images, nfe = [], 0
    for start in range(0, len(labels), batch):
        y = labels[start:start+batch]
        x = noise[start:start+batch].to(device)
        null = torch.full((len(x),), 10, device=device)
        nfe = 0
        for i, (t, next_t) in enumerate(zip(times[:-1], times[1:])):
            alpha, sigma = torch.sin(t * math.pi / 2), torch.cos(t * math.pi / 2)
            ratio = float(sigma / alpha) if i else math.inf
            tb = t.expand(len(x)).contiguous()
            base = net(x, tb, null)
            nfe += 1
            clean = base
            if rfm_strength and rfm_low <= ratio <= rfm_high:
                with activation_edit(module, directions[y], rfm_strength):
                    steered = net(x, tb, null)
                clean = base + amplification * (steered - base)
                nfe += 1
            if na_strength and ratio >= na_end:
                correction = torch.empty_like(x)
                for target in y.unique().tolist():
                    mask = (y == target).to(device)
                    target_pca, all_pca = assets['class_pca'][target], assets['all_pca']
                    if i == 0:
                        diff = (target_pca['mean'] - all_pca['mean']).to(x)
                        correction[mask] = diff.reshape(1, 28, 28)
                    else:
                        additive = x[mask] / alpha
                        correction[mask] = pca_denoise(additive, ratio, target_pca) - pca_denoise(additive, ratio, all_pca)
                clean = clean + na_strength * correction
            clean = clean.clamp(-1, 1)
            if i == steps - 1:
                x = clean
            else:
                estimated_noise = (x - alpha * clean) / sigma
                x = torch.sin(next_t * math.pi / 2) * clean + torch.cos(next_t * math.pi / 2) * estimated_noise
        images.append(x.cpu())
    return torch.cat(images).clamp(-1, 1), nfe
