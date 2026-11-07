"""Executed in the CIFAR notebook namespace by run_cifar.py.

Adapts the supplied cell 29 to persist resumable training state and measured results.
"""
SIZES = [100, 1000]
STEPS = int(os.environ.get('LAB_STEPS', 20_000))
SNAPSHOTS = 5
N_SNAPSHOT = N_EVAL
BATCH_TRAIN = 64
LABEL_DROPOUT = 0.1


def subset(n):
    idx = torch.cat([torch.nonzero(train_labels == c).flatten()[:n // 10] for c in range(10)])
    return train_images[idx].float() / 127.5 - 1, train_labels[idx], idx


def D_own(net, x, sigma, labels, w):
    if w == 1:
        return D(net, x, sigma, labels)
    unconditional = D(net, x, sigma)
    return unconditional if w == 0 else unconditional + w * (D(net, x, sigma, labels) - unconditional)


def own_samples(net, n, w=0, seed=10):
    labels, images = torch.arange(n) % 10, []
    for b in range(0, n, BATCH):
        lab = labels[b:b+BATCH]
        images.append(to_uint8(edm_sample(lambda x, s: D_own(net, x, s, lab, w), n=len(lab), seed=seed+b)))
    return torch.cat(images), labels


def atomic_save(value, path):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def train(n_train):
    x_train, y_train, _ = subset(n_train)
    torch.manual_seed(0)
    net = EDMPrecond(img_resolution=32, img_channels=3, label_dim=10, model_type='SongUNet',
                     label_dropout=LABEL_DROPOUT, model_channels=64, channel_mult=[1, 2, 2], num_blocks=2,
                     attn_resolutions=[16], dropout=0.0, embedding_type='positional', encoder_type='standard',
                     decoder_type='standard', channel_mult_noise=1, resample_filter=[1, 1]).to(DEVICE).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    loss_fn, gen = EDMLoss(), torch.Generator().manual_seed(0)
    losses, fids, progress, start = [], {}, {}, 0
    state_path = OUT / f'subset{n_train}_state.pt'
    if state_path.exists():
        ck = torch.load(state_path, map_location='cpu', weights_only=True)
        if ck['steps_requested'] != STEPS or ck['n_snapshot'] != N_SNAPSHOT or ck['batch'] != BATCH:
            raise ValueError('Resume settings differ. Use another --output directory for a changed protocol.')
        net.load_state_dict(ck['net']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['optimizer'])
        for state in opt.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor): state[key] = value.to(DEVICE)
        losses, fids, progress, start = ck['losses'], ck['fids'], ck['progress'], ck['step']
        gen.set_state(ck['generator']); torch.set_rng_state(ck['rng'])
        if DEVICE.type == 'cuda': torch.cuda.set_rng_state_all(ck['cuda_rng'])
        print(f'Resuming {n_train} images at update {start}', flush=True)
    t0 = time.time()
    measure_every = max(1, STEPS // SNAPSHOTS)
    for step in range(start+1, STEPS+1):
        batch = torch.randint(len(x_train), (BATCH_TRAIN,), generator=gen)
        labels = F.one_hot(y_train[batch], 10).float().to(DEVICE)
        loss = loss_fn(net, x_train[batch].to(DEVICE), labels).mean()
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            decay = 0.9 if step <= 1000 else 0.999
            for pe, p in zip(ema.parameters(), net.parameters()): pe.lerp_(p, 1-decay)
        losses.append(loss.item())
        if step == start+100:
            print(f'{n_train} images: projected remaining training {how_long((time.time()-t0)/100*(STEPS-step))}, plus FID', flush=True)
        if step % measure_every == 0 or step == STEPS:
            atomic_save(ema.state_dict(), OUT / f'subset{n_train}_update{step}.pt')
            images = own_samples(ema, N_SNAPSHOT)[0]
            fids[step], progress[step] = fid(images), images[:10]
            print(f'{n_train} images, update {step}: loss {np.mean(losses[-500:]):.4f}, FID {fids[step]:.2f}', flush=True)
            summary = dict(n_train=n_train, n_generated_per_snapshot=N_SNAPSHOT,
                           steps=step, target_steps=STEPS, label_dropout=0.1, seed=0,
                           loss=losses, fids={str(k): v for k,v in fids.items()})
            (OUT / f'training{n_train}.json').write_text(json.dumps(summary, indent=2))
        # State contains optimizer and RNG; the EMA-only snapshots are for evaluation.
        if step % 500 == 0 or step % measure_every == 0 or step == STEPS:
            atomic_save(dict(net=net.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                             step=step, losses=losses, fids=fids, progress=progress, generator=gen.get_state(),
                             rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if DEVICE.type=='cuda' else [],
                             steps_requested=STEPS, n_snapshot=N_SNAPSHOT, batch=BATCH), state_path)
    return dict(net=ema, losses=losses, fids=fids, progress=progress)


runs = {n: train(n) for n in SIZES}
