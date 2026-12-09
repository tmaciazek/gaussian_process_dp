#!/usr/bin/env python3
"""Minibatch GP SGD with optional whole-batch gradient clipping and Gaussian noise.

Dependencies: numpy, pandas, torch, tqdm. Noise injection only; no privacy accountant.
All transactions (including repeated coordinates) are retained.
The final non-private hyperparameters are saved in the DP tuner's shared
JSON format under hyperparameters (ell, r, sigma). Use --out to set the path.
"""
import argparse
import json
import math
from pathlib import Path
import re
import time
import sys
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch

PPD_COLUMNS = ['transaction_id','price','date','postcode','property_type','new_build',
               'tenure','paon','saon','street','locality','town_city','district',
               'county','ppd_category','record_status']

def postcode_key(s):
    return s.astype('string').str.upper().str.replace(r'\s+', '', regex=True).str.strip()

def load_transactions(ppd, postcode_lookup, segment, *, return_metadata=False):
    cols = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15]
    df = pd.read_csv(ppd, header=None, names=[PPD_COLUMNS[i] for i in cols],
                     usecols=cols, dtype='string', low_memory=False)
    for c in ['property_type','new_build','tenure','county','ppd_category','record_status']:
        df[c] = df[c].str.upper().str.strip()
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    keep = ((df['county'] == 'GREATER LONDON') & (df['record_status'] == 'A') &
            (df['ppd_category'] == 'A') & df['postcode'].notna() & (df['price'] > 0))
    if segment == 'existing-leasehold-flats':
        keep &= ((df['property_type'] == 'F') & (df['new_build'] == 'N') &
                 (df['tenure'] == 'L'))
    else:
        keep &= (df['property_type'] != 'O')
    df = df.loc[keep, ['postcode','price']].copy()
    df['key'] = postcode_key(df['postcode'])
    names = list(pd.read_csv(postcode_lookup, nrows=0).columns)
    def find(candidates, pattern):
        by_lower = {c.lower(): c for c in names}
        for candidate in candidates:
            if candidate.lower() in by_lower:
                return by_lower[candidate.lower()]
        return next((c for c in names if re.search(pattern, c, re.I)), None)
    pc = find(['pcds','pcd','pcd2','postcode'], r'^pcd|post')
    east = find(['oseast1m','easting','eastings','x'], r'east')
    north = find(['osnrth1m','northing','northings','y'], r'north')
    coordinate_type = 'bng'
    if east is None or north is None:
        east = find(['long','lon','longitude'], r'lon|long')
        north = find(['lat','latitude'], r'^lat')
        coordinate_type = 'lonlat'
    if any(v is None for v in [pc,east,north]):
        raise ValueError('Cannot identify postcode and coordinate columns in lookup')
    lookup = pd.read_csv(postcode_lookup, usecols=[pc,east,north], dtype='string')
    lookup = lookup.rename(columns={pc:'postcode',east:'x',north:'y'})
    lookup['key'] = postcode_key(lookup['postcode'])
    for c in ['x','y']:
        lookup[c] = pd.to_numeric(lookup[c], errors='coerce')
    lookup = lookup.dropna(subset=['key','x','y']).drop_duplicates('key')
    merged = df.merge(lookup[['key','x','y']], on='key', how='inner')
    X = merged[['x','y']].to_numpy(dtype=float)
    y = np.log(merged['price'].to_numpy(dtype=float))
    if len(X) < 3 or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Need at least three finite, geocoded transactions')
    lower, upper = X.min(axis=0), X.max(axis=0)
    widths = upper - lower
    if np.any(widths <= 0):
        raise ValueError('Degenerate coordinate extent')
    X = (X - lower) / widths
    if return_metadata:
        bounds = dict(xmin=float(lower[0]), xmax=float(upper[0]),
                      ymin=float(lower[1]), ymax=float(upper[1]))
        return X, y, bounds, coordinate_type
    return X, y

def covariance(X, ell, variance, r, jitter):
    distances = torch.cdist(X, X)
    R = torch.exp(-distances / ell)
    K = variance * R
    K.diagonal().add_(variance*r*r + jitter)
    return K, R, distances

@torch.no_grad()
def minibatch_loss_gradient(X, y, phi, jitter):
    """Analytical gradient of mean minibatch NLL in log-parameter coordinates."""
    variance, ell, r = torch.exp(phi).unbind()
    K, R, D = covariance(X, ell, variance, r, jitter)
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(y[:, None], L).squeeze(1)
    invK = torch.cholesky_inverse(L)
    A = invK - torch.outer(alpha, alpha)
    dvar = variance * (R + r*r*torch.eye(len(y), device=X.device, dtype=X.dtype))
    dell = variance * R * (D / ell)
    gradient = torch.stack(((A*dvar).sum(), (A*dell).sum(),
                            2*variance*r*r*torch.trace(A))) / (2*len(y))
    loss = (torch.dot(y, alpha) + 2*torch.log(torch.diagonal(L)).sum()
            + len(y)*math.log(2*math.pi)) / (2*len(y))
    return gradient, loss

@torch.no_grad()
def joint_prior_nll(X, y, phi, jitter):
    """Mean joint GP prior NLL on a batch (including observation noise)."""
    variance, ell, r = torch.exp(phi).unbind()
    K, _, _ = covariance(X, ell, variance, r, jitter)
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(y[:, None], L).squeeze(1)
    return ((torch.dot(y, alpha) + 2*torch.log(torch.diagonal(L)).sum())
            / (2*len(y)) + 0.5*math.log(2*math.pi))

@torch.no_grad()
def validation_nll(Xtr, ytr, Xva, yva, phi, jitter, chunk):
    """Exact full-training GP; mean marginal pointwise validation NLLs."""
    variance, ell, r = torch.exp(phi).unbind()
    obs_var = variance*(1+r*r)
    prior = (0.5*(torch.log(2*torch.pi*obs_var)+yva.square()/obs_var)).mean()
    K, _, _ = covariance(Xtr, ell, variance, r, jitter)
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(ytr[:, None], L).squeeze(1)
    total = torch.zeros((), device=Xtr.device, dtype=Xtr.dtype)
    for start in range(0, len(Xva), chunk):
        stop = min(start+chunk, len(Xva))
        cross = variance*torch.exp(-torch.cdist(Xtr, Xva[start:stop])/ell)
        mu = cross.T @ alpha
        v = torch.linalg.solve_triangular(L, cross, upper=False)
        pred_var = (obs_var - v.square().sum(dim=0)).clamp_min(1e-12)
        residual = yva[start:stop]-mu
        total += (0.5*(torch.log(2*torch.pi*pred_var)+residual.square()/pred_var)).sum()
    return prior.item(), (total/len(Xva)).item()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppd', required=True)
    p.add_argument('--device', choices=['auto','mps','cpu','cuda'], default='auto')
    p.add_argument('--dtype', choices=['float32','float64'], default='float32',
                   help='MPS generally requires float32; float64 useful on CPU')
    p.add_argument('--postcode-lookup', required=True)
    p.add_argument('--segment', choices=['existing-leasehold-flats','all-standard-residential'],
                   default='existing-leasehold-flats')
    p.add_argument('--val-frac', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--learning-rate', type=float, default=0.05)
    p.add_argument('--clip-norm', type=float, default=None,
                   help='Clip the entire minibatch gradient L2 norm to this threshold; disabled by default')
    noise_group = p.add_mutually_exclusive_group()
    noise_group.add_argument('--noise-sd', type=float, default=None,
                             help='Absolute SD of iid Gaussian noise added to each clipped gradient coordinate')
    noise_group.add_argument('--noise-multiplier', type=float, default=None,
                             help='Gaussian noise SD = 2 * clip-norm * noise-multiplier (replace-one sensitivity)')
    p.add_argument('--ell', type=float, default=0.1)
    p.add_argument('--sigma', type=float, default=0.5, help='Initial prior standard deviation')
    p.add_argument('--r', type=float, default=1.0, help='Initial noise/prior SD ratio')
    p.add_argument('--jitter', type=float, default=1e-8)
    p.add_argument('--prediction-chunk', type=int, default=256)
    p.add_argument('--out', type=Path, default=Path('london_non_private_hyperparams.json'),
                   help='JSON output for the final non-private hyperparameters')
    p.add_argument('--out-history', default='london_sgd_history_torch.csv')
    p.add_argument('--no-progress', action='store_true',
                   help='Disable tqdm progress bars while keeping step and epoch logs')
    p.add_argument('--print-step-loss', action='store_true',
                   help='Print training NLL and joint validation prior NLL after every gradient step')
    args = p.parse_args()
    if args.out.resolve() in {Path(path).resolve() for path in (args.out_history, args.ppd, args.postcode_lookup)}:
        p.error('--out must be separate from the history CSV and input files')
    if not 0 < args.val_frac < 1 or args.epochs < 1 or args.batch_size < 1 or args.prediction_chunk < 1:
        p.error('Require 0 < val-frac < 1 and positive epochs, batch-size, prediction-chunk')
    if any(not np.isfinite(v) or v <= 0 for v in
           [args.learning_rate,args.ell,args.sigma,args.r,args.jitter]):
        p.error('Learning rate, initial parameters, and jitter must be finite and positive')
    if args.clip_norm is not None and (not np.isfinite(args.clip_norm) or args.clip_norm <= 0):
        p.error('--clip-norm must be finite and strictly positive')
    if args.noise_sd is not None and (not np.isfinite(args.noise_sd) or args.noise_sd < 0):
        p.error('--noise-sd must be finite and nonnegative')
    if args.noise_multiplier is not None and (not np.isfinite(args.noise_multiplier) or args.noise_multiplier < 0):
        p.error('--noise-multiplier must be finite and nonnegative')
    if args.noise_multiplier is not None and args.clip_norm is None:
        p.error('--noise-multiplier requires --clip-norm')
    noise_sd = (args.noise_sd if args.noise_sd is not None else
                2 * args.clip_norm * args.noise_multiplier if args.noise_multiplier is not None else 0.0)
    if noise_sd > 0 and args.clip_norm is None:
        p.error('Nonzero gradient noise requires --clip-norm for bounded sensitivity')
    X, y, bounds, coordinate_type = load_transactions(
        args.ppd, args.postcode_lookup, args.segment, return_metadata=True,
    )
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(y))
    nv = min(len(y)-1, max(1, round(len(y)*args.val_frac)))
    train, val = np.sort(perm[nv:]), np.sort(perm[:nv])
    Xtr, Xva = X[train], X[val]
    # The exact mean is fitted ONLY on training responses; validation is not clipped.
    center = float(y[train].mean())
    ytr = np.clip(y[train]-center, -1.0, 1.0)
    yva = y[val]-center
    clipped = np.mean(np.abs(y[train]-center)>1)
    print(f'Train={len(train):,} validation={len(val):,}; exact train log-price mean={center:.8f}; '
          f'train clipped fraction={clipped:.4f}', flush=True)
    print('Validation joint prior NLL uses fixed validation minibatches; validation responses are train-centered, not clipped.', flush=True)
    print('Marginal prior and predictive NLLs are mean pointwise Gaussian NLLs.', flush=True)
    print('Training NLL is batch-size-weighted mean minibatch NLL, evaluated before each SGD update.', flush=True)
    print('SGD gradients are of minibatch mean NLL; reported gradient norms are BEFORE clipping.', flush=True)
    print('Full-training exact GP posterior is recomputed for validation after every epoch (O(n_train^3)).', flush=True)
    device_name = args.device
    if device_name == 'auto':
        device_name = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    if device_name == 'mps' and not torch.backends.mps.is_available():
        p.error('MPS unavailable: use a compatible Mac with MPS-enabled PyTorch, or --device cpu')
    if device_name == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    if device_name == 'mps' and args.dtype == 'float64':
        p.error('MPS does not support float64; use --dtype float32')
    device = torch.device(device_name)
    dtype = torch.float32 if args.dtype == 'float32' else torch.float64
    Xtr = torch.as_tensor(Xtr, device=device, dtype=dtype)
    Xva = torch.as_tensor(Xva, device=device, dtype=dtype)
    ytr = torch.as_tensor(ytr, device=device, dtype=dtype)
    yva = torch.as_tensor(yva, device=device, dtype=dtype)
    phi = torch.tensor(np.log([args.sigma**2, args.ell, args.r]), device=device, dtype=dtype)
    print(f'Device={device}; dtype={dtype}; exact validation requires O(n_train^2) device memory.', flush=True)
    print(f'Gradient clipping C={args.clip_norm}; Gaussian gradient noise SD={noise_sd:g} per coordinate.', flush=True)
    print('No privacy guarantee is claimed: training centring and validation reporting remain non-private.', flush=True)
    # Independent RNG for Gaussian perturbations; reproducible for a given seed.
    noise_rng = torch.Generator(device=device)
    noise_rng.manual_seed(args.seed + 1000003)
    # Fixed validation batches, independent of training shuffling.
    # Match the actual training minibatch sizes as closely as possible.
    val_batches = np.array_split(np.arange(len(yva)),
                                 math.ceil(len(yva)/args.batch_size))
    val_batch_tensors = [torch.as_tensor(b, device=device, dtype=torch.long)
                         for b in val_batches]
    history = []
    total_steps = 0
    for epoch in range(1, args.epochs+1):
        start = time.perf_counter()
        order = rng.permutation(len(ytr))
        norms = []
        clipped_batches = 0
        train_loss_sum = 0.0
        train_observations = 0
        batches = np.array_split(order, math.ceil(len(order)/args.batch_size))
        progress = tqdm(total=len(batches), desc=f"Epoch {epoch}/{args.epochs} SGD", unit="batch", leave=True, file=sys.stdout, disable=args.no_progress, dynamic_ncols=True)
        for batch_index, indices in enumerate(batches):
            idx = torch.as_tensor(indices, device=device, dtype=torch.long)
            gradient, batch_loss = minibatch_loss_gradient(Xtr[idx], ytr[idx], phi, args.jitter)
            train_loss_sum += batch_loss.item() * len(indices)
            train_observations += len(indices)
            if not bool(torch.isfinite(gradient).all().item()):
                raise FloatingPointError(f'Nonfinite gradient at epoch {epoch}')
            grad_norm = torch.linalg.vector_norm(gradient).item()
            norms.append(grad_norm)  # Always report the raw, pre-clipping norm.
            if args.clip_norm is not None and grad_norm > args.clip_norm:
                gradient = gradient * (args.clip_norm / grad_norm)
                clipped_batches += 1
            postfix = dict(grad_norm=f"{norms[-1]:.4g}", mean=f"{np.mean(norms):.4g}")
            progress.set_postfix(postfix, refresh=False)
            progress.update(1)
            # Clip the entire minibatch gradient, then add independent Gaussian noise.
            # Noise is NOT divided by minibatch size: gradient already uses mean NLL.
            if noise_sd > 0:
                gradient = gradient + noise_sd * torch.randn(
                    gradient.shape, generator=noise_rng, device=device, dtype=dtype)
            phi -= args.learning_rate * gradient
            total_steps += 1
            if args.print_step_loss:
                # Evaluate a rotating held-out validation minibatch after the update.
                vi = val_batch_tensors[(total_steps - 1) % len(val_batch_tensors)]
                step_prior_nll = joint_prior_nll(Xva[vi], yva[vi], phi,
                                                 args.jitter).item()
                # Report physical hyperparameters at the post-update iterate.
                step_variance, step_ell, step_r = torch.exp(phi).tolist()
                step_sigma = math.sqrt(step_variance)
                log_step = print if args.no_progress else tqdm.write
                log_step(f"Epoch {epoch}/{args.epochs} | step {total_steps} "
                           f"(batch {len(norms)}/{len(batches)}) | "
                           f"train-NLL={batch_loss.item():.6f} | "
                           f"val-prior-NLL={step_prior_nll:.6f} | "
                           f"grad_norm={norms[-1]:.6g} | "
                           f"clipped={args.clip_norm is not None and norms[-1] > args.clip_norm} | "
                           f"noise_SD={noise_sd:.6g} | "
                           f"sigma={step_sigma:.6g} ell={step_ell:.6g} r={step_r:.6g}",
                           file=sys.stdout)
            if not bool(torch.isfinite(phi).all().item()):
                raise FloatingPointError('Nonfinite log-hyperparameters; reduce --learning-rate')
        progress.close()
        train_loss = train_loss_sum / train_observations
        #print(f"Epoch {epoch}/{args.epochs}: evaluating validation NLL (exact full-training GP)...", flush=True)
        # Weighted mean of joint prior NLL across the fixed validation batches.
        val_joint_sum = 0.0
        for vi in val_batch_tensors:
            val_joint_sum += (joint_prior_nll(Xva[vi], yva[vi], phi,
                                               args.jitter).item() * len(vi))
        val_joint = val_joint_sum / len(yva)
        prior, predictive = validation_nll(Xtr, ytr, Xva, yva, phi,
                                           args.jitter, args.prediction_chunk)
        variance, ell, r = torch.exp(phi).tolist()
        row = dict(epoch=epoch, batches=len(norms), total_gradient_steps=total_steps,
                   clipped_batches=clipped_batches, clipped_fraction=clipped_batches/len(norms),
                   noise_sd=noise_sd, clip_norm=args.clip_norm, grad_norm_min=min(norms),
                   grad_norm_max=max(norms), grad_norm_mean=float(np.mean(norms)),
                   train_nll=train_loss, validation_joint_prior_nll=val_joint,
                   prior_nll=prior, predictive_nll=predictive,
                   sigma=math.sqrt(variance), ell=ell, r=r,
                   seconds=time.perf_counter()-start)
        history.append(row)
        print(f"Epoch {epoch:3d}/{args.epochs} | step={total_steps} | grad norm min={row['grad_norm_min']:.6g} "
              f"max={row['grad_norm_max']:.6g} mean={row['grad_norm_mean']:.6g} "
              f"| clipped={100*clipped_batches/len(norms):.1f}%"
              f"| train-NLL={train_loss:.6f} val-prior-NLL={val_joint:.6f} "
              f"val-pred-NLL={predictive:.6f} "
              f"| sigma={row['sigma']:.5g} ell={ell:.5g} r={r:.5g} "
              f"| {row['seconds']:.1f}s", flush=True)
        pd.DataFrame(history).to_csv(args.out_history, index=False)
    print(f'Saved {args.out_history}', flush=True)

    final = history[-1]
    result = {
        'hyperparameters': {name: final[name] for name in ('ell', 'r', 'sigma')},
        'privacy': 'non-private',
        'n': len(train),
        'n_train': len(train),
        'n_validation': len(val),
        'n_eligible': len(y),
        'all_train': False,
        'validation_fraction': args.val_frac,
        'split_seed': args.seed,
        'epochs': args.epochs,
        'steps': total_steps,
        'log_price_offset': center,
        'response_bound_M_Y': 1.0,
        'segment': args.segment,
        'normalisation_bounds': bounds,
        'coordinate_type': coordinate_type,
        'gp_kernel': 'exp',
        'jitter': args.jitter,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Saved non-private hyperparams to {args.out}', flush=True)

if __name__ == '__main__':
    main()
