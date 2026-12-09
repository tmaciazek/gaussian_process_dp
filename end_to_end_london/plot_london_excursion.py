#!/usr/bin/env python3
"""Compare London GP excursion sets in successive rounds of posterior draws.

Each figure shows two fresh posterior paths by default. Close the figure to
advance, or press Escape to stop. Use --rounds to set the number of figures.
With --no-show the default is one saved figure. Later rounds add a numbered
suffix to their figure, path contours, and summary files.

This is a RESEARCH DIAGNOSTIC, not a DP-safe release: selecting C using private
training labels, displaying raw transaction markers, and reporting IoU disclose
unaccounted information. A separate path release must account for every draw
it releases across rounds.
Dependencies: numpy, pandas, scipy, matplotlib; optional torch for MPS/CUDA.
"""
import argparse
from itertools import count
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular, cholesky
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from matplotlib.collections import PathCollection

PPD_COLUMNS = ['transaction_id','price','date','postcode','property_type','new_build',
               'tenure','paon','saon','street','locality','town_city','district',
               'county','ppd_category','record_status']

def load_transactions(ppd, postcode_lookup, segment):
    cols = [0,1,2,3,4,5,6,11,12,13,14,15]
    df = pd.read_csv(ppd, header=None, names=[PPD_COLUMNS[i] for i in cols],
                     usecols=cols, dtype='string', low_memory=False)
    for c in ['property_type','new_build','tenure','county','ppd_category','record_status']:
        df[c] = df[c].str.upper().str.strip()
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    keep = ((df.county == 'GREATER LONDON') & (df.record_status == 'A') &
            (df.ppd_category == 'A') & df.postcode.notna() & (df.price > 0))
    if segment == 'existing-leasehold-flats':
        keep &= ((df.property_type == 'F') & (df.new_build == 'N') & (df.tenure == 'L'))
    else:
        keep &= (df.property_type != 'O')
    df = df.loc[keep, ['postcode','price']].copy()
    def key(series):
        return series.astype('string').str.upper().str.replace(r'\s+', '', regex=True).str.strip()
    df['key'] = key(df.postcode)
    cols = list(pd.read_csv(postcode_lookup, nrows=0).columns)
    def get(names, pattern):
        lut = {c.lower(): c for c in cols}
        return next((lut[n.lower()] for n in names if n.lower() in lut), None) or next((c for c in cols if re.search(pattern,c,re.I)),None)
    pc = get(['pcds','pcd','pcd2','postcode'],r'^pcd|post')
    east = get(['oseast1m','easting','eastings'],r'east')
    north = get(['osnrth1m','northing','northings'],r'north')
    if not all([pc,east,north]):
        raise ValueError('Expected BNG postcode/easting/northing columns in postcode lookup')
    loc = pd.read_csv(postcode_lookup,usecols=[pc,east,north],dtype='string')
    loc.columns=['postcode','x','y']
    loc['key']=key(loc.postcode)
    loc['x']=pd.to_numeric(loc.x,errors='coerce')
    loc['y']=pd.to_numeric(loc.y,errors='coerce')
    loc=loc.dropna(subset=['key','x','y']).drop_duplicates('key')
    df=df.merge(loc[['key','x','y']],on='key',how='inner')
    return df[['x','y']].to_numpy(float), np.log(df.price.to_numpy(float))

def normalize(X,bounds):
    lo=np.array([bounds['xmin'],bounds['ymin']]); hi=np.array([bounds['xmax'],bounds['ymax']])
    return np.clip((X-lo)/(hi-lo),0,1)

def kernel(X,Z,ell):
    return np.exp(-cdist(X,Z)/ell)

class GP:
    """Exact repeated-coordinate reduction; unit signal variance GP, y scaled by sigma."""
    def __init__(self,X,y,hp,backend,jitter,block):
        self.ell=float(hp['ell']); self.r=float(hp['r']); self.sigma=float(hp['sigma'])
        self.backend=backend; self.block=block
        self.X, inverse, counts=np.unique(X,axis=0,return_inverse=True,return_counts=True)
        means=np.bincount(inverse,weights=y)/counts
        self.n=len(self.X)
        self.torch=None
        print(f'[GP] {len(X):,} records, {self.n:,} unique locations, backend={backend}, '
              f'factor matrix ~{self.n*self.n*(4 if backend=="mps" else 8)/2**30:.2f} GiB',flush=True)
        diag=(self.r**2+jitter)/counts
        if backend=='scipy':
            K=np.empty((self.n,self.n),order='F')
            for j in range(0,self.n,block):
                K[:,j:j+block]=kernel(self.X,self.X[j:j+block],self.ell)
            K[np.diag_indices(self.n)]+=diag
            self.L=cholesky(K,lower=True,overwrite_a=True,check_finite=False)
            del K
            self.alpha=cho_solve((self.L,True),means/self.sigma,check_finite=False)
        else:
            import torch
            self.torch=torch
            device='cpu' if backend=='torch-cpu' else backend
            if backend=='mps' and not torch.backends.mps.is_available():
                raise RuntimeError('MPS unavailable')
            if backend=='cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable')
            self.device=device
            dtype=torch.float32 if backend=='mps' else torch.float64
            self.dtype=dtype
            K=torch.empty((self.n,self.n),device=device,dtype=dtype)
            with torch.no_grad():
                for j in range(0,self.n,block):
                    K[:,j:j+block]=torch.as_tensor(kernel(self.X,self.X[j:j+block],self.ell),device=device,dtype=dtype)
                K.diagonal().add_(torch.as_tensor(diag,device=device,dtype=dtype))
                self.L=torch.linalg.cholesky(K)
                del K
                self.alpha=torch.cholesky_solve(torch.as_tensor(means/self.sigma,device=device,dtype=dtype)[:,None],self.L)[:,0]
    def cross(self,Z):
        K=kernel(self.X,Z,self.ell)
        if self.torch is None:
            return K.T@self.alpha, solve_triangular(self.L,K,lower=True,check_finite=False)
        torch=self.torch
        with torch.no_grad():
            K=torch.as_tensor(K,device=self.device,dtype=self.dtype)
            mu=K.T@self.alpha
            v=torch.linalg.solve_triangular(self.L,K,upper=False)
            return mu.cpu().numpy(),v.cpu().numpy()
    def moments(self,Z,chunk):
        mu=np.empty(len(Z)); var=np.empty(len(Z))
        for j in range(0,len(Z),chunk):
            a,v=self.cross(Z[j:j+chunk]); n=len(a)
            mu[j:j+n]=self.sigma*a
            var[j:j+n]=self.sigma**2*np.maximum(1-np.sum(v*v,axis=0),1e-10)
        return mu,var
    def path_factor(self,Z,chunk,path_jitter):
        mu=np.empty(len(Z)); V=np.empty((self.n,len(Z)),dtype=np.float32 if self.backend=='mps' else np.float64)
        for j in range(0,len(Z),chunk):
            a,v=self.cross(Z[j:j+chunk]); mu[j:j+len(a)]=a; V[:,j:j+len(a)]=v
        cov=kernel(Z,Z,self.ell)-V.T@V
        cov=(cov+cov.T)*0.5
        for multiplier in [1,10,100,1000,10000]:
            try:
                L=cholesky(cov+np.eye(len(Z))*path_jitter*multiplier,lower=True,check_finite=False)
                break
            except np.linalg.LinAlgError:
                continue
        else:
            raise np.linalg.LinAlgError('Posterior path covariance not positive definite')
        return mu, L

    def paths(self,Z,chunk,seed,path_jitter,n_paths):
        mu, L = self.path_factor(Z,chunk,path_jitter)
        return draw_paths(mu,L,self.sigma,np.random.default_rng(seed),n_paths)


def draw_paths(mu, factor, sigma, rng, n_paths):
    return sigma*(mu[:, None] + factor @ rng.standard_normal((len(mu), n_paths)))

def best_cutoff(prob,labels):
    """Exact IoU maximiser among all distinct posterior probabilities (no C grid search)."""
    order=np.argsort(-prob,kind='stable')
    p=prob[order]; y=labels[order].astype(bool)
    ends=np.r_[np.flatnonzero(np.diff(p)!=0),len(p)-1]
    tp=np.cumsum(y)[ends]; selected=ends+1
    denom=y.sum()+selected-tp
    scores=np.divide(tp,denom,out=np.ones(len(tp),dtype=float),where=denom>0)
    # Also allow an empty excursion set.
    empty_score=1.0 if y.sum()==0 else 0.0
    i=int(np.argmax(scores))
    if empty_score>scores[i]:
        return 1.0,empty_score
    return float(p[ends[i]]),float(scores[i])

def grid_iou(field,Xgrid,shape,X,labels,cutoff):
    ny,nx=shape
    coords=Xgrid.reshape(ny,nx,2)
    interp=RegularGridInterpolator((coords[:,0,1],coords[0,:,0]),field,bounds_error=False,fill_value=None)
    pred=interp(X[:,[1,0]])>=cutoff
    inter=np.count_nonzero(pred&labels)
    union=np.count_nonzero(pred|labels)
    return float(inter/union) if union else 1.0


def round_output(path, round_number):
    if round_number == 1:
        return path
    path = Path(path)
    return str(path.with_name(f"{path.stem}_round{round_number:03d}{path.suffix}"))


def plot_round(pred_xy, prob, cutoff, path_xy, paths, Xorig, labels, args):
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    marker_handles = []
    if not args.no_training_points:
        triangles = ax.scatter(
            Xorig[~labels, 0], Xorig[~labels, 1], s=args.triangle_size, marker='v',
            facecolors='tab:blue', edgecolors='none', linewidths=0,
            alpha=args.triangle_alpha, zorder=1, label="transactions below £414k",
        )
        dots = ax.scatter(
            Xorig[labels, 0], Xorig[labels, 1], s=args.dot_size, marker='.',
            c='tab:orange', edgecolors='none', linewidths=0,
            alpha=args.dot_alpha, zorder=1, label="transactions above £414k",
        )
        marker_handles = [dots, triangles]

    def contour(xy, field, level, color, style, width):
        if not np.nanmin(field) < level < np.nanmax(field):
            print(f'WARNING: no contour at {level:g} for {color}', flush=True)
            return []
        cs = ax.contour(*xy, field, levels=[level], colors=[color], linestyles=style, linewidths=width)
        return [seg for seg in cs.allsegs[0] if len(seg)]

    black = contour(pred_xy, prob, cutoff, 'black', 'solid', 1.8)
    handles = [Line2D([0], [0], color='black', lw=1.8,
                      label=f'Non-private boundary')]
    path_colors = ['#C00080', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown']
    path_segments = []
    for j in range(paths.shape[-1]):
        color = path_colors[j % len(path_colors)]
        path_segments.append(contour(path_xy, paths[:, :, j], 0, color, 'dashed', 2.2))
        handles.append(Line2D([0], [0], color=color, lw=2.2, ls='--',
                              label=f'Private path {j + 1}'))
    ax.set_xlim(510000, 550000)
    ax.set_ylim(165000, 192500)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('British National Grid easting', fontsize=15)
    ax.set_ylabel('British National Grid northing', fontsize=15)

    leg = ax.legend(
        handles=handles + marker_handles,
        loc='upper right',
        framealpha=1.0,
        facecolor='white'
    )

    for handle in leg.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_alpha(0.8)
            handle.set_sizes([40])

    ax.grid(alpha=.15)
    fig.tight_layout()
    return fig, black, path_segments


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppd',required=True)
    p.add_argument('--postcode-lookup',required=True)
    p.add_argument('--public-json',default='public_calibration_data.json')
    p.add_argument('--nonprivate-json',default='london_non_private_hyperparams.json')
    p.add_argument('--private-json',default='london_dp_sgd.json')
    p.add_argument('--gp-backend',choices=['scipy','mps','cuda','torch-cpu'],default='scipy')
    p.add_argument('--kernel-block-size',type=int,default=256)
    p.add_argument('--chunk-size',type=int,default=256)
    p.add_argument('--pred-grid-size',type=int,default=160)
    p.add_argument('--path-grid-size',type=int,default=60)
    p.add_argument('--seed','--path-seed',dest='seed',type=int,default=123,
                   help='Random seed for posterior sample paths (default: 123)')
    p.add_argument('--n-sample-paths','--L',dest='n_sample_paths',type=int,default=2,
                   help='Number of fresh posterior paths per figure (default 2)')
    p.add_argument('--rounds','--n-rounds',type=int,
                   help='Number of figures (default: repeat interactively, one with --no-show)')
    p.add_argument('--jitter',type=float,default=1e-8)
    p.add_argument('--path-jitter',type=float,default=1e-7)
    p.add_argument('--smooth-nonprivate-sigma',type=float,default=0.5)
    p.add_argument('--smooth-path-sigma',type=float,default=0.75)
    p.add_argument('--out-figure',default='london_private_mean_excursion.png')
    p.add_argument('--out-nonprivate-boundary',default='london_nonprivate_boundary.csv')
    p.add_argument('--out-private-boundary',default='london_private_path_boundary.csv')
    p.add_argument('--out-summary',default='london_private_mean_excursion_summary.json')
    p.add_argument('--no-training-points',action='store_true',help='Hide transaction dots and triangles')
    p.add_argument('--dot-size',type=float,default=15,help='Dot area in points squared (default 10)')
    p.add_argument('--dot-alpha',type=float,default=0.15,help='Dot opacity from 0 to 1 (default 0.2)')
    p.add_argument('--triangle-size',type=float,default=5,help='Triangle area in points squared (default 16)')
    p.add_argument('--triangle-alpha',type=float,default=0.2,help='Triangle opacity from 0 to 1 (default 0.35)')
    p.add_argument('--no-show',action='store_true')
    args=p.parse_args()
    if args.no_show: plt.switch_backend('Agg')
    for marker, size, alpha in [('dot', args.dot_size, args.dot_alpha),
                                ('triangle', args.triangle_size, args.triangle_alpha)]:
        if not math.isfinite(size) or size <= 0 or not 0 <= alpha <= 1:
            p.error(f'--{marker}-size must be positive and finite and --{marker}-alpha must be between 0 and 1')
    if args.n_sample_paths < 1:
        p.error('--n-sample-paths must be positive')
    if args.rounds is not None and args.rounds < 1:
        p.error('--rounds must be positive')
    if min(args.pred_grid_size,args.path_grid_size)<2 or args.chunk_size<1 or args.kernel_block_size<1:
        p.error('Grid sizes must be >=2 and block sizes positive')
    with open(args.public_json) as f: pub=json.load(f)
    with open(args.nonprivate_json) as f: non=json.load(f)
    with open(args.private_json) as f: priv=json.load(f)
    if len({pub['segment'],non['segment'],priv['segment']})!=1:
        raise ValueError('JSON segment mismatch')
    if len({pub['coordinate_type'],non['coordinate_type'],priv['coordinate_type']})!=1 or pub['coordinate_type']!='bng':
        raise ValueError('Expected matching BNG coordinates')
    if non.get('gp_kernel')!='exp' or priv.get('gp_kernel')!='exp':
        raise ValueError('This script implements the exponential kernel only')
    if pub['normalisation_bounds']!=priv['normalisation_bounds']:
        raise ValueError('Private fit bounds do not match public calibration')
    threshold=float(priv['threshold']); private_center=float(priv['private_center'])
    mean_log_price=threshold+private_center
    print(f'Private log-price centre = {threshold:.9g} + ({private_center:.9g}) = {mean_log_price:.9g}',flush=True)
    Xorig,logprice=load_transactions(args.ppd,args.postcode_lookup,pub['segment'])
    if priv.get('n_train') is not None and len(logprice)!=priv['n_train']:
        raise ValueError(f'Transaction count {len(logprice)} does not match private training n={priv["n_train"]}')
    X=normalize(Xorig,pub['normalisation_bounds'])
    yraw=logprice-mean_log_price
    y=np.clip(yraw,-float(priv['response_bound_M_Y']),float(priv['response_bound_M_Y']))
    labels=yraw>0
    print(f'Training all {len(y):,} transactions; clipped {np.mean(y!=yraw):.2%}; positive labels {labels.mean():.2%}',flush=True)
    def makegrid(size):
        b=pub['normalisation_bounds']
        gx=np.linspace(b['xmin'],b['xmax'],size); gy=np.linspace(b['ymin'],b['ymax'],size)
        XX,YY=np.meshgrid(gx,gy)
        orig=np.column_stack((XX.ravel(),YY.ravel()))
        return XX,YY,normalize(orig,b)
    XX,YY,Xgrid=makegrid(args.pred_grid_size)
    PX,PY,Xpath=makegrid(args.path_grid_size)
    start=time.perf_counter()
    print('Fitting non-private hyperparameters to all centred/clipped responses...',flush=True)
    gp=GP(X,y,non['hyperparameters'],args.gp_backend,args.jitter,args.kernel_block_size)
    mu,var=gp.moments(Xgrid,args.chunk_size)
    prob=ndtr(mu/np.sqrt(var)).reshape(XX.shape)
    if args.smooth_nonprivate_sigma>0:
        prob=gaussian_filter(prob,args.smooth_nonprivate_sigma,mode='nearest')
    # Select C on the exact same (possibly smoothed, interpolated) field shown in the map.
    coords=Xgrid.reshape(XX.shape+(2,))
    interpolator=RegularGridInterpolator((coords[:,0,1],coords[0,:,0]),prob,
                                         bounds_error=False,fill_value=None)
    ptrain=interpolator(X[:,[1,0]])
    C,fit_iou=best_cutoff(ptrain,labels)
    print(f'Optimal plotted-field training IoU cutoff C={C:.9g}, IoU={fit_iou:.6f}',flush=True)
    del gp
    print('Fitting private hyperparameters and factoring the path covariance...',flush=True)
    gp=GP(X,y,priv['hyperparameters'],args.gp_backend,args.jitter,args.kernel_block_size)
    path_mean, path_factor = gp.path_factor(Xpath,args.chunk_size,args.path_jitter)
    path_sigma = gp.sigma
    del gp
    rng = np.random.default_rng(args.seed)
    shown_iou = grid_iou(prob,Xgrid,XX.shape,X,labels,C)
    base_summary = dict(
        private_mean_log_price=mean_log_price, threshold=threshold, private_center=private_center,
        training_n=len(y), training_positive_fraction=float(labels.mean()),
        training_clipped_fraction=float(np.mean(y!=yraw)),
        nonprivate_probability_cutoff=C, nonprivate_training_location_iou=fit_iou,
        nonprivate_display_grid_iou=shown_iou, n_sample_paths=args.n_sample_paths,
        nonprivate_hyperparameters=non['hyperparameters'], private_hyperparameters=priv['hyperparameters'],
        coordinate_bounds=pub['normalisation_bounds'], diagnostic_only_not_dp=True,
        caveat='C fitted to private training labels and diagnostic IoUs are not DP; release only separately accounted outputs.',
        path_seed=args.seed,
    )

    rounds = args.rounds if args.rounds is not None else (1 if args.no_show else None)
    round_numbers = count(1) if rounds is None else range(1, rounds + 1)
    stop_requested = False

    def stop_on_escape(event):
        nonlocal stop_requested
        if event.key == 'escape':
            stop_requested = True
            plt.close(event.canvas.figure)

    if not args.no_show and (rounds is None or rounds > 1):
        print('Close the figure for the next round, or press Escape to stop.', flush=True)
    try:
        for round_number in round_numbers:
            print(f'Round {round_number}: drawing {args.n_sample_paths} posterior paths...', flush=True)
            paths = draw_paths(path_mean, path_factor, path_sigma, rng, args.n_sample_paths)
            paths = paths.reshape(PX.shape + (args.n_sample_paths,))
            if args.smooth_path_sigma > 0:
                for j in range(args.n_sample_paths):
                    paths[:, :, j] = gaussian_filter(paths[:, :, j],args.smooth_path_sigma,mode='nearest')

            figure_path = round_output(args.out_figure, round_number)
            private_path = round_output(args.out_private_boundary, round_number)
            summary_path = round_output(args.out_summary, round_number)
            fig, black, path_segments = plot_round((XX, YY), prob, C, (PX, PY), paths, Xorig, labels, args)
            try:
                fig.savefig(figure_path,dpi=250,bbox_inches='tight')
                if round_number == 1:
                    rows = [(j,float(x),float(y)) for j,seg in enumerate(black) for x,y in seg]
                    pd.DataFrame(rows,columns=['segment','x','y']).to_csv(args.out_nonprivate_boundary,index=False)
                private_rows = [(j,k,float(x),float(y)) for j,segs in enumerate(path_segments,1)
                                for k,seg in enumerate(segs) for x,y in seg]
                pd.DataFrame(private_rows,columns=['path','segment','x','y']).to_csv(private_path,index=False)
                path_ious = [grid_iou(paths[:,:,j],Xpath,PX.shape,X,labels,0)
                             for j in range(args.n_sample_paths)]
                summary = dict(
                    base_summary, round=round_number, cumulative_path_draws=round_number*args.n_sample_paths,
                    private_display_path_ious=path_ious, elapsed_seconds=time.perf_counter()-start,
                    outputs=dict(figure=figure_path, nonprivate_boundary=args.out_nonprivate_boundary,
                                 private_boundary=private_path),
                )
                with open(summary_path,'w') as f:
                    json.dump(summary,f,indent=2)
                print(f'Saved {figure_path}, boundaries, and {summary_path}',flush=True)
                print(f'IoU: fitted non-private={fit_iou:.5f}; displayed non-private={shown_iou:.5f}; '
                      f'private paths={path_ious} (diagnostics only)',flush=True)
                if not args.no_show:
                    fig.canvas.mpl_connect('key_press_event', stop_on_escape)
                    plt.show(block=True)
                    if stop_requested:
                        break
                    if rounds is None and plt.fignum_exists(fig.number):
                        # A noninteractive backend can return immediately from show().
                        print('The figure did not close interactively. Use --no-show --rounds N for batch export.',
                              flush=True)
                        break
            finally:
                plt.close(fig)
    except KeyboardInterrupt:
        print('\nStopped plotting.', flush=True)

if __name__=='__main__':
    main()
