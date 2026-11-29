"""Compute Appendix C.2 conditions from explicitly supplied structural curves.

Input columns: capability, ell, sigma, r, u; optional family/benchmark group IDs.
Derivative method must be selected. `supplied` additionally requires ell_prime,
sigma_prime, r_prime, u_prime. This does not fit structural parameters from the
descriptive proxies or manufacture an empirical zero crossing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from analysis.jsonutil import dumps_strict


def crossings(x, values):
    """Discrete sign-transition brackets; exact zero plateaus stay intervals."""
    x, values = np.asarray(x, dtype=float), np.asarray(values, dtype=float)
    if (x.ndim != 1 or values.shape != x.shape or len(x) < 1
            or not np.isfinite(x).all() or not np.isfinite(values).all()
            or (x[1:] <= x[:-1]).any()):
        raise ValueError('crossings require finite values and an increasing capability grid')
    nonzero = np.flatnonzero(values != 0)
    found = []
    for left,right in zip(nonzero[:-1],nonzero[1:]):
        if np.sign(values[left]) == np.sign(values[right]):
            continue
        zero_plateau = right-left > 1
        scale = max(abs(values[left]), abs(values[right]))
        weight = abs(values[left]/scale) / (abs(values[left]/scale)+abs(values[right]/scale))
        location = (float(x[left+1]) if right-left==2 else None) if zero_plateau else float(
            (1-weight)*x[left] + weight*x[right])
        found.append(dict(direction='positive_to_negative' if values[left]>0 else 'negative_to_positive',
            bracket=[float(x[left]),float(x[right])],location=location,
            location_method='observed_zero' if right-left==2 else
                ('zero_plateau' if zero_plateau else 'linear_interpolation'),
            zero_interval=[float(x[left+1]),float(x[right-1])] if zero_plateau else None))
    return dict(transitions=found,
        unique_positive_to_negative=len(found)==1 and found[0]['direction']=='positive_to_negative',
        all_zero=bool(np.all(values==0)),boundary_zero=bool(values[0]==0 or values[-1]==0))


def evaluate_curve(frame, *, b, d, derivative_method):
    if not np.isfinite([b,d]).all() or b<=0 or d<=0 or b+d>1+1e-12:
        raise ValueError('mixture probabilities require b>0, d>0, b+d<=1')
    data=frame.sort_values('capability').copy()
    cols=['capability','ell','sigma','r','u']
    if len(data)<3 or not np.isfinite(data[cols].to_numpy(dtype=float)).all():
        raise ValueError('at least three finite capability points required')
    x=data.capability.to_numpy(dtype=float)
    if (x[1:]<=x[:-1]).any():
        raise ValueError('capability must be strictly increasing without duplicate points')
    ell,sigma,r,u=(data[c].to_numpy(dtype=float) for c in cols[1:])
    if (ell<=0).any() or (ell>1).any() or (r<=0).any() or any(((v<0)|(v>=1)).any() for v in (sigma,u)):
        raise ValueError('require 0<ell<=1, r>0, and 0<=sigma,u<1')
    if derivative_method=='supplied':
        derivatives=[data[c+'_prime'].to_numpy(dtype=float) for c in cols[1:]]
        if not np.isfinite(derivatives).all():
            raise ValueError('supplied derivatives must be finite')
    elif derivative_method=='finite_difference':
        derivatives=[np.gradient(data[c].to_numpy(dtype=float),x,edge_order=2) for c in cols[1:]]
    else:
        raise ValueError('choose supplied or finite_difference derivatives')
    le,si,re,ue=derivatives
    for col,value in zip(cols[1:],derivatives):
        data[col+'_prime']=value
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        data['necessity_condition']=le/ell-si/(1-sigma)-d*si/(b+d*sigma)
        data['instability_condition']=re/r-ue/(1-u)
    if not np.isfinite(data[['necessity_condition', 'instability_condition']]).all().all():
        raise ValueError('derived single-crossing conditions must be finite')
    log_baseline = np.log(b+d*sigma)
    log_increment = np.log(d)+np.log(ell)+np.log1p(-sigma)
    data['implied_necessity']=np.logaddexp(log_baseline,log_increment)-log_baseline
    data['instability_shape_factor']=r*(1-u)
    # c_lambda is not supplied; shape factor is not relabelled as measured JS.
    report=dict(b=float(b),d=float(d),derivative_method=derivative_method,
        increasing_components_on_grid={c:bool((np.diff(data[c])>=0).all()) for c in cols[1:]},
        derivative_nonnegative_on_grid={c:bool((der>=0).all()) for c,der in zip(cols[1:],derivatives)},
        necessity=crossings(x,data.necessity_condition.to_numpy()),
        instability=crossings(x,data.instability_condition.to_numpy()),
        scope='Diagnostics on supplied finite curves; a grid crossing is not a proof of a unique continuous crossing.')
    return data,report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True);p.add_argument('--out',required=True)
    p.add_argument('--b',type=float,required=True);p.add_argument('--d',type=float,required=True)
    p.add_argument('--derivative-method',choices=('supplied','finite_difference'),required=True)
    a=p.parse_args(argv)
    data=pd.read_csv(a.input)
    groups=[c for c in ('family','benchmark') if c in data]
    grouped=data.groupby(groups,dropna=False) if groups else [((),data)]
    frames,reports=[],[]
    for _,frame in grouped:
        curve,report=evaluate_curve(frame,b=a.b,d=a.d,derivative_method=a.derivative_method)
        report.update({c:str(frame.iloc[0][c]) for c in groups})
        frames.append(curve);reports.append(report)
    if not frames:
        raise ValueError('no supplied structural curves')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    pd.concat(frames,ignore_index=True).to_csv(out/'conditions.csv',index=False)
    (out/'crossings.json').write_text(dumps_strict(reports)+'\n')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
