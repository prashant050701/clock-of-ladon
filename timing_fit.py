import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).parent
data = pd.read_csv(HERE / 'data' / 'eclipse_times.csv')
TREF = 2800.0
BASE_T0 = 2826.509213751106
BASE_PERIOD = 2.527862223279116
T = data.tmid.to_numpy(float)
EP = data.epoch.to_numpy(float)
KB = (data.kind == 'B').to_numpy(float)
SP = (data.author.str.upper() != 'QLP').to_numpy(int)
ERR = data.err.to_numpy(float)*1440
Y = (T-BASE_T0-BASE_PERIOD*EP)*1440
SECTORS, SG = np.unique(data.sector, return_inverse=True)
FIXED = np.column_stack([np.ones(len(data)), EP/100, KB, SP])
BOUNDS = [(-4, 4), (0, .90), (None, None), (np.log(.009), np.log(72)), (np.log(.009), np.log(72))]
SEED = [-0.10743307009420278, 0.7557710340312007, 4.738274931756509, 0.8473910202034484, 1.0408631050544872]


def kepler(mean, e):
    m = (np.asarray(mean)+np.pi) % (2*np.pi)-np.pi
    E = np.where(e < .8, m+e*np.sin(m), np.where(m >= 0, np.pi, -np.pi))
    for _ in range(50):
        step = (E-e*np.sin(E)-m)/(1-e*np.cos(E))
        E -= step
        if np.max(np.abs(step), initial=0) < 1e-12:
            break
    return E


def profile(q, multiplicity=None):
    P = 420+10*q[0]
    E = kepler(q[2]+2*np.pi*(T-TREF)/P, q[1])
    X = np.column_stack([FIXED, np.cos(E), np.sin(E)])
    var = ERR**2+np.exp(2*np.array(q[3:5]))[SP]
    counts = np.ones(len(T)) if multiplicity is None else multiplicity[SG]
    weights = counts/var
    active = weights > 0
    root = np.sqrt(weights[active])
    beta, _, rank, _ = np.linalg.lstsq(X[active]*root[:, None], Y[active]*root, rcond=None)
    if rank != X.shape[1]:
        return np.inf, beta
    residual = Y-X@beta
    return float(.5*np.sum(counts*(residual**2/var+np.log(2*np.pi*var)))), beta


def fit(seed, multiplicity=None):
    r = minimize(lambda q: profile(q, multiplicity)[0], np.asarray(seed), method='L-BFGS-B', bounds=BOUNDS,
                 options={'maxiter': 700, 'ftol': 1e-11, 'gtol': 2e-5, 'finite_diff_rel_step': 2e-6, 'maxls': 40})
    nll, beta = profile(r.x, multiplicity)
    q = r.x
    return dict(q=q.tolist(), nll=nll, success=bool(r.success),
                period_d=float(420+10*q[0]), e_shape=float(q[1]),
                amplitude_half_range_min=float(np.hypot(*beta[-2:])),
                pipeline_offset_min=float(beta[3]),
                odd_even_offset_d=float(beta[2]/1440),
                T0_BTJD=float(BASE_T0+beta[0]/1440),
                halfperiod_d=float(BASE_PERIOD+beta[1]/144000),
                jitter_QLP_min=float(np.exp(q[3])), jitter_SPOC_min=float(np.exp(q[4])))


def bootstrap(task):
    index, best_q = task
    rng = np.random.default_rng(960000+index)
    counts = np.bincount(rng.integers(0, len(SECTORS), len(SECTORS)), minlength=len(SECTORS))
    seed = np.array(best_q)
    seeds = [seed]
    for e, phase in ((.4, .6), (.85, -.6)):
        q = seed.copy()
        q[0] = np.clip(q[0]+rng.normal(0, .3), -3.8, 3.8)
        q[1] = e
        q[2] += phase
        seeds.append(q)
    return min((fit(s, counts) for s in seeds), key=lambda r: r['nll'])


if __name__ == '__main__':
    nboot = int(sys.argv[1]) if sys.argv[1:] else 2000
    seeds = [SEED] + [[(P-420)/10, .5, SEED[2]+offset, np.log(2.4), np.log(3)]
                      for P in (400, 418, 440) for offset in (0, np.pi)]
    best = min((fit(q) for q in seeds), key=lambda r: r['nll'])
    print('FIT', json.dumps(best), flush=True)
    with ProcessPoolExecutor() as pool:
        boot = list(pool.map(bootstrap, [(i, best['q']) for i in range(nboot)]))
    summary = {k: dict(best=best[k], p16=float(np.percentile(a, 16)), p50=float(np.percentile(a, 50)),
                       p84=float(np.percentile(a, 84)))
               for k in ('period_d', 'amplitude_half_range_min', 'T0_BTJD', 'halfperiod_d',
                         'odd_even_offset_d', 'pipeline_offset_min')
               for a in [np.array([r[k] for r in boot])]}
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'timing_fit.json').write_text(json.dumps(dict(best=best, nboot=nboot, bootstrap=summary), indent=2) + '\n')
    print(json.dumps(summary, indent=1))
