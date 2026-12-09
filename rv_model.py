from pathlib import Path

import numpy as np
from scipy.constants import G

HERE = Path(__file__).parent
T_REF = 2461000.0
SPLIT_JD = 2461030.0
M_SUN_KG = 1.988409870698051e30
AU_M = 149597870700.0
FMASS_FACTOR = 86400.0 * 1000.0**3 / (2.0 * np.pi * G * M_SUN_KG)
ASINI_FACTOR = 86400.0 * 1000.0 / (2.0 * np.pi * AU_M)
PHYSICAL_NAMES = ['period_d', 'eccentricity', 'K_kms', 'gamma_kms',
                  'white_2025_kms', 'white_2026_kms', 'night_kms',
                  'mass_function_msun', 'a_A_sini_AU', 'omega_rad',
                  't_periastron_near_2461150_JD']


def load_data():
    time, velocity, quoted = np.loadtxt(HERE / 'data' / 'rv_pst1.csv', delimiter=',', skiprows=1).T
    nights, inverse = np.unique(np.floor(time).astype(int), return_inverse=True)
    batch = (time >= SPLIT_JD).astype(int)
    membership = np.eye(len(nights))[inverse]
    night_batch = np.array([batch[inverse == i][0] for i in range(len(nights))])
    return dict(time=time, velocity=velocity, quoted=quoted, nights=nights,
                night_index=inverse, batch=batch, membership=membership,
                counts=membership.sum(axis=0), night_batch=night_batch)


def eccentric_anomaly(mean, ecc):
    mean = (np.asarray(mean) + np.pi) % (2 * np.pi) - np.pi
    ecc = np.broadcast_to(ecc, mean.shape)
    E = np.where(ecc < 0.8, mean + ecc*np.sin(mean),
                 np.where(mean >= 0, np.pi, -np.pi))
    for _ in range(60):
        step = (E - ecc*np.sin(E) - mean)/(1 - ecc*np.cos(E))
        E -= step
        if np.max(np.abs(step), initial=0) < 2e-13:
            break
    if np.max(np.abs(E-ecc*np.sin(E)-mean), initial=0) > 1e-10:
        raise FloatingPointError('Kepler solver failed')
    return E


def orbit(theta, time):
    theta = np.atleast_2d(theta)
    P, longitude, h, k, logK, gamma = theta[:, :6].T
    ecc = h*h+k*k
    omega = np.arctan2(k, h)
    mean = longitude[:, None]-omega[:, None]+2*np.pi*(time[None, :]-T_REF)/P[:, None]
    E = eccentric_anomaly(mean, ecc[:, None])
    den = 1-ecc[:, None]*np.cos(E)
    cosnu = (np.cos(E)-ecc[:, None])/den
    sinnu = np.sqrt(1-ecc[:, None]**2)*np.sin(E)/den
    return gamma[:, None]+np.exp(logK)[:, None]*(
        (cosnu+ecc[:, None])*np.cos(omega)[:, None]-sinnu*np.sin(omega)[:, None])


def physical(theta):
    a = np.asarray(theta)
    p, longitude, h, k, logK, gamma = np.moveaxis(a[..., :6], -1, 0)
    ecc = h*h+k*k
    omega = np.arctan2(k, h)
    K = np.exp(logK)
    sigmas = np.exp(a[..., 6:9])
    fm = FMASS_FACTOR*p*K**3*(1-ecc**2)**1.5
    asi = ASINI_FACTOR*p*K*np.sqrt(1-ecc**2)
    tp = T_REF-p*(longitude-omega)/(2*np.pi)
    tp += np.round((2461150.0-tp)/p)*p
    return np.stack([p, ecc, K, gamma, sigmas[..., 0], sigmas[..., 1],
                     sigmas[..., 2], fm, asi, omega, tp], axis=-1)


def log_prior(theta, noise_scale=1.0):
    x = np.atleast_2d(theta)
    ecc = x[:, 2]**2+x[:, 3]**2
    good = (np.all(np.isfinite(x), axis=1) & (x[:, 0] > 300) & (x[:, 0] < 600)
            & (np.abs(x[:, 1]) < np.pi) & (ecc < 0.95)
            & (x[:, 4] > -14) & (x[:, 4] < np.log(200))
            & (np.abs(x[:, 5]) < 100)
            & np.all((x[:, 6:] > np.log(1e-5)) & (x[:, 6:] < np.log(5)), axis=1))
    result = np.full(len(x), -np.inf)
    q = x[good]
    result[good] = q[:, 4]+np.sum(q[:, 6:]-0.5*(np.exp(q[:, 6:])/noise_scale)**2, axis=1)
    return result


def log_likelihood(theta, data):
    x = np.atleast_2d(theta)
    residual = data['velocity'][None, :]-orbit(x, data['time'])
    whitevar = np.exp(2*x[:, 6:8])[:, data['batch']]
    nightvar = np.exp(2*x[:, 8])[:, None]
    mean = (residual @ data['membership'])/data['counts']
    centered = residual-mean[:, data['night_index']]
    wnight = np.exp(2*x[:, 6:8])[:, data['night_batch']]
    q = np.sum(centered**2/whitevar, axis=1)+np.sum(
        data['counts']*mean**2/(wnight+data['counts']*nightvar), axis=1)
    logdet = np.sum(np.log(whitevar), axis=1)+np.sum(
        np.log1p(nightvar*data['counts']/wnight), axis=1)
    return -0.5*(q+logdet+len(data['time'])*np.log(2*np.pi))
