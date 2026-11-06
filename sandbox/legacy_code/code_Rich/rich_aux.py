# miscellaneous useful functions and classes
import numpy as np
import os
from scipy.linalg import hankel
import string

cc = np.concatenate


class Generic(object):
    """Class for generic object."""
    
    def __init__(self, **kwargs):
        
        for k, v in kwargs.items():
            self.__dict__[k] = v

def rand_string(n):
    return ''.join(np.random.choice(list(string.ascii_letters + string.digits), n))


def c_tile(x, n):
    """Create tiled matrix where each of n cols is x."""
    return np.tile(x.flatten()[:, None], (1, n))


def r_tile(x, n):
    """Create tiled matrix where each of n rows is x."""
    return np.tile(x.flatten()[None, :], (n, 1))


def get_idx(z, z_0, dz, l):
    """
    Return closest valid integer index of continuous value.
    
    :param z: continuous value
    :param z_0: min continuous value (counter start point)
    :param dz: 
    """
    try:
        z[0]
    except:
        z = np.array([z]).astype(float)
        
    int_repr = np.round((z-z_0)/dz).astype(int)
    return np.clip(int_repr, 0, l-1)


def get_seg(x, min_gap):
    # get segments, and start/stop bounds
    included = (x).astype(int)
    change = np.diff(cc([[0], included, [0]]))
    start = (change == 1).nonzero()[0]
    stop = (change == -1).nonzero()[0]
    
    mask = np.ones((len(start), 2), dtype=bool)
    
    for cseg in range(len(stop)-1):
        if (start[cseg+1] - stop[cseg]) < min_gap:
            mask[cseg+1, 0] = False
            mask[cseg, 1] = False
            
    start = start[mask[:, 0]]
    stop = stop[mask[:, 1]]
    
    seg = [x[start_:stop_] for start_, stop_ in zip(start, stop)]
    bds = np.array(list(zip(start, stop)))  # M x 2 array of start, stop idxs
    
    return seg, bds


def split(x, istarts, iends):
    return [x[istart:iend] for istart, iend in zip(istarts, iends)]


def get_outliers(x, ndev=3):
    med = np.median(x)
    med_abs_dev = np.median(np.abs(x - med))
    
    return np.abs(x - med) > (ndev*med_abs_dev)


def mv_avg(t, x, wdw):
    # return symmetric moving average of x with wdw s
    x_avg = np.nan * np.zeros(x.shape)
    for it, t_ in enumerate(t):
        mt = ((t_- wdw/2) <= t) & (t < (t_ + wdw/2))
        x_avg[it] = np.nanmean(x[mt])
    return x_avg


def zscore(x):
    return (x - np.nanmean(x, axis=0)) / np.nanstd(x, axis=0)


def load_npy(file_name):
    return np.load(file_name, allow_pickle=True)[0]


def align_t(ts, xs, dt, t_min=None, t_max=None, tbase=None):
    """
    Align variable length/frame-rate timestamps and corresponding signal to common base time vector.
    (Slow implementation but works.)
    """
    
    if t_min is None:
        t_min = np.min(cc(ts))
    
    if t_max is None:
        t_max = np.max(cc(ts))
    
    # create base time vector
    if tbase is None:
        tbase = np.arange(t_min, t_max+dt, dt)
    
    # resample xs to align with base time vector
    xs_aligned = []
    
    for t, x in zip(ts, xs):
        
        x_aligned = np.nan * tbase
        for ct, t_0 in enumerate(tbase):
            t_1 = t_0 + dt
            if t_0 < t[-1]:
                x_aligned[ct] = np.nanmean(x[(t_0 <= t) & (t < t_1)])
        
        xs_aligned.append(x_aligned)
    
    return tbase, xs_aligned
