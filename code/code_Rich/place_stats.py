import numpy as np
from rich_aux import get_seg


def get_flds(r, t, r_th):
    """Boundaries of fields, marked by sustained firing above r_th% max firing"""
    _, ibds = get_seg(r>r_th*r.max(), min_gap=1)
    dt = np.mean(np.diff(t))
    return ibds*dt

def get_widths_gaps(r, t, r_th):
    """Field widths and gaps between fields"""
    _, ibds = get_seg(r>r_th*r.max(), min_gap=1)
    dt = np.mean(np.diff(t))
    widths = (ibds[:, 1] - ibds[:, 0])*dt if len(ibds) > 0 else np.array([])
    gaps = (ibds[1:, 0] - ibds[:-1, 1])*dt if len(ibds) > 1 else np.array([])
    return widths, gaps
    
def get_cvrg(r, r_th):
    """Coverage"""
    return np.mean(r >r_th*r.max())

def get_corr(rs, t):
    c = np.nan*np.eye(rs.shape[0])
    
    for i, r_i in enumerate(rs):
        r_i_normed = r_i/np.linalg.norm(r_i)
        
        for j, r_j in enumerate(rs):
            r_j_normed = r_j/np.linalg.norm(r_j)
            
            c[i, j] = r_i_normed@r_j_normed
            
    return c