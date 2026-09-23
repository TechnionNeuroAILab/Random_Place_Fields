import hashlib
import numpy as np
from scipy.sparse import csc_matrix


def make_hd_hash(N):
    def hd_hash(u):
        s = f'{u}'
        seed = int(hashlib.sha1(s.encode("utf-8")).hexdigest(), 16) % (2 ** 32)
        np.random.seed(seed)
        r = np.random.randn(N)
        np.random.seed(None)
        return r
    return hd_hash


def make_w(N, G, Q, sparse=False):
    w = G*np.random.randn(N, N)/np.sqrt(Q*N)
    c = np.random.rand(N, N) < Q
    w[~c] = 0
    
    if sparse:
        return csc_matrix(w)
    else:
        return w
    

def make_nlsh(M, N, G, Q, D):
    """
    Make neural locality sensitive hash function via rand feed forward network.
    Different w at every layer, approximated by permuting rows and cols of w_0.
    """
    w_in = G*np.random.randn(N, M)/np.sqrt(M)
    
    w_0 = make_w(N, G, Q, sparse=True)
    
    # vectorized row and column permutation matrices to approx
    # unique w = p*wp at every layer
    perm_rs = [np.random.permutation(N) for d in range(D-1)]
    perm_cs = [np.random.permutation(N) for d in range(D-1)]
        
    def nlsh(u):
        xs = []
        zs = []
        
        x = w_in@u
        z = np.tanh(x)
        
        xs.append(x)
        zs.append(z)
        
        for d in range(D-1):
            perm_r = perm_rs[d]
            perm_c = perm_cs[d]
            
            x = (w_0@(zs[d][perm_c]))[perm_r]
            z = np.tanh(x)
            
            xs.append(x)
            zs.append(z)
            
        return np.array(xs), np.array(zs)
    
    return nlsh


def make_nlsh_2(M, N, G, Q, D):
    """
    Make neural locality sensitive hash function via rand feed forward network.
    Same W every layer.
    """
    w_in = G*np.random.randn(N, M)/np.sqrt(M)
    
    w = make_w(N, G, Q, sparse=True)
        
    def nlsh(u):
        xs = []
        zs = []
        
        x = w_in@u
        z = np.tanh(x)
        
        xs.append(x)
        zs.append(z)
        
        for d in range(D-1):
            x = w@zs[d]
            z = np.tanh(x)
            
            xs.append(x)
            zs.append(z)
            
        return np.array(xs), np.array(zs)
    
    return nlsh