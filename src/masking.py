import numpy as np

def geometric_mask(w, m, lm=3, r=0.15, rng=None):
    rng = rng or np.random.default_rng()
    p_m = 1/lm 
    p_u = p_m * r / (1-r)
    mask = np.ones((w,m), dtype=bool)
    for j in range(m):
        keeping = rng.random() > r
        for t in range(w):
            mask[t,j] = keeping
            switch_prob = p_u if keeping else p_m 
            if rng.random() < switch_prob : 
                keeping = not keeping 
    return mask

