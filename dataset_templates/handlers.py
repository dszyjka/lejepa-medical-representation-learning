import numpy as np

def window_ct(hu_slices, wl, ww):
    low = wl - (ww / 2)
    high = wl + (ww / 2)
    clipped = np.clip(hu_slices, low, high)
    return (clipped - low) / (high - low)