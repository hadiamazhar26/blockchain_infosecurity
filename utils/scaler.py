import numpy as np

def min_max_scaling(data):
    """
    Normalizes data to the range [0, 1] as described in Eq (1) of the paper.
    Cscaled = (C - Cmin) / (Cmax - Cmin)
    """
    c_min = np.min(data, axis=0)
    c_max = np.max(data, axis=0)
    
    # To handle zero division (constant columns)
    range_val = c_max - c_min
    range_val[range_val == 0] = 1
    
    scaled_data = (data - c_min) / range_val
    return scaled_data, c_min, c_max

def transform_min_max(data, c_min, c_max):
    """
    Transforms new data using previously computed min/max.
    """
    range_val = c_max - c_min
    range_val[range_val == 0] = 1
    return (data - c_min) / range_val
