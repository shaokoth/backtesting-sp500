import numpy as np
import pandas as pd

def memory_reducer(file_path):
    """
    Optimize DataFrame memory usage by downcasting numeric types.
    
    Parameters:
    -----------
    file_path : str or Path
        Path to CSV file
        
    Returns:
    --------
    pd.DataFrame
        Memory-optimized DataFrame
    """
    df = pd.read_csv(file_path)
    initial_memory = df.memory_usage(deep=True).sum() / 1024**2
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                df[col] = df[col].astype(np.float32)
    
    final_memory = df.memory_usage(deep=True).sum() / 1024**2
    print(f'Memory usage decreased from {initial_memory:.2f} MB to {final_memory:.2f} MB '
          f'({100 * (initial_memory - final_memory) / initial_memory:.1f}% reduction)')
    
    return df
