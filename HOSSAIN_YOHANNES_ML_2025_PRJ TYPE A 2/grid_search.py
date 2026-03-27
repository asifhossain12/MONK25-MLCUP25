import numpy as np
import itertools
from cup_model import train_mlp3_ReLU_Ynorm_with_curves

def generate_configs(grid):
    """
    Generator that produces a stream of hyperparameter dictionaries from a grid.
    
    Logic:
    1. Creates Cartesian product of all parameter lists in the grid.
    2. Filters out invalid network architectures where hidden layers 
    do not decrease in size (enforces h1 >= h2 >= h3 constraint).
    
    Yields:
        dict: A single valid configuration of hyperparameters.
    """
    
    keys = list(grid.keys())
    for values in itertools.product(*[grid[k] for k in keys]):
        cfg = dict(zip(keys, values))
        # constraint: monotone widths
        if not (cfg["h1"] >= cfg["h2"] >= cfg["h3"]):
            continue
        yield cfg

def make_kfold_indices(N, K=5, seed=0, shuffle=True):
    """
    Generates indices for K-Fold Cross-Validation.
    
    Args:
        N (int): Total number of samples in the dataset.
        K (int): Number of folds (default: 5).
        seed (int): Random seed for reproducibility.
        shuffle (bool): Whether to shuffle indices before splitting.
        
    Returns:
        list of np.array: A list containing K arrays, where each array 
                          holds the indices for that specific fold.
    """
    
    idx = np.arange(N)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    return np.array_split(idx, K)

def eval_config_kfold(X, Y, cfg, K=5, seed=0, epochs=2000, patience=100):
    """
    Evaluates a SINGLE hyperparameter configuration using K-Fold Cross-Validation.
    
    Logic:
    1. Splits data into K folds.
    2. Iterates K times:
       - Uses one fold for Validation, the rest for Training.
       - Trains the model from scratch on the Training split.
       - Records the best Validation MEE achieved.
    3. Aggregates results across all K folds.
    
    Returns:
        tuple: (Mean Val MEE, Std Val MEE, Mean Best Epoch, List of all fold MEEs)
    """
    
    folds = make_kfold_indices(len(X), K=K, seed=seed)
    fold_mees = []
    fold_epochs = []

    for k in range(K):
        val_idx = folds[k]
        trn_idx = np.concatenate([folds[j] for j in range(K) if j != k])

        X_trn, Y_trn = X[trn_idx], Y[trn_idx]
        X_val, Y_val = X[val_idx], Y[val_idx]

        _, _, best_val_mee, best_epoch, _ = train_mlp3_ReLU_Ynorm_with_curves(
            X_trn, Y_trn, X_val, Y_val,
            h1=cfg["h1"], h2=cfg["h2"], h3=cfg["h3"],
            lr=cfg["lr"], momentum=cfg["momentum"], l2=cfg["l2"],
            epochs=epochs, patience=patience, verbose_n=None, plot=False
        )
        fold_mees.append(best_val_mee)
        fold_epochs.append(best_epoch)

    return np.mean(fold_mees), np.std(fold_mees, ddof=1), np.mean(fold_epochs), fold_mees

def grid_search_kfold(X, Y, configs, K=5, seed=0, epochs=2000, patience=100):
    """
    Performs a full Grid Search with K-Fold Cross-Validation.
    
    Logic:
    1. Iterates through every configuration in the 'configs' list.
    2. Calls 'eval_config_kfold' to get the robust performance metric (Mean MEE).
    3. Prints progress and logs results for each config.
    4. Selects the best configuration based on the lowest Mean Validation MEE.
    
    Returns:
        tuple: (Best Result Dict, List of All Results)
    """
    
    results = []
    for i, cfg in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] CV for cfg: {cfg}")
        mean_mee, std_mee, avg_epoch, _ = eval_config_kfold(
            X, Y, cfg, K=K, seed=seed, epochs=epochs, patience=patience
        )
        results.append({
            "config": cfg,
            "mean_val_mee": mean_mee,
            "std_val_mee": std_mee,
            "avg_best_epoch": avg_epoch
        })
        print(f" -> CV Val MEE: {mean_mee:.4f} +/- {std_mee:.4f}")
    
    best = min(results, key=lambda r: r["mean_val_mee"])
    return best, results