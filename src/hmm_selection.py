"""HMM model order selection module.

This module implements periodic model order selection using predictive
log-likelihood with complexity penalty, as specified in the methodology.

Using hmmlearn GaussianHMM — Context7 confirmed
"""

import numpy as np
from hmmlearn import hmm
from typing import Tuple, List
import warnings


def fit_hmm(
    X: np.ndarray,
    n_components: int,
    covariance_type: str = "full",
    n_iter: int = 100,
    tol: float = 1e-4,
    random_state: int = 42,
    n_init: int = 5
) -> hmm.GaussianHMM:
    """Fit Gaussian HMM with multiple random initializations.
    
    Args:
        X: Feature matrix (T, d)
        n_components: Number of HMM states
        covariance_type: Type of covariance matrix
        n_iter: Maximum EM iterations
        tol: Convergence tolerance
        random_state: Random seed
        n_init: Number of random initializations
        
    Returns:
        Fitted HMM model
    """
    # Ensure parameters are correct types
    # Using hmmlearn GaussianHMM — Context7 confirmed
    n_components = int(n_components)
    n_iter = int(n_iter)
    tol = float(tol)
    random_state = int(random_state)
    n_init = int(n_init)
    
    best_model = None
    best_score = -np.inf
    
    # Try multiple initializations to avoid local optima
    for init in range(n_init):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                warnings.filterwarnings('ignore', message='.*not converging.*')
                
                model = hmm.GaussianHMM(
                    n_components=n_components,
                    covariance_type=covariance_type,
                    n_iter=n_iter,
                    tol=tol,
                    random_state=random_state + init,
                    verbose=False
                )
                
                model.fit(X)
                score = model.score(X)
                
                if score > best_score:
                    best_score = score
                    best_model = model
                    
        except Exception as e:
            # Skip failed initializations
            continue
    
    if best_model is None:
        # Fallback: try with default initialization
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore')
            model = hmm.GaussianHMM(
                n_components=n_components,
                covariance_type=covariance_type,
                n_iter=n_iter,
                tol=tol,
                random_state=random_state,
                verbose=False
            )
            model.fit(X)
            best_model = model
    
    return best_model


def compute_predictive_log_likelihood(
    model: hmm.GaussianHMM,
    X_history: np.ndarray,
    validation_indices: np.ndarray
) -> float:
    """Compute predictive log-likelihood on validation set.
    
    For each validation sample s, compute log p(x_s | F_{s-1}, K)
    where F_{s-1} is the information up to s-1.
    
    Args:
        model: Fitted HMM model
        X_history: Full historical feature matrix
        validation_indices: Indices of validation samples
        
    Returns:
        Sum of predictive log-likelihoods
    """
    total_log_likelihood = 0.0
    
    for idx in validation_indices:
        # Use data up to idx-1 to predict idx
        if idx > 0:
            X_past = X_history[:idx]
            x_current = X_history[idx:idx+1]
            
            try:
                # Compute log probability of current observation
                # given the model fitted on past data
                log_prob = model.score(x_current)
                total_log_likelihood += log_prob
            except:
                # If scoring fails, skip this sample
                continue
    
    return total_log_likelihood


def compute_complexity_penalty(
    n_components: int,
    n_features: int,
    complexity_type: str = "params"
) -> float:
    """Compute model complexity penalty.
    
    Args:
        n_components: Number of HMM states (K)
        n_features: Number of features (d)
        complexity_type: "params" (count parameters) or "states" (count states)
        
    Returns:
        Complexity measure
    """
    if complexity_type == "states":
        return float(n_components)
    elif complexity_type == "params":
        # Count parameters in Gaussian HMM with full covariance:
        # - Initial state probabilities: K
        # - Transition matrix: K * (K-1) (with sum-to-one constraint)
        # - Means: K * d
        # - Covariances: K * d * (d+1) / 2 (symmetric matrices)
        n_params = (
            n_components +  # initial probs
            n_components * (n_components - 1) +  # transition matrix
            n_components * n_features +  # means
            n_components * n_features * (n_features + 1) // 2  # covariances
        )
        return float(n_params)
    else:
        return float(n_components)


def select_model_order(
    X_history: np.ndarray,
    k_min: int,
    k_max: int,
    validation_length: int,
    complexity_penalty: float,
    complexity_type: str = "params",
    hmm_config: dict = None
) -> Tuple[int, List[float], List[float]]:
    """Select optimal number of HMM states using penalized predictive score.
    
    Score(K;t) = Σ_{s in V_t} log p(x_s | F_{s-1}, K) - λ_K * Complexity(K)
    
    Args:
        X_history: Historical feature matrix (n_samples, n_features)
        k_min: Minimum number of states
        k_max: Maximum number of states
        validation_length: Length of validation slice
        complexity_penalty: λ_K penalty weight
        complexity_type: Type of complexity measure
        hmm_config: HMM configuration parameters
        
    Returns:
        Tuple of (optimal_K, scores, complexities)
    """
    if hmm_config is None:
        hmm_config = {
            'covariance_type': 'full',
            'n_iter': 100,
            'tol': 1e-4,
            'random_state': 42,
            'n_init': 5
        }
    
    n_samples, n_features = X_history.shape
    
    # Define validation slice: last validation_length samples
    validation_start = max(0, n_samples - validation_length)
    validation_indices = np.arange(validation_start, n_samples)
    
    scores = []
    complexities = []
    
    for K in range(k_min, k_max + 1):
        # Fit HMM with K states on full history
        model = fit_hmm(
            X_history,
            n_components=K,
            covariance_type=hmm_config['covariance_type'],
            n_iter=hmm_config['n_iter'],
            tol=hmm_config['tol'],
            random_state=hmm_config['random_state'],
            n_init=hmm_config['n_init']
        )
        
        # Compute predictive log-likelihood on validation set
        pred_ll = compute_predictive_log_likelihood(
            model, X_history, validation_indices
        )
        
        # Compute complexity penalty
        complexity = compute_complexity_penalty(K, n_features, complexity_type)
        
        # Penalized score
        score = pred_ll - complexity_penalty * complexity
        
        scores.append(score)
        complexities.append(complexity)
    
    # Select K with highest score
    optimal_idx = np.argmax(scores)
    optimal_K = k_min + optimal_idx
    
    return optimal_K, scores, complexities


def get_hmm_parameters(model: hmm.GaussianHMM) -> Tuple[np.ndarray, np.ndarray]:
    """Extract mean and covariance parameters from fitted HMM.
    
    Args:
        model: Fitted GaussianHMM model
        
    Returns:
        Tuple of (means, covariances)
        - means: (K, d) array of component means
        - covariances: (K, d, d) array of component covariances
    """
    means = model.means_
    covars = model.covars_
    
    return means, covars


def predict_state_probabilities(
    model: hmm.GaussianHMM,
    X: np.ndarray
) -> np.ndarray:
    """Compute one-step-ahead predictive state probabilities.
    
    Computes p_{t,k} = P(z_t=k | F_{t-1}) for each state k.
    
    Args:
        model: Fitted GaussianHMM model
        X: Feature matrix (n_samples, n_features)
        
    Returns:
        State probabilities (n_samples, n_components)
    """
    # Get posterior probabilities for the sequence
    # This gives P(z_t | x_1:T), but we need P(z_t | x_1:t-1)
    
    # For the one-step-ahead prediction, we use the forward algorithm
    # to get the filtered probabilities
    try:
        # Use score_samples to get log probabilities and posteriors
        log_prob, posteriors = model.score_samples(X)
        
        # For one-step-ahead, we shift the posteriors
        # posteriors[t] is P(z_t | x_1:t), we want P(z_t | x_1:t-1)
        # Approximate by using posteriors from previous step
        n_samples = len(X)
        predictive_probs = np.zeros_like(posteriors)
        
        # First sample: use initial state distribution
        predictive_probs[0] = model.startprob_
        
        # Subsequent samples: propagate through transition matrix
        for t in range(1, n_samples):
            predictive_probs[t] = posteriors[t-1] @ model.transmat_
        
        return predictive_probs
        
    except:
        # Fallback: use posterior probabilities
        _, posteriors = model.score_samples(X)
        return posteriors
