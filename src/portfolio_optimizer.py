"""Transaction-cost-aware Mean-Variance Optimization module.

This module implements the portfolio optimization problem:
max_{w_t} μ_t^T w_t - γ w_t^T Σ_t w_t - τ ||w_t - w_{t-1}||_1
subject to: 1^T w_t = 1, w_t ≥ 0, ||w_t||_∞ ≤ w_max

Using cvxpy for convex optimization.
"""

import numpy as np
import cvxpy as cp
from typing import Optional


def optimize_portfolio(
    expected_returns: np.ndarray,
    covariance_matrix: np.ndarray,
    previous_weights: np.ndarray,
    risk_aversion: float = 2.0,
    transaction_cost: float = 0.001,
    max_weight: float = 0.5,
    min_weight: float = 0.0
) -> np.ndarray:
    """Solve transaction-cost-aware Mean-Variance Optimization.
    
    Custom implementation of MVO with L1 transaction cost penalty.
    
    Objective:
        max μ^T w - γ w^T Σ w - τ ||w - w_prev||_1
    
    Constraints:
        - 1^T w = 1 (fully invested)
        - w ≥ min_weight (long-only if min_weight=0)
        - w ≤ max_weight (position limits)
    
    Args:
        expected_returns: Expected return vector (n_assets,)
        covariance_matrix: Covariance matrix (n_assets, n_assets)
        previous_weights: Previous portfolio weights (n_assets,)
        risk_aversion: γ risk aversion parameter
        transaction_cost: τ transaction cost penalty
        max_weight: Maximum weight per asset
        min_weight: Minimum weight per asset
        
    Returns:
        Optimal portfolio weights (n_assets,)
    """
    n_assets = len(expected_returns)
    
    # Decision variable
    w = cp.Variable(n_assets)
    
    # Objective function components
    # Return term: μ^T w
    return_term = expected_returns @ w
    
    # Risk term: γ w^T Σ w
    risk_term = risk_aversion * cp.quad_form(w, covariance_matrix)
    
    # Transaction cost term: τ ||w - w_prev||_1
    transaction_term = transaction_cost * cp.norm1(w - previous_weights)
    
    # Objective: maximize return - risk - transaction cost
    objective = cp.Maximize(return_term - risk_term - transaction_term)
    
    # Constraints
    constraints = [
        cp.sum(w) == 1,           # Fully invested
        w >= min_weight,          # Long-only (if min_weight=0)
        w <= max_weight           # Position limits
    ]
    
    # Solve optimization problem
    problem = cp.Problem(objective, constraints)
    
    try:
        problem.solve(solver=cp.ECOS)
        
        if problem.status not in ["optimal", "optimal_inaccurate"]:
            # Fallback: equal weights
            print(f"Warning: Optimization failed with status {problem.status}. Using equal weights.")
            return np.ones(n_assets) / n_assets
        
        optimal_weights = w.value
        
        # Ensure weights are valid
        if optimal_weights is None or np.any(np.isnan(optimal_weights)):
            return np.ones(n_assets) / n_assets
        
        # Normalize to ensure sum = 1 (numerical precision)
        optimal_weights = np.maximum(optimal_weights, 0)
        optimal_weights = optimal_weights / np.sum(optimal_weights)
        
        return optimal_weights
        
    except Exception as e:
        print(f"Warning: Optimization error: {e}. Using equal weights.")
        return np.ones(n_assets) / n_assets


def compute_portfolio_return(
    weights: np.ndarray,
    returns: np.ndarray
) -> float:
    """Compute portfolio return: r_p = w^T r.
    
    Args:
        weights: Portfolio weights (n_assets,)
        returns: Asset returns (n_assets,)
        
    Returns:
        Portfolio return (scalar)
    """
    return np.dot(weights, returns)


def compute_turnover(
    weights_current: np.ndarray,
    weights_previous: np.ndarray
) -> float:
    """Compute portfolio turnover: TO = 0.5 * ||w_t - w_{t-1}||_1.
    
    Args:
        weights_current: Current weights (n_assets,)
        weights_previous: Previous weights (n_assets,)
        
    Returns:
        Turnover (scalar in [0, 1])
    """
    return 0.5 * np.sum(np.abs(weights_current - weights_previous))


def compute_effective_positions(weights: np.ndarray) -> float:
    """Compute effective number of positions: N_eff = (Σ w_i^2)^(-1).
    
    Args:
        weights: Portfolio weights (n_assets,)
        
    Returns:
        Effective number of positions (scalar)
    """
    sum_squared = np.sum(weights ** 2)
    if sum_squared > 0:
        return 1.0 / sum_squared
    else:
        return 0.0


def extract_asset_returns(
    mixture_mean: np.ndarray,
    n_assets: int
) -> np.ndarray:
    """Extract asset-level returns from feature-level mixture mean.
    
    The mixture mean is computed on features [r_t, σ_t, m_t] for each asset.
    We extract only the return components.
    
    Args:
        mixture_mean: Mixture mean on features (n_features,)
        n_assets: Number of assets
        
    Returns:
        Asset returns (n_assets,)
    """
    # Feature vector structure: [asset1_r, asset1_std, asset1_mean, asset2_r, ...]
    # Extract every 3rd element starting from index 0
    asset_returns = mixture_mean[::3][:n_assets]
    return asset_returns


def extract_asset_covariance(
    mixture_cov: np.ndarray,
    n_assets: int
) -> np.ndarray:
    """Extract asset-level covariance from feature-level mixture covariance.
    
    The mixture covariance is computed on features [r_t, σ_t, m_t] for each asset.
    We extract only the return-return covariance block.
    
    Args:
        mixture_cov: Mixture covariance on features (n_features, n_features)
        n_assets: Number of assets
        
    Returns:
        Asset covariance matrix (n_assets, n_assets)
    """
    # Extract return indices (every 3rd starting from 0)
    return_indices = np.arange(0, n_assets * 3, 3)
    asset_cov = mixture_cov[np.ix_(return_indices, return_indices)]
    
    # Ensure positive definite
    min_eigenvalue = np.min(np.linalg.eigvalsh(asset_cov))
    if min_eigenvalue < 1e-8:
        asset_cov += (1e-8 - min_eigenvalue) * np.eye(n_assets)
    
    return asset_cov


def optimize_portfolio_from_mixture(
    mixture_mean: np.ndarray,
    mixture_cov: np.ndarray,
    n_assets: int,
    previous_weights: np.ndarray,
    risk_aversion: float = 2.0,
    transaction_cost: float = 0.001,
    max_weight: float = 0.5,
    min_weight: float = 0.0
) -> np.ndarray:
    """Optimize portfolio from mixture moments.
    
    Convenience function that extracts asset-level moments and optimizes.
    
    Args:
        mixture_mean: Mixture mean on features (n_features,)
        mixture_cov: Mixture covariance on features (n_features, n_features)
        n_assets: Number of assets
        previous_weights: Previous portfolio weights (n_assets,)
        risk_aversion: γ risk aversion parameter
        transaction_cost: τ transaction cost penalty
        max_weight: Maximum weight per asset
        min_weight: Minimum weight per asset
        
    Returns:
        Optimal portfolio weights (n_assets,)
    """
    # Extract asset-level moments
    expected_returns = extract_asset_returns(mixture_mean, n_assets)
    covariance_matrix = extract_asset_covariance(mixture_cov, n_assets)
    
    # Optimize
    optimal_weights = optimize_portfolio(
        expected_returns,
        covariance_matrix,
        previous_weights,
        risk_aversion=risk_aversion,
        transaction_cost=transaction_cost,
        max_weight=max_weight,
        min_weight=min_weight
    )
    
    return optimal_weights
