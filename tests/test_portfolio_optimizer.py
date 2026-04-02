"""Tests for portfolio optimization module."""

import numpy as np
import pytest
from src.portfolio_optimizer import (
    optimize_portfolio,
    compute_portfolio_return,
    compute_turnover,
    compute_effective_positions,
    extract_asset_returns,
    extract_asset_covariance
)


def test_optimize_portfolio_basic():
    """Test basic portfolio optimization."""
    n_assets = 3
    expected_returns = np.array([0.1, 0.05, 0.03])
    covariance_matrix = np.eye(n_assets) * 0.01
    previous_weights = np.ones(n_assets) / n_assets
    
    weights = optimize_portfolio(
        expected_returns,
        covariance_matrix,
        previous_weights,
        risk_aversion=2.0,
        transaction_cost=0.001,
        max_weight=0.5,
        min_weight=0.0
    )
    
    # Check constraints
    assert np.abs(np.sum(weights) - 1.0) < 1e-4, "Weights should sum to 1"
    assert np.all(weights >= -1e-6), "Weights should be non-negative (long-only)"
    assert np.all(weights <= 0.5 + 1e-6), "Weights should respect max_weight"


def test_optimize_portfolio_equal_returns():
    """Test optimization with equal expected returns."""
    n_assets = 4
    expected_returns = np.ones(n_assets) * 0.05
    covariance_matrix = np.eye(n_assets) * 0.01
    previous_weights = np.ones(n_assets) / n_assets
    
    weights = optimize_portfolio(
        expected_returns,
        covariance_matrix,
        previous_weights,
        risk_aversion=2.0,
        transaction_cost=0.01,  # High transaction cost
        max_weight=1.0,
        min_weight=0.0
    )
    
    # With high transaction costs and equal returns, should stay close to previous
    assert np.sum(weights) > 0.99, "Weights should sum to approximately 1"


def test_optimize_portfolio_high_transaction_cost():
    """Test that high transaction costs reduce turnover."""
    n_assets = 3
    expected_returns = np.array([0.1, 0.05, 0.03])
    covariance_matrix = np.eye(n_assets) * 0.01
    previous_weights = np.array([0.5, 0.3, 0.2])
    
    # Low transaction cost
    weights_low = optimize_portfolio(
        expected_returns,
        covariance_matrix,
        previous_weights,
        risk_aversion=2.0,
        transaction_cost=0.0001,
        max_weight=1.0,
        min_weight=0.0
    )
    
    # High transaction cost
    weights_high = optimize_portfolio(
        expected_returns,
        covariance_matrix,
        previous_weights,
        risk_aversion=2.0,
        transaction_cost=0.1,
        max_weight=1.0,
        min_weight=0.0
    )
    
    turnover_low = compute_turnover(weights_low, previous_weights)
    turnover_high = compute_turnover(weights_high, previous_weights)
    
    assert turnover_high <= turnover_low + 1e-6, \
        "Higher transaction costs should lead to lower turnover"


def test_compute_portfolio_return():
    """Test portfolio return calculation."""
    weights = np.array([0.5, 0.3, 0.2])
    returns = np.array([0.01, -0.02, 0.03])
    
    portfolio_return = compute_portfolio_return(weights, returns)
    expected = 0.5 * 0.01 + 0.3 * (-0.02) + 0.2 * 0.03
    
    assert np.abs(portfolio_return - expected) < 1e-10, \
        f"Expected {expected}, got {portfolio_return}"


def test_compute_turnover():
    """Test turnover calculation."""
    weights_current = np.array([0.4, 0.3, 0.3])
    weights_previous = np.array([0.5, 0.3, 0.2])
    
    turnover = compute_turnover(weights_current, weights_previous)
    expected = 0.5 * (np.abs(0.4 - 0.5) + np.abs(0.3 - 0.3) + np.abs(0.3 - 0.2))
    
    assert np.abs(turnover - expected) < 1e-10, \
        f"Expected {expected}, got {turnover}"


def test_compute_turnover_bounds():
    """Test that turnover is in [0, 1]."""
    np.random.seed(42)
    
    for _ in range(10):
        weights_current = np.random.dirichlet(np.ones(5))
        weights_previous = np.random.dirichlet(np.ones(5))
        
        turnover = compute_turnover(weights_current, weights_previous)
        
        assert 0 <= turnover <= 1, f"Turnover {turnover} should be in [0, 1]"


def test_compute_effective_positions():
    """Test effective positions calculation."""
    # Equal weights
    weights_equal = np.ones(4) / 4
    n_eff_equal = compute_effective_positions(weights_equal)
    assert np.abs(n_eff_equal - 4.0) < 1e-6, "Equal weights should give N_eff = N"
    
    # Concentrated weights
    weights_concentrated = np.array([1.0, 0.0, 0.0, 0.0])
    n_eff_concentrated = compute_effective_positions(weights_concentrated)
    assert np.abs(n_eff_concentrated - 1.0) < 1e-6, "Single asset should give N_eff = 1"
    
    # Intermediate
    weights_intermediate = np.array([0.5, 0.3, 0.2])
    n_eff_intermediate = compute_effective_positions(weights_intermediate)
    assert 1.0 < n_eff_intermediate < 3.0, "N_eff should be between 1 and N"


def test_extract_asset_returns():
    """Test extraction of asset returns from feature vector."""
    n_assets = 3
    # Feature vector: [r1, std1, mean1, r2, std2, mean2, r3, std3, mean3]
    mixture_mean = np.array([0.01, 0.02, 0.005, 0.02, 0.03, 0.01, -0.01, 0.015, 0.002])
    
    asset_returns = extract_asset_returns(mixture_mean, n_assets)
    
    expected = np.array([0.01, 0.02, -0.01])
    assert np.allclose(asset_returns, expected), \
        f"Expected {expected}, got {asset_returns}"


def test_extract_asset_covariance():
    """Test extraction of asset covariance from feature covariance."""
    n_assets = 2
    n_features = n_assets * 3  # 6 features
    
    # Create a feature covariance matrix
    mixture_cov = np.eye(n_features) * 0.01
    
    asset_cov = extract_asset_covariance(mixture_cov, n_assets)
    
    assert asset_cov.shape == (n_assets, n_assets), \
        f"Expected shape ({n_assets}, {n_assets}), got {asset_cov.shape}"
    
    # Check positive definite
    eigenvalues = np.linalg.eigvalsh(asset_cov)
    assert np.all(eigenvalues > 0), "Covariance matrix should be positive definite"


def test_optimize_portfolio_max_weight_constraint():
    """Test that max_weight constraint is respected."""
    n_assets = 3
    expected_returns = np.array([0.2, 0.05, 0.03])  # First asset much better
    covariance_matrix = np.eye(n_assets) * 0.01
    previous_weights = np.ones(n_assets) / n_assets
    max_weight = 0.4
    
    weights = optimize_portfolio(
        expected_returns,
        covariance_matrix,
        previous_weights,
        risk_aversion=1.0,
        transaction_cost=0.001,
        max_weight=max_weight,
        min_weight=0.0
    )
    
    assert np.all(weights <= max_weight + 1e-4), \
        f"All weights should be <= {max_weight}, got max {np.max(weights)}"


def test_optimize_portfolio_with_negative_returns():
    """Test optimization with negative expected returns."""
    n_assets = 3
    expected_returns = np.array([-0.01, 0.05, 0.03])
    covariance_matrix = np.eye(n_assets) * 0.01
    previous_weights = np.ones(n_assets) / n_assets
    
    weights = optimize_portfolio(
        expected_returns,
        covariance_matrix,
        previous_weights,
        risk_aversion=2.0,
        transaction_cost=0.001,
        max_weight=1.0,
        min_weight=0.0
    )
    
    # Should allocate less to asset with negative return
    assert weights[0] < weights[1] or weights[0] < weights[2], \
        "Should allocate less to asset with negative expected return"
