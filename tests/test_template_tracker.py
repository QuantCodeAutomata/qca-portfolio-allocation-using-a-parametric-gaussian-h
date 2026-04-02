"""Tests for template tracking module."""

import numpy as np
import pytest
from src.template_tracker import TemplateTracker


def test_template_tracker_initialization():
    """Test template tracker initialization."""
    tracker = TemplateTracker(
        n_templates=3,
        n_features=6,
        smoothing_factor=0.1,
        regularization=1e-6,
        init_method="kmeans"
    )
    
    assert tracker.n_templates == 3
    assert tracker.n_features == 6
    assert not tracker.initialized


def test_template_tracker_initialize_kmeans():
    """Test template initialization with K-means."""
    np.random.seed(42)
    X_init = np.random.randn(100, 6)
    
    tracker = TemplateTracker(
        n_templates=3,
        n_features=6,
        smoothing_factor=0.1,
        init_method="kmeans"
    )
    
    tracker.initialize(X_init)
    
    assert tracker.initialized
    assert tracker.template_means.shape == (3, 6)
    assert tracker.template_covs.shape == (3, 6, 6)


def test_template_tracker_initialize_random():
    """Test template initialization with random method."""
    np.random.seed(42)
    X_init = np.random.randn(100, 6)
    
    tracker = TemplateTracker(
        n_templates=3,
        n_features=6,
        smoothing_factor=0.1,
        init_method="random"
    )
    
    tracker.initialize(X_init)
    
    assert tracker.initialized
    assert tracker.template_means.shape == (3, 6)
    assert tracker.template_covs.shape == (3, 6, 6)


def test_map_components_to_templates():
    """Test mapping HMM components to templates."""
    np.random.seed(42)
    X_init = np.random.randn(100, 4)
    
    tracker = TemplateTracker(
        n_templates=2,
        n_features=4,
        smoothing_factor=0.1
    )
    tracker.initialize(X_init)
    
    # Create component parameters
    component_means = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5, 0.5]
    ])
    component_covs = np.array([np.eye(4) for _ in range(3)])
    
    mapping, distances = tracker.map_components_to_templates(
        component_means, component_covs
    )
    
    assert mapping.shape == (3,)
    assert distances.shape == (3,)
    assert np.all(mapping >= 0) and np.all(mapping < 2)
    assert np.all(distances >= 0)


def test_aggregate_probabilities():
    """Test probability aggregation."""
    tracker = TemplateTracker(
        n_templates=2,
        n_features=4,
        smoothing_factor=0.1
    )
    
    component_probs = np.array([0.3, 0.5, 0.2])
    mapping = np.array([0, 1, 0])  # Components 0,2 -> template 0; component 1 -> template 1
    
    template_probs = tracker.aggregate_probabilities(component_probs, mapping)
    
    assert template_probs.shape == (2,)
    assert np.abs(template_probs[0] - 0.5) < 1e-10  # 0.3 + 0.2
    assert np.abs(template_probs[1] - 0.5) < 1e-10  # 0.5
    assert np.abs(np.sum(template_probs) - 1.0) < 1e-10


def test_compute_mixture_moments():
    """Test mixture moment computation."""
    np.random.seed(42)
    X_init = np.random.randn(100, 4)
    
    tracker = TemplateTracker(
        n_templates=2,
        n_features=4,
        smoothing_factor=0.1
    )
    tracker.initialize(X_init)
    
    template_probs = np.array([0.6, 0.4])
    
    mixture_mean, mixture_cov = tracker.compute_mixture_moments(template_probs)
    
    assert mixture_mean.shape == (4,)
    assert mixture_cov.shape == (4, 4)
    
    # Check that mixture mean is weighted average
    expected_mean = 0.6 * tracker.template_means[0] + 0.4 * tracker.template_means[1]
    assert np.allclose(mixture_mean, expected_mean)


def test_update_templates():
    """Test template updating with exponential smoothing."""
    np.random.seed(42)
    X_init = np.random.randn(100, 4)
    
    tracker = TemplateTracker(
        n_templates=2,
        n_features=4,
        smoothing_factor=0.2
    )
    tracker.initialize(X_init)
    
    # Store initial templates
    initial_means = tracker.template_means.copy()
    initial_covs = tracker.template_covs.copy()
    
    # Create component parameters
    component_means = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0, 2.0]
    ])
    component_covs = np.array([np.eye(4) * 2 for _ in range(2)])
    component_probs = np.array([0.5, 0.5])
    mapping = np.array([0, 1])
    
    # Update templates
    tracker.update_templates(component_means, component_covs, component_probs, mapping)
    
    # Templates should have changed
    assert not np.allclose(tracker.template_means, initial_means)
    assert not np.allclose(tracker.template_covs, initial_covs)


def test_process_hmm_output():
    """Test complete HMM output processing pipeline."""
    np.random.seed(42)
    X_init = np.random.randn(100, 4)
    
    tracker = TemplateTracker(
        n_templates=2,
        n_features=4,
        smoothing_factor=0.1
    )
    tracker.initialize(X_init)
    
    # Create HMM output
    component_means = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5, 0.5]
    ])
    component_covs = np.array([np.eye(4) for _ in range(3)])
    component_probs = np.array([0.3, 0.5, 0.2])
    
    result = tracker.process_hmm_output(
        component_means, component_covs, component_probs
    )
    
    # Check output structure
    assert 'mixture_mean' in result
    assert 'mixture_cov' in result
    assert 'template_probs' in result
    assert 'mapping' in result
    assert 'dominant_template' in result
    
    # Check shapes
    assert result['mixture_mean'].shape == (4,)
    assert result['mixture_cov'].shape == (4, 4)
    assert result['template_probs'].shape == (2,)
    assert result['mapping'].shape == (3,)
    
    # Check probabilities sum to 1
    assert np.abs(np.sum(result['template_probs']) - 1.0) < 1e-6


def test_template_tracker_multiple_updates():
    """Test that templates evolve over multiple updates."""
    np.random.seed(42)
    X_init = np.random.randn(100, 4)
    
    tracker = TemplateTracker(
        n_templates=2,
        n_features=4,
        smoothing_factor=0.1
    )
    tracker.initialize(X_init)
    
    initial_means = tracker.template_means.copy()
    
    # Perform multiple updates
    for _ in range(10):
        component_means = np.random.randn(2, 4)
        component_covs = np.array([np.eye(4) for _ in range(2)])
        component_probs = np.array([0.5, 0.5])
        
        tracker.process_hmm_output(component_means, component_covs, component_probs)
    
    # Templates should have evolved
    assert not np.allclose(tracker.template_means, initial_means)


def test_template_covariance_positive_definite():
    """Test that template covariances remain positive definite."""
    np.random.seed(42)
    X_init = np.random.randn(100, 4)
    
    tracker = TemplateTracker(
        n_templates=2,
        n_features=4,
        smoothing_factor=0.1,
        regularization=1e-6
    )
    tracker.initialize(X_init)
    
    # Perform updates
    for _ in range(5):
        component_means = np.random.randn(2, 4)
        component_covs = np.array([np.eye(4) for _ in range(2)])
        component_probs = np.array([0.5, 0.5])
        
        tracker.process_hmm_output(component_means, component_covs, component_probs)
    
    # Check that all template covariances are positive definite
    for g in range(tracker.n_templates):
        eigenvalues = np.linalg.eigvalsh(tracker.template_covs[g])
        assert np.all(eigenvalues > 0), \
            f"Template {g} covariance is not positive definite"
