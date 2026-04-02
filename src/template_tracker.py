"""Regime template tracking module.

This module implements the novel regime identity tracking mechanism using
2-Wasserstein distance and exponential smoothing, as specified in the methodology.
"""

import numpy as np
from sklearn.cluster import KMeans
from typing import Tuple, Dict
from src.wasserstein import find_closest_template, wasserstein_distance_gaussian


class TemplateTracker:
    """Tracks regime templates using Wasserstein distance and exponential smoothing.
    
    Maintains G persistent templates and maps HMM components to them at each time step.
    """
    
    def __init__(
        self,
        n_templates: int,
        n_features: int,
        smoothing_factor: float = 0.1,
        regularization: float = 1e-6,
        init_method: str = "kmeans"
    ):
        """Initialize template tracker.
        
        Args:
            n_templates: Number of persistent templates (G)
            n_features: Dimension of feature space
            smoothing_factor: η for exponential smoothing
            regularization: Regularization for covariance matrices
            init_method: Initialization method ("kmeans" or "random")
        """
        self.n_templates = int(n_templates)
        self.n_features = int(n_features)
        self.smoothing_factor = float(smoothing_factor)
        self.regularization = float(regularization)
        self.init_method = str(init_method)
        
        # Template parameters: initialized in initialize()
        self.template_means = None  # (G, d)
        self.template_covs = None   # (G, d, d)
        self.initialized = False
    
    def initialize(self, X_init: np.ndarray):
        """Initialize templates from initial data.
        
        Args:
            X_init: Initial feature matrix for initialization (n_samples, n_features)
        """
        if self.init_method == "kmeans":
            # Use K-means clustering to initialize template means
            kmeans = KMeans(
                n_clusters=self.n_templates,
                random_state=42,
                n_init=10
            )
            kmeans.fit(X_init)
            self.template_means = kmeans.cluster_centers_
            
            # Initialize covariances as cluster covariances
            self.template_covs = np.zeros((self.n_templates, self.n_features, self.n_features))
            labels = kmeans.labels_
            
            for g in range(self.n_templates):
                cluster_data = X_init[labels == g]
                if len(cluster_data) > 1:
                    self.template_covs[g] = np.cov(cluster_data.T) + \
                                           self.regularization * np.eye(self.n_features)
                else:
                    # Fallback: use overall covariance
                    self.template_covs[g] = np.cov(X_init.T) + \
                                           self.regularization * np.eye(self.n_features)
        
        elif self.init_method == "random":
            # Random initialization
            self.template_means = np.random.randn(self.n_templates, self.n_features)
            self.template_covs = np.array([
                np.eye(self.n_features) for _ in range(self.n_templates)
            ])
        
        else:
            raise ValueError(f"Unknown initialization method: {self.init_method}")
        
        self.initialized = True
    
    def map_components_to_templates(
        self,
        component_means: np.ndarray,
        component_covs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Map HMM components to closest templates using Wasserstein distance.
        
        For each component k, find g(k) = argmin_g W₂(N(μ_k, Σ_k), N(μ_g, Σ_g))
        
        Args:
            component_means: HMM component means (K, d)
            component_covs: HMM component covariances (K, d, d)
            
        Returns:
            Tuple of (mapping, distances)
            - mapping: (K,) array of template indices
            - distances: (K,) array of Wasserstein distances
        """
        if not self.initialized:
            raise RuntimeError("Templates not initialized. Call initialize() first.")
        
        n_components = len(component_means)
        mapping = np.zeros(n_components, dtype=int)
        distances = np.zeros(n_components)
        
        for k in range(n_components):
            closest_idx, dist = find_closest_template(
                component_means[k],
                component_covs[k],
                self.template_means,
                self.template_covs,
                regularization=self.regularization
            )
            mapping[k] = closest_idx
            distances[k] = dist
        
        return mapping, distances
    
    def aggregate_probabilities(
        self,
        component_probs: np.ndarray,
        mapping: np.ndarray
    ) -> np.ndarray:
        """Aggregate component probabilities to template probabilities.
        
        p_{t,g} = Σ_{k: g(k)=g} p_{t,k}
        
        Args:
            component_probs: Component probabilities (K,)
            mapping: Component-to-template mapping (K,)
            
        Returns:
            Template probabilities (G,)
        """
        template_probs = np.zeros(self.n_templates)
        
        for k, g in enumerate(mapping):
            template_probs[g] += component_probs[k]
        
        return template_probs
    
    def compute_update_targets(
        self,
        component_means: np.ndarray,
        component_covs: np.ndarray,
        component_probs: np.ndarray,
        mapping: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute weighted update targets for each template.
        
        For each template g, compute weighted average of assigned components:
        μ̄_{t,g} = Σ_{k: g(k)=g} (p_{t,k} / p_{t,g}) * μ_k
        Σ̄_{t,g} = Σ_{k: g(k)=g} (p_{t,k} / p_{t,g}) * Σ_k
        
        Args:
            component_means: HMM component means (K, d)
            component_covs: HMM component covariances (K, d, d)
            component_probs: Component probabilities (K,)
            mapping: Component-to-template mapping (K,)
            
        Returns:
            Tuple of (target_means, target_covs)
        """
        target_means = np.zeros((self.n_templates, self.n_features))
        target_covs = np.zeros((self.n_templates, self.n_features, self.n_features))
        
        # Aggregate probabilities
        template_probs = self.aggregate_probabilities(component_probs, mapping)
        
        for g in range(self.n_templates):
            # Find components assigned to this template
            assigned = (mapping == g)
            
            if np.any(assigned) and template_probs[g] > 1e-10:
                # Compute weighted average
                weights = component_probs[assigned] / template_probs[g]
                
                target_means[g] = np.average(
                    component_means[assigned],
                    axis=0,
                    weights=weights
                )
                
                # Weighted average of covariances
                for k_idx, k in enumerate(np.where(assigned)[0]):
                    target_covs[g] += weights[k_idx] * component_covs[k]
            else:
                # No components assigned: keep current template
                target_means[g] = self.template_means[g]
                target_covs[g] = self.template_covs[g]
        
        return target_means, target_covs
    
    def update_templates(
        self,
        component_means: np.ndarray,
        component_covs: np.ndarray,
        component_probs: np.ndarray,
        mapping: np.ndarray
    ):
        """Update templates using exponential smoothing.
        
        μ_g ← (1-η)μ_g + η μ̄_{t,g}
        Σ_g ← (1-η)Σ_g + η Σ̄_{t,g}
        
        Args:
            component_means: HMM component means (K, d)
            component_covs: HMM component covariances (K, d, d)
            component_probs: Component probabilities (K,)
            mapping: Component-to-template mapping (K,)
        """
        # Compute update targets
        target_means, target_covs = self.compute_update_targets(
            component_means, component_covs, component_probs, mapping
        )
        
        # Exponential smoothing update
        self.template_means = (1 - self.smoothing_factor) * self.template_means + \
                             self.smoothing_factor * target_means
        
        self.template_covs = (1 - self.smoothing_factor) * self.template_covs + \
                            self.smoothing_factor * target_covs
        
        # Ensure covariances remain positive definite
        for g in range(self.n_templates):
            self.template_covs[g] += self.regularization * np.eye(self.n_features)
    
    def compute_mixture_moments(
        self,
        template_probs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute mixture mean and covariance from template probabilities.
        
        μ_t = Σ_g p_{t,g} μ_g
        Σ_t = Σ_g p_{t,g} Σ_g
        
        Args:
            template_probs: Template probabilities (G,)
            
        Returns:
            Tuple of (mixture_mean, mixture_cov)
        """
        mixture_mean = np.sum(
            template_probs[:, np.newaxis] * self.template_means,
            axis=0
        )
        
        mixture_cov = np.sum(
            template_probs[:, np.newaxis, np.newaxis] * self.template_covs,
            axis=0
        )
        
        return mixture_mean, mixture_cov
    
    def process_hmm_output(
        self,
        component_means: np.ndarray,
        component_covs: np.ndarray,
        component_probs: np.ndarray
    ) -> Dict:
        """Process HMM output through template tracking.
        
        Complete pipeline:
        1. Map components to templates
        2. Aggregate probabilities
        3. Compute mixture moments
        4. Update templates
        
        Args:
            component_means: HMM component means (K, d)
            component_covs: HMM component covariances (K, d, d)
            component_probs: Component probabilities (K,)
            
        Returns:
            Dictionary with:
            - mixture_mean: (d,)
            - mixture_cov: (d, d)
            - template_probs: (G,)
            - mapping: (K,)
            - dominant_template: int
        """
        # Map components to templates
        mapping, distances = self.map_components_to_templates(
            component_means, component_covs
        )
        
        # Aggregate probabilities
        template_probs = self.aggregate_probabilities(component_probs, mapping)
        
        # Compute mixture moments
        mixture_mean, mixture_cov = self.compute_mixture_moments(template_probs)
        
        # Update templates
        self.update_templates(
            component_means, component_covs, component_probs, mapping
        )
        
        # Find dominant template
        dominant_template = np.argmax(template_probs)
        
        return {
            'mixture_mean': mixture_mean,
            'mixture_cov': mixture_cov,
            'template_probs': template_probs,
            'mapping': mapping,
            'dominant_template': dominant_template,
            'wasserstein_distances': distances
        }
