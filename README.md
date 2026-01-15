# BReFT: Bayesian Representation Fine-Tuning

This repository implements **Bayesian Representation Fine-Tuning (BReFT)**, a framework that combines the parameter efficiency of ReFT with the rigorous uncertainty quantification of the Laplace Approximation.

## Overview

BReFT applies a **post-hoc K-FAC Laplace Approximation** directly on the low-rank intervention subspace of ReFT. By exploiting the compact geometry of the Stiefel manifold and the linearity of the core intervention, it delivers scalable and exact curvature estimation for Large Language Models (LLMs) with minimal computational overhead.

## Key Features

-   **Stiefel Manifold Awareness**: Incorporates geometric corrections for the orthogonal basis using Givens rotations.
-   **Exact Curvature**: Uses Kronecker-Factored Approximate Curvature (K-FAC) on the linear core.
-   **Validation-Robust Design**: Optimizes prior precision per layer to maximize validation likelihood, preventing overconfidence.
-   **Efficiency**: Requires only a single Hessian computation per layer, unlike LoRA which needs separate Hessians for Q, K, V, O.

## Files

-   `reft_laplace_given.py`: The main implementation of BReFT, including:
    -   JIT-compiled Givens rotation kernels (Numba).
    -   Memory-efficient custom Autograd for sequential rotations.
    -   Analytic Riemannian Hessian corrections.
    -   Low-Rank Woodbury inversion for exact posterior estimation.
-   `benchmark/`: Contains scripts for running commonsense reasoning benchmarks (ARC, BoolQ, OBQA, Winogrande).

## Requirements

(See `requirements.txt`)
-   `torch`
-   `transformers`
-   `pyreft`
-   `numba`
-   `datasets`
-   `accelerate`

## Citation

Please check our paper "Bayesian Representation Fine-Tuning for Large Language Models" for details.
