# =============================================================================
# ReFT Laplace with CORRECT Givens Representation - OPTIMIZED VERSION
# Based on paper arXiv 1710.09443
#
# PERFORMANCE OPTIMIZATIONS:
# 1. torch.jit.script for Givens loops (eliminates Python overhead)
# 2. Hutchinson estimator for diagonal Hessian (O(k) backward passes)
# =============================================================================
    
import os
os.environ["http_proxy"] = "http://10.127.12.17:3128"
os.environ["https_proxy"] = "http://10.127.12.17:3128"
os.environ["HTTP_PROXY"] = "http://10.127.12.17:3128"
os.environ["HTTPS_PROXY"] = "http://10.127.12.17:3128"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np 
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorWithPadding,
)
import pyreft
from pyreft.dataset import get_intervention_locations
from accelerate import Accelerator
from accelerate.utils import set_seed


# ==============================================================================
# MONKEY PATCHES
# ==============================================================================
import pyvene.models.intervenable_base
def safe_str(self):
    return f"<{self.__class__.__name__} (Patched)>"
pyvene.models.intervenable_base.BaseModel.__str__ = safe_str
print("[System] Applied PyVene patch.")


# ==============================================================================
# JIT-Compiled Givens Functions with Manual Backward
# ==============================================================================
try:
    from numba import njit, prange
    import numba
    print("[System] Numba detected. Using optimized Givens kernels.")
except ImportError:
    print("[System] Numba not found. Please install numba for acceleration.")
    # Fallback or exit
    
@njit(fastmath=True)
def givens_forward_numba(angles, n, p):
    """
    Forward: Angles -> Y
    """
    d = angles.shape[0]
    Y = np.eye(n, p, dtype=np.float32)
    idx = d - 1
    
    for i in range(p - 1, -1, -1):
        for j in range(n - 1, i, -1):
            theta = angles[idx]
            c = np.cos(theta)
            s = np.sin(theta)
            
            # Rotation in (i,j) plane
            # Y[i] = c*Yi - s*Yj
            # Y[j] = s*Yi + c*Yj
            for k in range(p):
                val_i = Y[i, k]
                val_j = Y[j, k]
                Y[i, k] = c * val_i - s * val_j
                Y[j, k] = s * val_i + c * val_j
            
            idx -= 1
    return Y

@njit(fastmath=True)
def givens_backward_numba(grad_Y, Y, angles, n, p):
    """
    Backward: dL/dY, Y, Angles -> dL/dTheta
    Using the adjoint method logic.
    Ref: 'Differentiation of the Givens Decomposition', but adapted.
    
    Actually, we need to replay the rotations in reverse or use the fact that
    Givens rotations are their own inverse (transpose).
    
    Let M = grad_Y. We need to project M onto the tangent space of each rotation.
    """
    d = angles.shape[0]
    grad_angles = np.zeros(d, dtype=np.float32)
    
    # We need to reconstruct intermediate Y's or propagate M backwards.
    # Propagating M backwards (adjoint) is better.
    # M_new = G^T * M
    # grad_theta = Trace(M^T * dG/dtheta * Y_prev)
    
    # This is complex because we need the Y state at each step.
    # But we can recover Y state by "un-rotating" the final Y! 
    # Because rotations are invertible.
    
    current_Y = Y.copy()
    current_M = grad_Y.copy()
    
    idx = 0 # Start from first angle (reverse of forward's d-1)
    
    # Forward loop was: for i in p-1..0, for j in n-1..i
    # So Backward loop should be: for i in 0..p-1, for j in i+1..n
    # And we strictly follow the same order of rotations to peel them off.
    
    # Wait, Forward loop direction:
    # Outer: i goes p-1 -> 0
    # Inner: j goes n-1 -> i+1
    # Last applied: (i=0, j=1) (at idx=0) if we indexed decreasingly.
    # Let's check forward indexing again. 
    # Forward: idx starts at d-1. First loop i=p-1.
    # The LAST applied rotation is i=0, j=1 (idx=0).
    
    # So for backward, we start from the LAST applied rotation (idx=0)
    # and peel it off.
    
    # Order of peeling:
    # i goes 0 -> p-1
    # j goes i+1 -> n
    
    for i in range(p):
        for j in range(i + 1, n):
            theta = angles[idx] # Corresponds to i,j
            c = np.cos(theta)
            s = np.sin(theta)
            
            # 1. Compute derivative w.r.t theta
            # dG/dtheta behaves like a rotation by theta + pi/2
            # G(theta) = [[c, -s], [s, c]]
            # G'(theta) = [[-s, -c], [c, -s]]
            
            # The contribution to gradient is Trace(M^T * dG * Y_prev)
            # But M and Y are (n, p). The rotation only affects rows i, j.
            # term = sum_k ( M[i,k] * dY[i,k] + M[j,k] * dY[j,k] )
            # dY[i] = -s*Y_prev[i] - c*Y_prev[j]
            # dY[j] = c*Y_prev[i] - s*Y_prev[j]
            
            # BUT wait, current_Y is Y_final. We need Y_prev.
            # Y_final = G * Y_prev => Y_prev = G^T * Y_final
            # So first UN-ROTATE current_Y to get Y_prev.
            
            # Un-rotate current_Y (Inverse Givens):
            # Y_prev = G(-theta) * Y_curr
            # i-row: c * Yi + s * Yj
            # j-row: -s * Yi + c * Yj
            
            Y_i_curr = current_Y[i].copy()
            Y_j_curr = current_Y[j].copy()
            
            Y_i_prev = c * Y_i_curr + s * Y_j_curr
            Y_j_prev = -s * Y_i_curr + c * Y_j_curr
            
            # Now compute gradient contribution using Y_prev and current_M
            # grad_theta = M[i] \cdot dY[i] + M[j] \cdot dY[j]
            # dY[i] (forward) = c * Y_i_prev - s * Y_j_prev (Wait, forward formulas?)
            # Forward: Y[i] = c*Yi_old - s*Yj_old
            #          Y[j] = s*Yi_old + c*Yj_old
            # deriv: dY[i] = -s*Yi_old - c*Yj_old
            #        dY[j] = c*Yi_old - s*Yj_old
            
            term1 = np.dot(current_M[i], -s * Y_i_prev - c * Y_j_prev)
            term2 = np.dot(current_M[j], c * Y_i_prev - s * Y_j_prev)
            grad_angles[idx] = term1 + term2
            
            # Finally, backprop M: M_prev = G^T * M_curr
            # Same un-rotation as Y!
            M_i_curr = current_M[i].copy()
            M_j_curr = current_M[j].copy()
            
            current_M[i] = c * M_i_curr + s * M_j_curr
            current_M[j] = -s * M_i_curr + c * M_j_curr
            
            # Update Y state for next step
            current_Y[i] = Y_i_prev
            current_Y[j] = Y_j_prev
            
            idx += 1
            
    return grad_angles



@torch.jit.script
def Y_to_givens_jit(Y: torch.Tensor) -> torch.Tensor:
    """
    JIT-compiled inverse Givens transform.
    Converts orthonormal matrix Y to Givens angles (like QR decomposition).
    """
    n = Y.shape[0]
    p = Y.shape[1]
    d = n * p - p * (p + 1) // 2
    angles = torch.zeros(d, device=Y.device, dtype=Y.dtype)
    
    Y_work = Y.clone()
    idx = 0
    
    for i in range(p):
        for j in range(i + 1, n):
            theta = torch.atan2(Y_work[j, i], Y_work[i, i])
            angles[idx] = theta
            
            c = torch.cos(theta)
            s = torch.sin(theta)
            row_i = Y_work[i].clone()
            row_j = Y_work[j].clone()
            Y_work[i] = c * row_i + s * row_j
            Y_work[j] = -s * row_i + c * row_j
            
            idx = idx + 1
    
    return angles


@torch.jit.script
def compute_log_jacobian(angles: torch.Tensor, jac_weights: torch.Tensor) -> torch.Tensor:
    """
    Compute log|J| = sum (j-i-1) * log|cos(theta)|
    """
    cos_angles = torch.cos(angles)
    log_jac = (jac_weights * torch.log(torch.abs(cos_angles) + 1e-8)).sum()
    return log_jac


# ==============================================================================
# Precompute Jacobian Weights
# ==============================================================================
def precompute_jac_weights(n: int, p: int, dtype, device) -> torch.Tensor:
    """Precompute (j-i-1) weights for log-Jacobian"""
    weights = []
    for i in range(p):
        for j in range(i + 1, n):
            weights.append(j - i - 1)
    return torch.tensor(weights, dtype=dtype, device=device)


# ==============================================================================
# PyTorch Autograd Function Wrapper
# ==============================================================================
class GivensAutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, angles, n, p):
        # Convert to numpy for Numba
        angles_np = angles.detach().cpu().numpy().astype(np.float32)
        
        # Run specialized Numba kernel
        # Note: We need a way to call the kernel. Check if numba is available.
        # For safety, we can define a pure Python fallback or assume numba works.
        # Here we assume numba functions from above are defined.
        
        Y_np = givens_forward_numba(angles_np, n, p)
        
        Y = torch.from_numpy(Y_np)
        
        # Save for backward: Y, angles, n, p
        ctx.save_for_backward(Y, angles)
        ctx.n = n
        ctx.p = p
        
        return Y.to(angles.device)

    @staticmethod
    def backward(ctx, grad_Y):
        Y, angles = ctx.saved_tensors
        n = ctx.n
        p = ctx.p
        
        # Convert gradients to numpy
        grad_Y_np = grad_Y.detach().cpu().numpy().astype(np.float32)
        Y_np = Y.detach().cpu().numpy().astype(np.float32)
        angles_np = angles.detach().cpu().numpy().astype(np.float32)
        
        # Run manual backward kernel
        grad_angles_np = givens_backward_numba(grad_Y_np, Y_np, angles_np, n, p)
        
        grad_angles = torch.from_numpy(grad_angles_np).to(angles.device)
        
        return grad_angles, None, None

# ==============================================================================
# Optimized Givens ReFT Intervention
# ==============================================================================
class GivensReftIntervention(nn.Module):
    """
    Optimized Givens perturbation wrapper using Manual Gradient Backward.
    Complexity: O(d) instead of O(d) graph traversal.
    """
    def __init__(self, original_intervention, embed_dim, low_rank_dim):
        super().__init__()
        # Copy pyvene attributes
        self.is_source_constant = getattr(original_intervention, 'is_source_constant', True)
        self.is_repr_distributed = getattr(original_intervention, 'is_repr_distributed', True)
        self.keep_last_dim = getattr(original_intervention, 'keep_last_dim', True)
        self.use_fast = getattr(original_intervention, 'use_fast', False)
        self.embed_dim = embed_dim
        
        # learned_source
        self.learned_source = original_intervention.learned_source
        self.dropout = original_intervention.dropout
        self.act_fn = original_intervention.act_fn
        
        # Convert R_MAP to Givens angles (one-time cost)
        # CRITICAL FIX: Access .weight (property) to get orthogonal matrix, NOT .data (raw params)
        # Raw params are not orthogonal and will cause accuracy drop!
        ortho_weight = original_intervention.rotate_layer.weight
        
        # Ensure shape (n, p) with n > p (Orthonormal Columns)
        # Linear layer (4096, 4) typically has weight (4, 4096)
        if ortho_weight.shape[0] < ortho_weight.shape[1]:
            R_map = ortho_weight.T.detach().clone()
        else:
            R_map = ortho_weight.detach().clone()
            
        # Convert R_MAP to Givens angles (one-time cost)
        target_dtype = self.learned_source.weight.dtype
        target_device = self.learned_source.weight.device
        
        # Use JIT-compiled inverse transform (still useful for init)
        angles_map = Y_to_givens_jit(R_map.to(torch.float32))
        self.register_buffer('angles_map', angles_map.to(target_dtype))
        
        # Trainable delta angles
        n, p = embed_dim, low_rank_dim
        d = n * p - p * (p + 1) // 2
        self.delta_angles = nn.Parameter(torch.zeros(d, dtype=target_dtype, device=target_device))
        
        # Store dimensions
        self.n = n
        self.p = p
        self.d = d
        
        # Precompute Jacobian weights - register as buffer so it moves with model
        jac_weights = precompute_jac_weights(n, p, target_dtype, target_device)
        self.register_buffer('_jac_weights', jac_weights)
        
        print(f"[GivensReftIntervention] n={n}, p={p}, d={d} (Manual Autograd Optimized)")
    
    def get_rotation_and_log_jac(self, override_angles=None):
        """
        Get current rotation matrix and log-Jacobian.
        
        Args:
            override_angles: Optional external angles tensor. If provided, uses these
                            instead of angles_map + delta_angles. This allows 
                            differentiable sampling for prior optimization.
        """
        if override_angles is not None:
            total_angles = override_angles.float()
        else:
            total_angles = (self.angles_map + self.delta_angles).float()
        
        jac_weights = self._jac_weights.float()
        
        # Use Manual Autograd Function which calls Numba internally
        R = GivensAutogradFunction.apply(total_angles, self.n, self.p)
        
        # JIT-compiled log-Jacobian
        log_jac = compute_log_jacobian(total_angles, jac_weights)
        
        return R.to(self.delta_angles.device), log_jac.to(self.delta_angles.device)
    
    def forward(self, base, source=None, subspaces=None, override_angles=None):
        """
        Forward pass with optional angle override for differentiable sampling.
        """
        R, _ = self.get_rotation_and_log_jac(override_angles=override_angles)
        R = R.to(base.dtype)
        
        rotated_base = base @ R
        learned = self.act_fn(self.learned_source(base))
        output = base + torch.matmul(
            (learned - rotated_base).to(R.dtype), 
            R.T
        )
        
        return self.dropout(output.to(base.dtype))
    
    def compute_orthogonality_error(self):
        with torch.no_grad():
            R, _ = self.get_rotation_and_log_jac()
            I = torch.eye(self.p, device=R.device, dtype=R.dtype)
            return torch.norm(R.T @ R - I, p='fro').item()


# ==============================================================================
# Hutchinson Estimator for Diagonal Hessian (O(k) backward passes instead of O(d))
# ==============================================================================
# ==============================================================================
# Analytic Hessian for Log-Jacobian (Diagonal)
# ==============================================================================
def compute_analytic_diagonal_hessian(model):
    """
    Compute analytic diagonal Hessian of -LogJacobian w.r.t angles.
    H_ii = d^2(-log|J|)/dtheta_i^2 = w_i * sec^2(theta_i)
    
    This term acts as a barrier/regularizer arising from the manifold geometry.
    It is positive definite.
    """
    hessians = []
    
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            # H = w * (1 + tan^2(theta))
            theta = intervention.angles_map + intervention.delta_angles
            w = intervention._jac_weights
            
            # Using torch operations (element-wise, fast enough without Numba)
            tan_theta = torch.tan(theta)
            sec2_theta = 1 + tan_theta**2
            
            h_ii = w * sec2_theta
            hessians.append(h_ii.detach())
            
    return hessians


# ==============================================================================
# ==============================================================================
# Low-Rank Laplace: Jacobian Computation and Woodbury Inversion
# ==============================================================================

def compute_jacobian_from_loader(model, data_loader, accelerator, max_samples=200):
    """
    Compute Jacobian J = ∂f/∂θ for a subset of data.
    
    Returns:
        J: Tensor (n_samples * n_classes, total_params) on CPU
        f_mu: MAP logits (n_samples, n_classes) on CPU
        labels: Labels (n_samples,) on CPU
    """
    print(f"\n[Computing Jacobian] max_samples={max_samples}")
    
    model.eval()
    
    # Count total Givens params
    total_params = 0
    layer_sizes = []
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            num_angles = intervention.delta_angles.numel()
            layer_sizes.append(num_angles)
            total_params += num_angles
    
    all_jacobians = []
    all_logits = []
    all_labels = []
    sample_count = 0
    
    from tqdm import tqdm
    
    # We iterate through the loader until we have enough samples
    for batch in tqdm(data_loader, desc="Computing Jacobians"):
        if sample_count >= max_samples:
            break
            
        labels = batch.pop('labels')
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}
        bs = batch['input_ids'].shape[0]
        
        # For each sample in batch
        for i in range(bs):
            if sample_count >= max_samples:
                break
            
            # Extract sample
            sample_input = {k: v[i:i+1] for k, v in batch.items()}
            sample_label = labels[i:i+1]
            
            # Enable gradients
            for key, intervention in model.reft_model.interventions.items():
                if isinstance(intervention, GivensReftIntervention):
                    intervention.delta_angles.requires_grad_(True)
            
            # Forward
            logits = model(**sample_input)  # (1, n_classes)
            n_classes = logits.shape[1]
            
            all_logits.append(logits.detach().cpu())
            all_labels.append(sample_label.cpu())
            
            # Jacobian per class
            sample_jacobian = []
            for c in range(n_classes):
                model.zero_grad()
                logits[0, c].backward(retain_graph=(c < n_classes - 1))
                
                grads = []
                for key, intervention in model.reft_model.interventions.items():
                    if isinstance(intervention, GivensReftIntervention):
                        if intervention.delta_angles.grad is not None:
                            grads.append(intervention.delta_angles.grad.flatten().detach().cpu())
                        else:
                            grads.append(torch.zeros(intervention.delta_angles.numel()))
                grad_vector = torch.cat(grads)
                sample_jacobian.append(grad_vector)
            
            # (n_classes, n_params)
            sample_jacobian = torch.stack(sample_jacobian, dim=0)
            all_jacobians.append(sample_jacobian)
            
            sample_count += 1
            
            # Zero grad
            for key, intervention in model.reft_model.interventions.items():
                if isinstance(intervention, GivensReftIntervention):
                    if intervention.delta_angles.grad is not None:
                        intervention.delta_angles.grad.zero_()

    # Disable gradients
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            intervention.delta_angles.requires_grad_(False)
            
    J = torch.cat(all_jacobians, dim=0).float()
    f_mu = torch.cat(all_logits, dim=0).float()
    labels = torch.cat(all_labels, dim=0).long()
    
    print(f"  J shape: {J.shape}, Mem: {J.numel()*4/1e9:.2f} GB")
    
    return J, f_mu, labels


def optimize_prior_precision_lowrank_glm(
    theta_map, H_geo_diag, 
    J_train, H_scale_factor,  # Hessian construction
    J_val, val_f_mu, val_labels,  # Validation NLL
    device='cuda', n_steps=100, lr=0.1, init_precision=1.0,
    n_functional_samples=100
):
    """
    Optimize prior_precision (λ) using GLM NLL on validation set (Functional Space).
    
    1. Construct Posterior Precision P(λ):
       P = H_lik + H_prior = (scale * J_train^T J_train) + diag(H_geo + λ)
       
    2. Compute Functional Variance for Validation Set:
       f_var = J_val @ P^{-1} @ J_val^T
       Using Woodbury: 
       P^{-1} = D^{-1} - D^{-1} J_t^T (I/scale + J_t D^{-1} J_t^T)^{-1} J_t D^{-1}
       
    3. Sample in Functional Space & Compute NLL:
       f ~ N(f_mu, f_var)
       NLL = -log p(y|f)
       
    Args:
        theta_map: (params,)
        H_geo_diag: (params,)
        J_train: (n_train, params)
        H_scale_factor: float (N_total_train / n_train)
        J_val: (n_val, params) check dim
        val_f_mu: (n_val_samples, n_classes)
        val_labels: (n_val_samples,)
    """
    print(f"\n[Optimizing Prior Precision (GLM Functional Space)]")
    print(f"  steps={n_steps}, lr={lr}, init={init_precision}")
    print(f"  Hessian Scale Factor: {H_scale_factor:.2f}")
    
    # Move to device
    H_geo = H_geo_diag.to(device)
    J_t = J_train.to(device)
    J_v = J_val.to(device)
    f_mu = val_f_mu.to(device)
    labels = val_labels.to(device)
    
    n_train_data = J_t.shape[0]
    n_classes = val_f_mu.shape[1]  # Infer from validation logits
    n_val_samples = J_v.shape[0] // n_classes  # J_v is (samples*classes, params)
    
    # Reshape J_v for batch multiplication: (val_samples, classes, params)
    J_v_reshaped = J_v.view(n_val_samples, n_classes, -1)
    
    # Log-space parameterization
    log_precision = torch.tensor(np.log(init_precision), device=device, 
                                  dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([log_precision], lr=lr)
    
    for step in range(n_steps):
        optimizer.zero_grad()
        precision = torch.exp(log_precision)
        
        # 1. Build D = diag(H_geo + λ)
        D = H_geo + precision
        D_inv = 1.0 / D.clamp(min=1e-6)
        
        # 2. Woodbury for P^{-1}
        # Middle term: M = (I/scale + J_t D^{-1} J_t^T)
        scale_inv = 1.0 / H_scale_factor
        
        # J_t @ D^{-1}
        J_t_D_inv = J_t * D_inv.unsqueeze(0)
        
        # M = scale_inv * I + J_t D^{-1} J_t^T
        middle = J_t_D_inv @ J_t.T
        middle.diagonal().add_(scale_inv)
        
        # Cholesky of middle
        L_middle = torch.linalg.cholesky(middle + 1e-6*torch.eye(n_train_data, device=device))
        
        # 3. Compute Functional Variance for Validation: J_v P^{-1} J_v^T
        # term1 = J_v D^{-1} J_v^T (per sample)
        # term2 = (J_v D^{-1} J_t^T) M^{-1} (J_t D^{-1} J_v^T)
        
        # We process J_v in one go (assuming it fits in memory, typically small)
        # J_v_reshaped: (N, C, P)
        
        # A = J_v @ D^{-1} @ J_t^T : (N, C, P) @ (P, N_t) -> (N, C, N_t)
        # Careful with memory here. N*C*N_t = 50*4*800 * 4 bytes = 0.6MB. Tiny.
        J_v_D_inv = J_v_reshaped * D_inv.view(1, 1, -1)
        A = J_v_D_inv @ J_t.T # (N, C, N_t)
        
        # Solve M X = A^T -> X = M^{-1} A^T
        # We need to solve for each sample. 
        # Reshape A to (N*C, N_t)
        A_flat = A.view(-1, n_train_data)
        X_flat = torch.cholesky_solve(A_flat.T, L_middle).T # (N*C, N_t)
        X = X_flat.view(n_val_samples, n_classes, n_train_data)
        
        # term2 = A @ X^T (per sample matrix mul)
        # A: (N, C, N_t), X: (N, C, N_t) -> A @ X.transpose(-1,-2) -> (N, C, C)
        term2 = torch.matmul(A, X.transpose(1, 2))
        
        # term1 = J_v @ D^{-1} @ J_v^T
        # J_v_reshaped: (N, C, P)
        # J_v_D_inv: (N, C, P)
        term1 = torch.matmul(J_v_D_inv, J_v_reshaped.transpose(1, 2))
        
        f_var = term1 - term2  # (N, C, C)
        
        # 4. Functional Sampling
        # f ~ N(f_mu, f_var)
        # L_f = cholesky(f_var)
        # f = f_mu + L_f @ eps
        L_f = torch.linalg.cholesky(f_var + 1e-6*torch.eye(n_classes, device=device).unsqueeze(0))
        
        # Sample eps: (Samples, N, C)
        eps = torch.randn(n_functional_samples, n_val_samples, n_classes, 1, device=device)
        
        # f_samples: (S, N, C)
        # f_mu: (N, C) -> (1, N, C, 1)
        f_mu_expanded = f_mu.unsqueeze(0).unsqueeze(-1)
        
        # L_f: (N, C, C) -> (1, N, C, C)
        L_f_expanded = L_f.unsqueeze(0)
        
        # delta = L_f @ eps -> (S, N, C, 1)
        delta = torch.matmul(L_f_expanded, eps)
        f_samples = f_mu_expanded + delta
        f_samples = f_samples.squeeze(-1) # (S, N, C)
        
        # 5. NLL
        # probs = softmax(f_samples) -> mean over S
        probs = torch.softmax(f_samples, dim=-1).mean(dim=0) # (N, C)
        
        nll = F.nll_loss(torch.log(probs + 1e-10), labels)
        
        nll.backward()
        optimizer.step()
        
        if step % 10 == 0 or step == n_steps - 1:
            print(f"  Step {step:3d}: λ={precision.item():.4f}, NLL={nll.item():.4f}")
            
    final_precision = torch.exp(log_precision).item()
    print(f"  [Result] Optimized λ: {final_precision:.4f}")
    return final_precision


class LowRankLaplace:
    """
    Low-Rank Laplace Approximation using Woodbury formula.
    
    H = D + J^T J
    H^{-1} = D^{-1} - D^{-1} J^T (I + J D^{-1} J^T)^{-1} J D^{-1}  (Woodbury)
    
    where:
        D = diag(H_geo + λ)  : diagonal prior + geometric term
        J : Jacobian of logits w.r.t. parameters
    """
    
    def __init__(self, D_diag, J, logits=None, H_scale=1.0, device='cuda'):
        """
        Args:
            D_diag: Diagonal of D, shape (total_params,)
            J: Jacobian matrix, shape (n_samples * n_classes, total_params)
            logits: Optional [N*C] or [N, C] logits for Exact GGN correction
            H_scale: Scaling factor (N_total / N_subset)
            device: Device to compute on
        """
        # CRITICAL: Cast to float32 for numerical stability (avoid BFloat16 in Cholesky)
        self.D_diag = D_diag.float().to(device)
        self.J = J.float().to(device)
        self.H_scale = H_scale
        self.device = device
        self.n_data = J.shape[0]
        self.n_params = J.shape[1]
        
        print(f"\n[LowRankLaplace] n_data={self.n_data}, n_params={self.n_params}, scale={H_scale:.2f}")

        # If logits provided, Correct J to J_exact = L^T J where H = L L^T (Exact GGN)
        if logits is not None:
             print("  [Exact GGN] Applying Softmax Hessian correction to Jacobian...")
             self.J = self._compute_exact_ggn_jacobian(self.J, logits)

        # Precompute D^{-1}
        self.D_inv = 1.0 / self.D_diag.clamp(min=1e-6)
        
        # Precompute the middle term: M = (I/scale + J D^{-1} J^T)
        print("  Computing middle term...")
        scale_inv = 1.0 / H_scale
        
        J_D_inv = self.J * self.D_inv.unsqueeze(0)  # (n_data, n_params)
        self.middle = J_D_inv @ self.J.T  # (n_data, n_data)
        self.middle.diagonal().add_(scale_inv)
        
        # Cholesky decomposition for fast solve
        print("  Computing Cholesky decomposition...")
        # Add small jitter for stability
        jitters = [1e-6, 1e-5, 1e-4, 1e-3]
        for jitter in jitters:
            try:
                self.middle_chol = torch.linalg.cholesky(self.middle + jitter * torch.eye(self.n_data, device=device))
                break
            except RuntimeError:
                if jitter == jitters[-1]:
                    raise RuntimeError(f"Cholesky failed even with jitter {jitter}")
                print(f"    Cholesky failed, retrying with jitter {jitter}...")
        
        print("  LowRankLaplace initialized.")

    def _compute_exact_ggn_jacobian(self, J, logits):
        """
        Adjust Jacobian J (assuming MSE) to J_exact (CrossEntropy GGN).
        H_ggn = J^T (diag(p) - p p^T) J = (L^T J)^T (L^T J)
        where L L^T = diag(p) - p p^T.
        
        We compute L (Cholesky of Softmax Hessian) and return J_new = L^T J.
        """
        # 1. Infer N and C
        # J is (N*C, P)
        # logits is (N*C) or (N, C)
        total_rows = J.shape[0]
        
        if logits.dim() == 1:
            # Try to infer C from context? Hard. Assuming user passes shaped logits or we infer 4?
            # ReFT usually 4 choices.
            if total_rows % 4 == 0:
                C = 4
                N = total_rows // 4
            else:
                 print("    [Warning] Could not infer C (not div by 4). Skipping correction.")
                 return J
            probs = torch.softmax(logits.view(N, C).float().to(self.device), dim=-1) # (N, C)
        else:
            N, C = logits.shape
            probs = torch.softmax(logits.float().to(self.device), dim=-1)
            
        if N * C != total_rows:
             print(f"    [Warning] Logits shape ({N}, {C}) mismatch J rows ({total_rows}). Skipping.")
             return J

        # 2. Compute per-sample Hessian H_s = diag(p) - p p^T
        # We need L such that L L^T = H_s.
        # H_s is (N, C, C)
        
        # p_diag: (N, C, C)
        p_diag = torch.diag_embed(probs)
        # p_outer: (N, C, C)
        p_outer = torch.bmm(probs.unsqueeze(2), probs.unsqueeze(1))
        H_s = p_diag - p_outer 
        
        # 3. Cholesky L (N, C, C)
        # H_s is positive semi-definite (rank C-1). We add epsilon for stability.
        H_s += 1e-6 * torch.eye(C, device=self.device).unsqueeze(0)
        try:
            L = torch.linalg.cholesky(H_s) # (N, C, C) lower triangular
        except RuntimeError as e:
            print(f"    [Warning] Softmax Hessian Cholesky failed: {e}. Using MSE approx.")
            return J

        # 4. Multiply J: J_new = L^T J
        # J reshaped: (N, C, P)
        J_reshaped = J.view(N, C, -1)
        
        # J_new[i] = L[i]^T @ J[i]
        # (C, C) @ (C, P) -> (C, P)
        # We use bmm: (N, C, C) @ (N, C, P) -> (N, C, P)
        # L_T is transpose of L
        L_T = L.transpose(1, 2)
        J_new = torch.bmm(L_T, J_reshaped)
        
        # 5. Flatten back
        return J_new.view(N*C, -1)
        
    def functional_variance(self, J_batch):
        """
        Compute functional variance for a batch of Jacobians:
        f_var = J_b P^{-1} J_b^T (per-sample block diagonals only)
        """
        J_b = J_batch.to(self.device).float()
        bs, nc, np = J_b.shape
        J_b_flat = J_b.view(bs*nc, np)
        
        # J_b @ D^{-1}
        J_b_D_inv = J_b_flat * self.D_inv.unsqueeze(0)
        
        # A = J_b @ D^{-1} @ J_train^T
        A = J_b_D_inv @ self.J.T # (bs*nc, n_train)
        
        # X = M^{-1} @ A^T -> solve for X
        X = torch.cholesky_solve(A.T, self.middle_chol).T  # (bs*nc, n_train)
        
        # Compute per-sample (nc x nc) covariance blocks
        f_vars = []
        for i in range(bs):
            idx_start = i * nc
            idx_end = (i+1) * nc
            
            # Sub-matrices for sample i
            J_sub = J_b_flat[idx_start:idx_end] # (nc, np)
            J_sub_D_inv = J_b_D_inv[idx_start:idx_end] # (nc, np)
            A_sub = A[idx_start:idx_end] # (nc, n_train)
            X_sub = X[idx_start:idx_end] # (nc, n_train)
            
            # term1 = J_sub @ D^{-1} @ J_sub^T
            t1 = J_sub_D_inv @ J_sub.T # (nc, nc)
            
            # term2 = A_sub @ M^{-1} @ A_sub^T = A_sub @ X_sub^T
            t2 = A_sub @ X_sub.T # (nc, nc)
            
            f_vars.append(t1 - t2)
            
        return torch.stack(f_vars) # (bs, nc, nc)
    
    def compute_functional_variance(self, J_new):
        """
        Compute predictive variance in function space.
        
        Var[f] = J_new @ H^{-1} @ J_new^T
        
        Using Woodbury:
        = J_new @ D^{-1} @ J_new^T 
          - J_new @ D^{-1} @ J^T @ (I + J D^{-1} J^T)^{-1} @ J @ D^{-1} @ J_new^T
        
        Args:
            J_new: Jacobian for new sample, shape (n_classes, total_params)
            
        Returns:
            Variance matrix, shape (n_classes, n_classes)
        """
        J_new = J_new.to(self.device)
        
        # Term 1: J_new @ D^{-1} @ J_new^T
        J_new_D_inv = J_new * self.D_inv.unsqueeze(0)  # (n_classes, n_params)
        term1 = J_new_D_inv @ J_new.T  # (n_classes, n_classes)
        
        # Term 2: J_new @ D^{-1} @ J^T @ middle^{-1} @ J @ D^{-1} @ J_new^T
        # Let A = J_new @ D^{-1} @ J^T, shape (n_classes, n_data)
        A = J_new_D_inv @ self.J.T
        
        # Solve middle @ X = A^T using Cholesky
        # X = middle^{-1} @ A^T, shape (n_data, n_classes)
        X = torch.cholesky_solve(A.T, self.middle_chol)
        
        # term2 = A @ X = A @ middle^{-1} @ A^T
        term2 = A @ X
        
        return term1 - term2
    
    def sample_parameters(self, n_samples=50, theta_map=None):
        """
        Sample parameters from the posterior: θ ~ N(θ_MAP, H^{-1})
        
        Using the factorization:
        θ = θ_MAP + D^{-1/2} @ (ε - D^{-1/2} J^T @ middle^{-1/2} @ η)
        
        where ε, η ~ N(0, I)
        
        More efficient: use the formula
        θ = θ_MAP + v
        where v ~ N(0, H^{-1})
        
        For sampling from N(0, H^{-1}) with H = D + J^T J:
        We use the conditional sampling trick.
        """
        if theta_map is None:
            theta_map = torch.zeros(self.n_params, device=self.device)
        else:
            theta_map = theta_map.to(self.device)
        
        samples = []
        
        # For each sample, we need to sample from N(0, (D + J^T J)^{-1})
        # This is non-trivial. Use the following approach:
        # 
        # Sample z ~ N(0, D^{-1}) 
        # Compute correction: c = D^{-1} J^T (I + J D^{-1} J^T)^{-1} J z
        # Return z - c
        
        for _ in range(n_samples):
            # Sample z ~ N(0, D^{-1})
            # CRITICAL: Ensure float32 for torch.randn compatibility
            D_diag_sqrt = torch.sqrt(self.D_diag.float())
            z = torch.randn(self.n_params, device=self.device, dtype=torch.float32) / D_diag_sqrt
            
            # Compute J @ z
            Jz = self.J @ z  # (n_data,)
            
            # Solve middle @ w = J @ z
            w = torch.cholesky_solve(Jz.unsqueeze(1), self.middle_chol).squeeze(1)
            
            # Correction: D^{-1} @ J^T @ w
            correction = self.D_inv * (self.J.T @ w)
            
            # Final sample
            theta_sample = theta_map + z - correction
            samples.append(theta_sample)
        
        return torch.stack(samples, dim=0)  # (n_samples, n_params)


# ==============================================================================
# Block-wise (Per-Layer) K-FAC Implementation
# ==============================================================================

class BlockwiseLowRankLaplace:
    """
    Block-wise LowRank Laplace that maintains INDEPENDENT posterior per layer.
    No cross-layer correlations - each layer is treated as a separate problem.
    This enables future joint sampling of Givens (R) and Learned Source (W, b).
    """
    
    def __init__(self, D_diag_layers, J_layers, logits=None, H_scale=1.0, device='cuda'):
        """
        Args:
            D_diag_layers: List of [P_l] tensors (H_geo + lambda per layer)
            J_layers: List of [N*C, P_l] Jacobians per layer
            logits: Optional [N*C] logits for Exact GGN correction
            H_scale: Scaling factor for Hessian (typically 1.0)
        """
        self.n_layers = len(D_diag_layers)
        self.device = device
        self.H_scale = H_scale
        
        # Create independent LowRankLaplace for each layer
        self.layer_laplace = []
        for l, (D_l, J_l) in enumerate(zip(D_diag_layers, J_layers)):
            try:
                laplace_l = LowRankLaplace(
                    D_diag=D_l.float(), 
                    J=J_l.float(),
                    logits=logits, # Pass global logits
                    H_scale=H_scale, 
                    device=device
                )
                self.layer_laplace.append(laplace_l)
                if l == 0:
                     print(f"  [DEBUG] Layer 0 D_diag stats: min={D_l.min():.4f}, max={D_l.max():.4f}, mean={D_l.mean():.4f}")
            except Exception as e:
                print(f"  [WARNING] Layer {l} LowRankLaplace init failed: {e}")
                self.layer_laplace.append(None)
        
        n_valid = sum(1 for l in self.layer_laplace if l is not None)
        print(f"  [BlockwiseLowRankLaplace] {n_valid}/{self.n_layers} layers initialized successfully")
    
    def sample_parameters_perlayer(self, theta_map_layers, n_samples):
        """
        Sample parameters independently per layer.
        
        Args:
            theta_map_layers: List of [P_l] tensors (MAP params per layer)
            n_samples: Number of samples
            
        Returns:
            List of [n_samples, P_l] tensors (samples per layer)
        """
        samples_layers = []
        for l, (laplace_l, theta_map_l) in enumerate(zip(self.layer_laplace, theta_map_layers)):
            if laplace_l is not None:
                samples_l = laplace_l.sample_parameters(n_samples, theta_map_l.float().to(self.device))
            else:
                # Fallback: just return MAP + small noise
                theta_map_l = theta_map_l.float().to(self.device)
                samples_l = theta_map_l.unsqueeze(0).expand(n_samples, -1) + \
                           0.01 * torch.randn(n_samples, theta_map_l.numel(), device=self.device)
            samples_layers.append(samples_l)
        return samples_layers
    
    def compute_functional_variance_perlayer(self, J_eval_layers):
        """
        Compute functional variance independently per layer.
        
        Args:
            J_eval_layers: List of [n_classes, P_l] Jacobians per layer
            
        Returns:
            List of [n_classes, n_classes] variance matrices
        """
        f_var_layers = []
        for laplace_l, J_eval_l in zip(self.layer_laplace, J_eval_layers):
            if laplace_l is not None:
                f_var_l = laplace_l.compute_functional_variance(J_eval_l.float())
            else:
                # Fallback: identity matrix scaled
                n_classes = J_eval_l.shape[0]
                f_var_l = 0.01 * torch.eye(n_classes, device=self.device)
            f_var_layers.append(f_var_l)
        return f_var_layers


def compute_batch_jacobian_perlayer(model, batch, accelerator):
    """
    Compute Jacobian J(x) for a single batch, returning PER-LAYER Jacobians.
    
    Returns: 
        J_layers: List of (bs, n_classes, P_l) tensors, one per layer
        logits: (bs, n_classes)
    """
    model.eval()
    
    # Count layers and get param sizes
    layer_keys = []
    layer_param_sizes = []
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            layer_keys.append(key)
            layer_param_sizes.append(intervention.delta_angles.numel())
    n_layers = len(layer_keys)
    
    # Enable gradients
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            intervention.delta_angles.requires_grad_(True)
            
    # Forward
    logits = model(**batch)  # (bs, n_classes)
    bs, n_classes = logits.shape
    
    # Initialize per-layer Jacobians
    batch_jacobians_perlayer = [[] for _ in range(n_layers)]
    
    for i in range(bs):
        sample_jacobians_perlayer = [[] for _ in range(n_layers)]
        for c in range(n_classes):
            model.zero_grad()
            if i == bs - 1 and c == n_classes - 1:
                logits[i, c].backward()
            else:
                logits[i, c].backward(retain_graph=True)
            
            # Collect gradients PER LAYER
            layer_idx = 0
            for key, intervention in model.reft_model.interventions.items():
                if isinstance(intervention, GivensReftIntervention):
                    if intervention.delta_angles.grad is not None:
                        grad = intervention.delta_angles.grad.flatten().clone()
                    else:
                        grad = torch.zeros(intervention.delta_angles.numel(), device=accelerator.device)
                    sample_jacobians_perlayer[layer_idx].append(grad)
                    layer_idx += 1
        
        # Stack per sample: each layer gets (n_classes, P_l)
        for l in range(n_layers):
            sample_J_l = torch.stack(sample_jacobians_perlayer[l])  # (C, P_l)
            batch_jacobians_perlayer[l].append(sample_J_l)
        
        # Zero grad for next sample
        for key, intervention in model.reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                if intervention.delta_angles.grad is not None:
                    intervention.delta_angles.grad.zero_()
    
    # Disable gradients
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            intervention.delta_angles.requires_grad_(False)
    
    # Stack per layer: (BS, C, P_l)
    J_layers = [torch.stack(batch_jacobians_perlayer[l]) for l in range(n_layers)]
    
    # DEBUG: Check J_l norm
    if torch.rand(1).item() < 0.01: # Print occasionally
        l0_norm = J_layers[0].norm().item()
        print(f"  [DEBUG] J_layer[0] norm: {l0_norm:.4f} (shape {J_layers[0].shape})")
        
    return J_layers, logits.detach()


def compute_jacobian_from_loader_perlayer(model, loader, accelerator, max_samples=None):
    """
    Compute Jacobians from data loader, returning PER-LAYER Jacobians.
    
    Returns:
        J_layers: List of [N*C, P_l] Jacobians (one per layer)
        f_mu: [N*C] logits (flattened)
        labels: [N] labels
    """
    model.eval()
    
    # Count layers
    n_layers = sum(1 for k, v in model.reft_model.interventions.items() 
                   if isinstance(v, GivensReftIntervention))
    
    J_layers_batches = [[] for _ in range(n_layers)]
    f_mu_batches = []
    labels_all = []
    n_samples = 0
    
    for batch in tqdm(loader, desc="Computing Per-Layer Jacobians"):
        if max_samples and n_samples >= max_samples:
            break
            
        batch_device = {k: v.to(accelerator.device) for k, v in batch.items() if k != 'labels'}
        labels = batch['labels']
        
        J_batch_layers, logits = compute_batch_jacobian_perlayer(model, batch_device, accelerator)
        
        bs = logits.shape[0]
        n_samples += bs
        
        # Flatten and store per layer
        for l in range(n_layers):
            # J_batch_layers[l]: (bs, C, P_l) -> (bs*C, P_l)
            J_flat = J_batch_layers[l].view(-1, J_batch_layers[l].shape[-1])
            J_layers_batches[l].append(J_flat.cpu())
        
        f_mu_batches.append(logits.flatten().cpu())
        labels_all.extend(labels.tolist())
    
    # Concatenate
    J_layers = [torch.cat(J_layers_batches[l], dim=0) for l in range(n_layers)]
    f_mu = torch.cat(f_mu_batches)
    labels_tensor = torch.tensor(labels_all)
    
    print(f"  Computed Per-Layer Jacobians: {n_layers} layers, {n_samples} samples")
    for l, J_l in enumerate(J_layers):
        print(f"    Layer {l}: J shape {J_l.shape}")
    
    return J_layers, f_mu, labels_tensor



def compute_batch_jacobian(model, batch, accelerator):
    """
    Compute Jacobian J(x) for a single batch (Full, not per-layer).
    Returns: J_batch (bs, n_classes, n_params)
    """
    model.eval()
    
    # Enable gradients
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            intervention.delta_angles.requires_grad_(True)
            
    # Forward
    logits = model(**batch) # (bs, n_classes)
    bs, n_classes = logits.shape
    
    batch_jacobians = []
    
    # For each sample in batch (Jacobian computation is per-sample)
    # Vectorizing this is hard without functorch/vmap. Loop is standard.
    for i in range(bs):
        sample_jacobian = []
        for c in range(n_classes):
            model.zero_grad()
            if i == bs - 1 and c == n_classes - 1:
                logits[i, c].backward()
            else:
                logits[i, c].backward(retain_graph=True)
                
            grads = []
            for key, intervention in model.reft_model.interventions.items():
                if isinstance(intervention, GivensReftIntervention):
                    if intervention.delta_angles.grad is not None:
                        grads.append(intervention.delta_angles.grad.flatten())
                    else:
                        grads.append(torch.zeros(intervention.delta_angles.numel(), device=accelerator.device))
            grad_vector = torch.cat(grads)
            sample_jacobian.append(grad_vector)
            
        sample_jacobian = torch.stack(sample_jacobian) # (C, P)
        batch_jacobians.append(sample_jacobian)
        
        # Zero grad for next sample
        for key, intervention in model.reft_model.interventions.items():
                if isinstance(intervention, GivensReftIntervention):
                    if intervention.delta_angles.grad is not None:
                        intervention.delta_angles.grad.zero_()

    # Disable gradients
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            intervention.delta_angles.requires_grad_(False)
            
    return torch.stack(batch_jacobians), logits.detach() # (BS, C, P), (BS, C)

# ==============================================================================
# Block-wise Evaluation Functions
# ==============================================================================

def run_block_glm_bayesian_evaluation(model, block_laplace, eval_loader, accelerator, n_samples=100):
    """
    Run Block-wise GLM (Functional Sampling) Bayesian evaluation.
    Each layer is sampled independently in functional space.
    
    Key: f_var_total = SUM(f_var^(l)) since layers are independent.
    """
    print(f"\n[Block GLM Bayesian Evaluation] n_samples={n_samples}")
    
    device = accelerator.device
    preds, labels_list, confs = [], [], []
    total_nll = 0.0
    total_count = 0
    
    from tqdm import tqdm
    
    for batch in tqdm(eval_loader, desc="Block GLM Eval"):
        batch_labels = batch.pop('labels')
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # 1. Compute Per-Layer Jacobian & MAP Output
        J_layers, f_mu = compute_batch_jacobian_perlayer(model, batch, accelerator)
        bs, nc = f_mu.shape
        
        # 2. Compute Per-Layer Functional Variance and SUM them
        # Since layers are independent: Var[f] = Sum_l Var[f_l] = Sum_l J_l @ Sigma_l @ J_l^T
        f_var_total = torch.zeros(bs, nc, nc, device=device)
        
        for l, J_l in enumerate(J_layers):
            if block_laplace.layer_laplace[l] is not None:
                # J_l: (bs, nc, P_l)
                for i in range(bs):
                    f_var_l = block_laplace.layer_laplace[l].compute_functional_variance(J_l[i].to(device).float())
                    f_var_total[i] += f_var_l
        
        # 3. Functional Sampling
        L_f = torch.linalg.cholesky(f_var_total + 1e-6*torch.eye(nc, device=device).unsqueeze(0))
        eps = torch.randn(n_samples, bs, nc, 1, device=device)
        f_mu_exp = f_mu.unsqueeze(0).unsqueeze(-1)
        L_f_exp = L_f.unsqueeze(0)
        delta = torch.matmul(L_f_exp, eps)
        f_samples = f_mu_exp + delta
        f_samples = f_samples.squeeze(-1)  # (S, BS, C)
        
        # Average Probabilities
        probs = torch.softmax(f_samples, dim=-1).mean(dim=0)
        
        # Metrics
        batch_labels_dev = batch_labels.to(device)
        log_probs = torch.log(probs.clamp(min=1e-10))
        nll = F.nll_loss(log_probs, batch_labels_dev, reduction='sum')
        total_nll += nll.item()
        total_count += bs
        
        p = probs.argmax(dim=-1)
        c = probs.max(dim=-1).values
        
        preds.extend(p.detach().float().cpu().numpy())
        labels_list.extend(batch_labels.detach().float().cpu().numpy())
        confs.extend(c.detach().float().cpu().numpy())
        
        del J_layers, f_var_total
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, labels_list)
    avg_nll = total_nll / total_count
    
    return {"acc": acc, "ece": ece, "conf": avg_conf, "nll": avg_nll}


def run_block_nn_bayesian_evaluation(model, block_laplace, theta_map_layers, eval_loader, accelerator, n_samples=50):
    """
    Run Block-wise NN (Parameter-space Sampling) Bayesian evaluation.
    Each layer's parameters are sampled independently, then injected for forward pass.
    
    Key: Samples θ^(l) ~ N(θ_MAP^(l), Σ^(l)) independently per layer.
    """
    print(f"\n[Block NN Bayesian Evaluation] n_samples={n_samples}")
    
    device = accelerator.device
    preds, labels_list, confs = [], [], []
    total_nll = 0.0
    total_count = 0
    
    # Store original params
    original_deltas = {}
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            original_deltas[key] = intervention.delta_angles.data.clone()
    
    # Sample parameters once for all batches (more stable)
    samples_layers = block_laplace.sample_parameters_perlayer(theta_map_layers, n_samples)
    
    from tqdm import tqdm
    
    for batch in tqdm(eval_loader, desc="Block NN Eval"):
        batch_labels = batch.pop('labels')
        batch = {k: v.to(device) for k, v in batch.items()}
        
        all_probs = []
        
        for s in range(n_samples):
            # Inject sampled params per layer
            layer_idx = 0
            for key, intervention in model.reft_model.interventions.items():
                if isinstance(intervention, GivensReftIntervention):
                    sampled_theta = samples_layers[layer_idx][s]  # [P_l]
                    delta_sampled = sampled_theta.to(device) - intervention.angles_map.flatten().to(device)
                    intervention.delta_angles.data = delta_sampled.view_as(intervention.delta_angles).to(intervention.delta_angles.dtype)
                    layer_idx += 1
            
            # Forward pass
            with torch.no_grad():
                logits = model(**batch)
            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs)
        
        # Restore original params
        for key, intervention in model.reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                intervention.delta_angles.data = original_deltas[key]
        
        # Average probabilities
        avg_probs = torch.stack(all_probs, dim=0).mean(dim=0)
        
        # Metrics
        batch_labels_dev = batch_labels.to(device)
        log_probs = torch.log(avg_probs.clamp(min=1e-10))
        nll = F.nll_loss(log_probs, batch_labels_dev, reduction='sum')
        total_nll += nll.item()
        total_count += batch_labels.shape[0]
        
        p = avg_probs.argmax(dim=-1)
        c = avg_probs.max(dim=-1).values
        
        preds.extend(p.detach().float().cpu().numpy())
        labels_list.extend(batch_labels.detach().float().cpu().numpy())
        confs.extend(c.detach().float().cpu().numpy())
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, labels_list)
    avg_nll = total_nll / total_count
    
    return {"acc": acc, "ece": ece, "conf": avg_conf, "nll": avg_nll}


def run_glm_bayesian_evaluation(model, train_J, D_diag, H_scale, eval_loader, accelerator, 
                                 n_samples=100):
    """
    Run GLM Bayesian evaluation (Full, not Block-wise).
    1. For each batch, compute J_batch (online).
    2. Compute f_var = J_batch H^{-1} J_batch^T (using LowRankLaplace).
    3. Sample f ~ N(f_mu, f_var) -> softmax -> mean.
    """
    print(f"\n[GLM Bayesian Evaluation] n_functional_samples={n_samples}")
    
    device = accelerator.device
    
    # Initialize LowRankLaplace with H_scale
    try:
        laplace = LowRankLaplace(D_diag, train_J, H_scale=H_scale, device=device)
    except RuntimeError as e:
        print(f"  GPU OOM, falling back to CPU...")
        laplace = LowRankLaplace(D_diag, train_J, H_scale=H_scale, device='cpu')
        
    preds, labels_list, confs = [], [], []
    total_nll = 0.0
    total_count = 0
    
    from tqdm import tqdm
    
    for batch in tqdm(eval_loader, desc="GLM Eval"):
        batch_labels = batch.pop('labels')
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # 1. Compute Jacobian & Map Output
        # Helper returns J on device (watch VRAM!)
        J_batch, f_mu = compute_batch_jacobian(model, batch, accelerator)
        
        # 2. Functional Variance
        # f_var: (BS, C, C)
        f_var = laplace.functional_variance(J_batch)
        
        # 3. Functional Sampling (Link Approximation)
        bs, nc = f_mu.shape
        L_f = torch.linalg.cholesky(f_var + 1e-6*torch.eye(nc, device=device).unsqueeze(0))
        
        # Sample eps: (Samples, BS, C, 1)
        eps = torch.randn(n_samples, bs, nc, 1, device=device)
        
        # f_samples = f_mu + L @ eps
        f_mu_exp = f_mu.unsqueeze(0).unsqueeze(-1) # (1, BS, C, 1)
        L_f_exp = L_f.unsqueeze(0) # (1, BS, C, C)
        
        delta = torch.matmul(L_f_exp, eps)
        f_samples = f_mu_exp + delta
        f_samples = f_samples.squeeze(-1) # (S, BS, C)
        
        # Average Probabilities
        probs = torch.softmax(f_samples, dim=-1).mean(dim=0) # (BS, C)
        
        # Metrics
        batch_labels_dev = batch_labels.to(device)
        log_probs = torch.log(probs.clamp(min=1e-10))
        nll = F.nll_loss(log_probs, batch_labels_dev, reduction='sum')
        total_nll += nll.item()
        total_count += bs
        
        p = probs.argmax(dim=-1)
        c = probs.max(dim=-1).values
        
        preds.extend(p.float().cpu().numpy())
        labels_list.extend(batch_labels.float().cpu().numpy())
        confs.extend(c.float().cpu().numpy())
        
        # Clean up
        del J_batch, f_var, f_samples
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, labels_list)
    avg_nll = total_nll / total_count
    
    return {"acc": acc, "ece": ece, "conf": avg_conf, "nll": avg_nll}


def run_lowrank_nn_bayesian_evaluation(model, laplace, theta_map, eval_loader, accelerator, 
                                        n_samples=50):
    """
    Run Low Rank Laplace with NN (parameter-space) sampling.
    
    Key difference from GLM:
    - GLM samples in function space (f ~ N(f_mu, f_var)) 
    - NN samples in parameter space (θ ~ N(θ_MAP, H^{-1})) then runs forward pass
    
    This preserves non-linearity (cos/sin in Givens rotations).
    
    Args:
        model: WrappedReftModel
        laplace: LowRankLaplace instance (already initialized with J_train, D_diag)
        theta_map: MAP parameters (flattened)
        eval_loader: Evaluation data loader
        n_samples: Number of parameter samples
    """
    print(f"\n[Low Rank NN Bayesian Evaluation] n_parameter_samples={n_samples}")
    
    device = accelerator.device
    
    # Sample parameters from posterior
    print(f"  Sampling {n_samples} parameter vectors from posterior...")
    theta_samples = laplace.sample_parameters(n_samples=n_samples, theta_map=theta_map)
    print(f"  theta_samples shape: {theta_samples.shape}")
    print(f"  theta_samples std (per-param avg): {theta_samples.std(dim=0).mean().item():.6f}")
    
    # Store original parameters
    original_params = {}
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            original_params[key] = intervention.delta_angles.clone()
    
    preds, labels_list, confs = [], [], []
    total_nll = 0.0
    total_count = 0
    
    from tqdm import tqdm
    
    for batch in tqdm(eval_loader, desc="LowRank NN Eval"):
        batch_labels = batch.pop('labels')
        batch = {k: v.to(device) for k, v in batch.items()}
        
        all_probs = []
        
        # For each parameter sample, inject params and run forward
        for s in range(n_samples):
            theta_s = theta_samples[s]  # (n_params,)
            
            # Inject sampled parameters into model
            idx = 0
            for key, intervention in model.reft_model.interventions.items():
                if isinstance(intervention, GivensReftIntervention):
                    n_angles = intervention.delta_angles.numel()
                    new_delta = theta_s[idx:idx+n_angles].view_as(intervention.delta_angles)
                    new_delta = new_delta - intervention.angles_map  # delta = theta_s - angles_map
                    
                    # Inject
                    intervention.delta_angles.data.copy_(new_delta.to(intervention.delta_angles.dtype))
                    idx += n_angles
            
            # Forward pass
            with torch.no_grad():
                logits = model(**batch)
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs)
        
        # Restore original parameters
        for key, intervention in model.reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                intervention.delta_angles.data.copy_(original_params[key])
        
        # Average probabilities (Bayesian Model Averaging)
        mean_probs = torch.stack(all_probs, dim=0).mean(dim=0)
        
        # NLL
        batch_labels_device = batch_labels.to(device)
        log_probs = torch.log(mean_probs.clamp(min=1e-10))
        nll = F.nll_loss(log_probs, batch_labels_device, reduction='sum')
        total_nll += nll.item()
        total_count += batch_labels.shape[0]
        
        # Predictions
        p = mean_probs.argmax(dim=-1)
        c = mean_probs.max(dim=-1).values
        
        preds.extend(p.float().cpu().numpy())
        labels_list.extend(batch_labels.float().cpu().numpy())
        confs.extend(c.float().cpu().numpy())
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, labels_list)
    avg_nll = total_nll / total_count
    
    return {"acc": acc, "ece": ece, "conf": avg_conf, "nll": avg_nll}


def run_diagonal_glm_bayesian_evaluation(model, D_diag, eval_loader, accelerator, n_samples=50):
    """
    Run Diagonal Hessian + GLM (Functional) sampling.
    
    Key difference:
    - Uses Diagonal Hessian: H = H_geo + λ (NO J^T J term)
    - But samples in function space: f ~ N(f_mu, J @ D^{-1} @ J^T)
    
    This tests if functional sampling itself is problematic, separate from the 
    strong J^T J regularization issue.
    
    Args:
        model: WrappedReftModel
        D_diag: Diagonal Hessian (H_geo + per_layer_lambda), shape (n_params,)
        eval_loader: Evaluation data loader
        n_samples: Number of functional samples
    """
    print(f"\n[Diagonal GLM Bayesian Evaluation] n_functional_samples={n_samples}")
    
    device = accelerator.device
    D_diag = D_diag.to(device)
    D_inv = 1.0 / D_diag.clamp(min=1e-6)
    
    preds, labels_list, confs = [], [], []
    total_nll = 0.0
    total_count = 0
    
    from tqdm import tqdm
    
    for batch in tqdm(eval_loader, desc="Diag GLM Eval"):
        batch_labels = batch.pop('labels')
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # 1. Compute Jacobian & MAP Output
        J_batch, f_mu = compute_batch_jacobian(model, batch, accelerator)
        # J_batch: (BS, C, P), f_mu: (BS, C)
        
        bs, nc = f_mu.shape
        n_params = J_batch.shape[2]
        
        # 2. Compute Functional Variance: f_var = J @ D^{-1} @ J^T
        # J_batch: (BS, C, P), D_inv: (P,)
        D_inv_cast = D_inv.to(J_batch.dtype).view(1, 1, -1)  # Cast to match J_batch dtype
        J_D_inv = J_batch * D_inv_cast  # (BS, C, P)
        f_var = torch.matmul(J_D_inv, J_batch.transpose(1, 2))  # (BS, C, C)
        
        # 3. Functional Sampling
        L_f = torch.linalg.cholesky(f_var + 1e-6*torch.eye(nc, device=device).unsqueeze(0))
        
        # Sample eps: (Samples, BS, C, 1)
        eps = torch.randn(n_samples, bs, nc, 1, device=device)
        
        # f_samples = f_mu + L @ eps
        f_mu_exp = f_mu.unsqueeze(0).unsqueeze(-1)  # (1, BS, C, 1)
        L_f_exp = L_f.unsqueeze(0)  # (1, BS, C, C)
        f_samples = f_mu_exp + torch.matmul(L_f_exp, eps)  # (S, BS, C, 1)
        f_samples = f_samples.squeeze(-1)  # (S, BS, C)
        
        # 4. Average Softmax
        probs = torch.softmax(f_samples, dim=-1).mean(dim=0)  # (BS, C)
        
        # NLL
        batch_labels_device = batch_labels.to(device)
        log_probs = torch.log(probs.clamp(min=1e-10))
        nll = F.nll_loss(log_probs, batch_labels_device, reduction='sum')
        total_nll += nll.item()
        total_count += batch_labels.shape[0]
        
        # Predictions
        p = probs.argmax(dim=-1)
        c = probs.max(dim=-1).values
        
        preds.extend(p.float().detach().cpu().numpy())
        labels_list.extend(batch_labels.float().detach().cpu().numpy())
        confs.extend(c.float().detach().cpu().numpy())
        
        del J_batch, f_var, f_samples
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, labels_list)
    avg_nll = total_nll / total_count
    
    return {"acc": acc, "ece": ece, "conf": avg_conf, "nll": avg_nll}


# ==============================================================================
# Givens Bayesian Prediction Functions (Original Diagonal Version)
# ==============================================================================


def compute_givens_posterior_variance(model, prior_precision, debug=False):
    """
    Compute diagonal posterior variance for Givens angles.
    
    Posterior: p(theta | D) ~ N(theta_MAP, H^{-1})
    Hessian: H = H_geometric + H_prior
           = w_i * sec^2(theta_i) + lambda[layer]
    Variance: var_i = 1 / H_ii
    
    Args:
        prior_precision: Per-layer precision. Can be:
            - scalar: same precision for all layers
            - list/tensor of length n_layers: per-layer precision
    
    Returns: list of variance tensors, one per intervention layer
    """
    variances = []
    
    # Count layers first
    n_layers = sum(1 for _, intervention in model.reft_model.interventions.items() 
                   if isinstance(intervention, GivensReftIntervention))
    
    # Normalize prior_precision to list
    if isinstance(prior_precision, (int, float)):
        precisions = [prior_precision] * n_layers
    elif torch.is_tensor(prior_precision):
        precisions = prior_precision.tolist() if prior_precision.numel() > 1 else [prior_precision.item()] * n_layers
    else:
        precisions = list(prior_precision)
    
    layer_idx = 0
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            theta = intervention.angles_map + intervention.delta_angles
            w = intervention._jac_weights
            
            # Geometric Hessian: w * sec^2(theta)
            tan_theta = torch.tan(theta.float())
            sec2_theta = 1 + tan_theta**2
            h_geometric = w.float() * sec2_theta
            
            # Total Hessian = geometric + prior (per-layer)
            layer_precision = precisions[layer_idx]
            h_total = h_geometric + layer_precision
            
            # Variance = 1 / Hessian (with numerical stability)
            var_ii = 1.0 / h_total.clamp(min=1e-6)
            variances.append(var_ii)
            
            if debug:
                print(f"  [DEBUG] Layer {layer_idx} ({key}): λ={layer_precision:.4f}")
                print(f"    H_geo: min={h_geometric.min():.4f}, max={h_geometric.max():.4f}, mean={h_geometric.mean():.4f}")
                print(f"    H_total: min={h_total.min():.4f}, max={h_total.max():.4f}")
                print(f"    Var: min={var_ii.min():.6f}, max={var_ii.max():.6f}, mean={var_ii.mean():.6f}")
            
            layer_idx += 1
    
    return variances


def sample_givens_angles(model, n_samples=30, prior_precision=1.0, debug=False):
    """
    Sample Givens angles from posterior distribution.
    
    theta ~ N(theta_MAP, diag(var))
    
    Returns: list of sampled angle tensors, shape (n_samples, d) per layer
    """
    variances = compute_givens_posterior_variance(model, prior_precision, debug=False)
    samples_list = []
    
    for idx, (key, intervention) in enumerate(model.reft_model.interventions.items()):
        if isinstance(intervention, GivensReftIntervention):
            theta_map = (intervention.angles_map + intervention.delta_angles).float()
            var = variances[idx]
            std = torch.sqrt(var)
            
            # Sample: theta = theta_MAP + std * eps, where eps ~ N(0, I)
            eps = torch.randn(n_samples, theta_map.shape[0], device=theta_map.device, dtype=torch.float32)
            theta_samples = theta_map.unsqueeze(0) + eps * std.unsqueeze(0)
            samples_list.append(theta_samples)
            
            if debug and idx == 0:  # Only print first layer
                print(f"  [DEBUG] Sampling Layer 0:")
                print(f"    theta_MAP: shape={theta_map.shape}, mean={theta_map.mean():.6f}")
                print(f"    std: mean={std.mean():.6f}, max={std.max():.6f}")
                print(f"    samples: shape={theta_samples.shape}")
                print(f"    sample[0] diff from MAP: {(theta_samples[0] - theta_map).abs().mean():.6f}")
                print(f"    sample[-1] diff from MAP: {(theta_samples[-1] - theta_map).abs().mean():.6f}")
    
    return samples_list


def givens_bayesian_forward(model, batch, n_samples=30, prior_precision=1.0, debug=False):
    """
    Bayesian forward pass using Givens angle sampling.
    
    p(y|x, D) = E_{theta~p(theta|D)}[softmax(f(x; theta))]
              ≈ (1/S) * sum_{s=1}^S softmax(f(x; theta_s))
    
    Returns: averaged probability distribution over classes
    """
    # 1. Sample angles from posterior
    if debug:
        print(f"\n  [Givens Bayesian] Starting with {n_samples} samples...")
    
    samples_list = sample_givens_angles(model, n_samples, prior_precision, debug=debug)
    
    # 2. Save original delta_angles to restore later
    original_deltas = []
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            original_deltas.append(intervention.delta_angles.data.clone())
    
    # 3. For each sample, compute logits
    all_probs = []
    
    for s in range(n_samples):
        # Set angles to sample s
        sample_idx = 0
        for key, intervention in model.reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                # theta_sample = angles_map + delta_angles_new
                # => delta_angles_new = theta_sample - angles_map
                theta_s = samples_list[sample_idx][s]
                intervention.delta_angles.data = (theta_s - intervention.angles_map.float()).to(intervention.delta_angles.dtype)
                sample_idx += 1
        
        # Forward pass
        with torch.no_grad():
            logits = model(**batch)
            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs)
    
    # 4. Restore original angles
    sample_idx = 0
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            intervention.delta_angles.data = original_deltas[sample_idx]
            sample_idx += 1
    
    # 5. Average probabilities (Bayesian Model Averaging)
    all_probs = torch.stack(all_probs, dim=0)  # (n_samples, batch, num_classes)
    mean_probs = all_probs.mean(dim=0)
    
    if debug:
        print(f"  [Givens Bayesian] Results:")
        print(f"    all_probs shape: {all_probs.shape}")
        print(f"    Sample variance: {all_probs.var(dim=0).mean():.6f}")
        print(f"    mean_probs: {mean_probs}")
    
    return mean_probs


def run_givens_bayesian_evaluation(model, eval_loader, accelerator, n_samples=30, prior_precision=1.0):
    """
    Complete Bayesian evaluation using Givens angle sampling.
    
    Args:
        prior_precision: Can be scalar (same for all layers) or tensor (per-layer)
    """
    # Format precision for display
    if torch.is_tensor(prior_precision):
        prec_str = f"tensor[{prior_precision.shape[0]}] mean={prior_precision.mean().item():.4f}"
    else:
        prec_str = f"{prior_precision}"
    print(f"\n[Givens Bayesian Evaluation] n_samples={n_samples}, prior_precision={prec_str}")
    
    # Debug: print posterior variance stats
    print("  Computing posterior variance...")
    variances = compute_givens_posterior_variance(model, prior_precision, debug=True)
    total_params = sum(v.numel() for v in variances)
    avg_var = sum(v.sum().item() for v in variances) / total_params
    print(f"  Total Givens params: {total_params:,}")
    print(f"  Average posterior variance: {avg_var:.6f}")
    print(f"  Average posterior std: {np.sqrt(avg_var):.6f}")
    
    model.eval()
    preds, labels_list, confs = [], [], []
    total_nll = 0.0
    total_samples = 0
    first_batch = True
    
    for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Givens Bayesian Eval")):
        batch_labels = batch.pop('labels')
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}
        
        # Bayesian forward
        probs = givens_bayesian_forward(model, batch, n_samples, prior_precision, debug=first_batch)
        first_batch = False
        
        # Compute NLL
        batch_labels_device = batch_labels.to(accelerator.device)
        log_probs = torch.log(probs.clamp(min=1e-10))
        nll = torch.nn.functional.nll_loss(log_probs, batch_labels_device, reduction='sum')
        total_nll += nll.item()
        total_samples += batch_labels.shape[0]
        
        # Predictions
        p = probs.argmax(dim=-1)
        c = probs.max(dim=-1).values
        
        preds.extend(p.float().cpu().numpy())
        labels_list.extend(batch_labels.float().cpu().numpy())
        confs.extend(c.float().cpu().numpy())
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, labels_list)
    avg_nll = total_nll / total_samples
    
    return {"acc": acc, "ece": ece, "conf": avg_conf, "nll": avg_nll}


def optimize_prior_precision_gd(model, calib_loader, accelerator, n_steps=20, lr=0.1, 
                                 n_samples=5, init_precision=1.0):
    """
    Optimize PER-LAYER prior_precision using gradient descent on CALIBRATION set NLL.
    
    Each intervention layer has its own lambda, jointly optimized.
    
    Args:
        calib_loader: DataLoader for calibration set (split from train, NOT validation)
        init_precision: Initial precision for all layers (scalar)
    
    Returns:
        torch.Tensor: Optimized per-layer precisions, shape (n_layers,)
    """
    # Count layers
    n_layers = sum(1 for _, intervention in model.reft_model.interventions.items() 
                   if isinstance(intervention, GivensReftIntervention))
    
    print(f"\n[Optimizing Per-Layer Prior Precision (Calibration NLL)]")
    print(f"  n_layers={n_layers}, n_steps={n_steps}, lr={lr}, n_samples={n_samples}")
    
    # Log-space parameterization for positivity (per-layer)
    log_precision = torch.full((n_layers,), np.log(init_precision), 
                               device=accelerator.device, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([log_precision], lr=lr)
    
    # Collect geometric Hessians and theta_MAP (fixed during optimization)
    h_geos = []
    theta_maps = []
    original_params = {}  # Store original Parameters once
    layer_keys = []  # Track layer keys for logging
    
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            theta = (intervention.angles_map + intervention.delta_angles).float()
            w = intervention._jac_weights.float()
            h_geo = w * (1 + torch.tan(theta)**2)
            h_geos.append(h_geo.detach())
            theta_maps.append(theta.detach())
            original_params[key] = intervention.delta_angles
            layer_keys.append(key)
    
    # Collect ALL calibration batches (no more 2-batch limit)
    calib_batches = []
    for batch in calib_loader:
        pass_batch = {
            'input_ids': batch['input_ids'].to(accelerator.device),
            'attention_mask': batch['attention_mask'].to(accelerator.device),
            'labels': batch['labels'].to(accelerator.device)
        }
        calib_batches.append(pass_batch)
    
    total_samples = sum(len(b['input_ids']) for b in calib_batches)
    print(f"  Using {len(calib_batches)} batches, {total_samples} calibration samples")
    
    # Optimization loop
    for step in range(n_steps):
        optimizer.zero_grad()
        total_nll = 0.0
        
        for batch in calib_batches:
            # CRITICAL: Compute precision INSIDE batch loop to create fresh graph for each batch
            precision = torch.exp(log_precision)  # Shape: (n_layers,)
            batch_labels = batch['labels']
            batch_input = {k: v for k, v in batch.items() if k != 'labels'}
            
            all_probs = []
            
            for s in range(n_samples):
                # --- Inject differentiable params (per-layer precision) ---
                idx = 0
                for key, intervention in model.reft_model.interventions.items():
                    if isinstance(intervention, GivensReftIntervention):
                        # Use per-layer precision
                        layer_prec = precision[idx]
                        h_total = h_geos[idx] + layer_prec
                        std = 1.0 / torch.sqrt(h_total.clamp(min=1e-6))
                        eps = torch.randn_like(std)
                        theta_s = theta_maps[idx] + std * eps
                        
                        # Create differentiable delta (as regular Tensor, not Parameter)
                        diff_delta = (theta_s - intervention.angles_map.float())
                        diff_delta = diff_delta.to(original_params[key].dtype)
                        
                        # Monkey Patch: Remove Parameter from _parameters dict
                        if 'delta_angles' in intervention._parameters:
                            del intervention._parameters['delta_angles']
                        # Assign as regular attribute (Tensor)
                        intervention.delta_angles = diff_delta
                        
                        idx += 1
                
                # --- Forward ---
                logits = model(**batch_input)
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs)
                
                # --- Restore Parameters after each sample ---
                for key, intervention in model.reft_model.interventions.items():
                    if isinstance(intervention, GivensReftIntervention):
                        # Remove Tensor attribute
                        if hasattr(intervention, 'delta_angles') and not isinstance(intervention.delta_angles, nn.Parameter):
                            delattr(intervention, 'delta_angles')
                        # Restore Parameter
                        intervention.register_parameter('delta_angles', original_params[key])
            
            # Average probabilities
            mean_probs = torch.stack(all_probs, dim=0).mean(dim=0)
            log_probs = torch.log(mean_probs.clamp(min=1e-10))
            nll = F.nll_loss(log_probs, batch_labels, reduction='sum')
            
            total_nll += nll.item()
            
            # Backward per batch (memory efficient)
            loss = nll / total_samples
            loss.backward()
            
            del logits, probs, all_probs, mean_probs, log_probs, nll, loss
        
        optimizer.step()
        
        avg_nll = total_nll / total_samples
        if step % 5 == 0 or step == n_steps - 1:
            prec_values = precision.detach().cpu().numpy()
            grad_values = log_precision.grad.detach().cpu().numpy() if log_precision.grad is not None else np.zeros(n_layers)
            print(f"  Step {step:3d}: NLL={avg_nll:.4f}")
            print(f"    λ: min={prec_values.min():.4f}, max={prec_values.max():.4f}, mean={prec_values.mean():.4f}")
            print(f"    grad: min={grad_values.min():.6f}, max={grad_values.max():.6f}")
    
    # Final cleanup: ensure Parameters are restored
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            if not isinstance(getattr(intervention, 'delta_angles', None), nn.Parameter):
                if hasattr(intervention, 'delta_angles'):
                    delattr(intervention, 'delta_angles')
                intervention.register_parameter('delta_angles', original_params[key])
    
    final_precision = torch.exp(log_precision).detach()
    print(f"\n  [Result] Optimized per-layer prior_precision:")
    for i, (key, prec) in enumerate(zip(layer_keys, final_precision)):
        print(f"    Layer {i} ({key}): λ={prec.item():.4f}")
    print(f"  Mean: {final_precision.mean().item():.4f}, Std: {final_precision.std().item():.4f}")
    
    return final_precision

def optimize_prior_precision_diagonal_glm_perlayer(
    model, H_geo_diag, J_calib, calib_f_mu, calib_labels,
    accelerator, n_layers=32,
    n_steps=20, lr=0.1, init_precision=1.0, n_functional_samples=50
):
    """
    Optimize PER-LAYER prior precision for Diagonal GLM (Functional Sampling).
    Minimizes NLL of functional predictions: f ~ N(f_mu, J * (H + lambda_layer)^-1 * J.T)
    """
    print(f"\n[Optimizing Per-Layer Prior Precision (Diagonal GLM Functional)]")
    print(f"  n_layers={n_layers}, n_steps={n_steps}, lr={lr}, n_samples={n_functional_samples}")
    
    device = accelerator.device
    
    # Per-layer log precision
    log_precision = torch.full((n_layers,), np.log(init_precision), 
                               device=device, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([log_precision], lr=lr)
    
    # Pre-compute layer boundaries (assume equal split)
    params_per_layer = H_geo_diag.shape[0] // n_layers
    
    # Move data to device
    J_calib_dev = J_calib.to(device).float()
    # CRITICAL: calib_f_mu is [N, C] from compute_jacobian_from_loader
    # Must flatten to [N*C] to match J which is [N*C, P]
    n_classes = calib_f_mu.shape[1] if calib_f_mu.dim() > 1 else 4
    calib_f_mu_flat = calib_f_mu.flatten() if calib_f_mu.dim() > 1 else calib_f_mu
    calib_f_mu_dev = calib_f_mu_flat.to(device).float()
    calib_labels_dev = calib_labels.to(device)
    H_geo_dev = H_geo_diag.to(device).float()
    
    for step in range(n_steps):
        optimizer.zero_grad()
        precision = torch.exp(log_precision)  # Shape: (n_layers,)
        
        # Build per-parameter precision (expand per-layer to per-param)
        # Each layer's precision is repeated for all params in that layer
        precision_per_param = precision.repeat_interleave(params_per_layer)
        if precision_per_param.shape[0] < H_geo_dev.shape[0]:
            # Handle remainder
            remainder = H_geo_dev.shape[0] - precision_per_param.shape[0]
            precision_per_param = torch.cat([precision_per_param, precision[-1].expand(remainder)])
        
        # D_inv = 1 / (H_geo + precision_per_param)
        D_inv = 1.0 / (H_geo_dev + precision_per_param + 1e-6)
        
        # Functional variance: Sigma_f = J @ diag(D_inv) @ J.T
        # For efficiency: J_scaled = J * sqrt(D_inv)
        # Sigma_f = J_scaled @ J_scaled.T
        D_inv_sqrt = torch.sqrt(D_inv)
        J_scaled = J_calib_dev * D_inv_sqrt[None, :]  # Broadcasting
        
        # Sigma_f is N_calib x N_calib (small, ~400x400)
        Sigma_f = J_scaled @ J_scaled.T
        
        # Sample functional perturbations
        # f = f_mu + L @ z, where L @ L.T = Sigma_f
        # Use Cholesky for stability
        try:
            L = torch.linalg.cholesky(Sigma_f + 1e-4 * torch.eye(Sigma_f.shape[0], device=device))
        except:
            # Fallback to adding more regularization
            L = torch.linalg.cholesky(Sigma_f + 1e-2 * torch.eye(Sigma_f.shape[0], device=device))
        
        # Sample z ~ N(0, I)
        z = torch.randn(Sigma_f.shape[0], n_functional_samples, device=device)
        # L @ z: [N_calib*C, n_samples], calib_f_mu_dev: [N_calib*C]
        # Need to ensure proper shape: f_samples = f_mu (column) + L @ z
        f_perturbations = L @ z  # [N_calib*C, n_samples]
        f_samples = calib_f_mu_dev.unsqueeze(1) + f_perturbations  # [N_calib*C, n_samples]
        
        # Reshape to [n_samples, n_data_points, n_classes]
        # calib_f_mu is [N_calib * n_classes] flattened (row-major: sample0_class0, sample0_class1, ...)
        # n_classes already computed at line 1911
        n_data = f_samples.shape[0] // n_classes
        
        # f_samples is [N*C, n_samples] -> reshape to [N, C, n_samples] -> permute to [n_samples, N, C]
        f_samples_reshaped = f_samples.view(n_data, n_classes, n_functional_samples).permute(2, 0, 1)
        
        # Softmax and average
        probs = F.softmax(f_samples_reshaped, dim=-1).mean(dim=0)  # [n_data, n_classes]
        
        # NLL
        log_probs = torch.log(probs.clamp(min=1e-10))
        nll = F.nll_loss(log_probs, calib_labels_dev[:n_data], reduction='mean')
        
        nll.backward()
        optimizer.step()
        
        if step % 5 == 0 or step == n_steps - 1:
            print(f"  Step {step:3d}: NLL={nll.item():.4f}")
            print(f"    λ: min={precision.min().item():.4f}, max={precision.max().item():.4f}, mean={precision.mean().item():.4f}")
    
    final_precision = torch.exp(log_precision).detach()
    print(f"\n  [Result] Optimized per-layer precision (Diagonal GLM):")
    print(f"  Mean: {final_precision.mean().item():.4f}, Std: {final_precision.std().item():.4f}")
    
    return final_precision


def optimize_prior_precision_lowrank_nn_perlayer(
    model, calib_loader, accelerator,
    n_steps=20, lr=0.1, init_precision=1.0, n_samples=10
):
    """
    Optimize PER-LAYER prior precision for LowRank NN (Parameter Sampling).
    Reuses the NN-based objective (optimize_prior_precision_gd) which already returns per-layer.
    """
    print(f"\n[Optimizing Per-Layer Prior Precision (LowRank NN)]")
    
    # optimize_prior_precision_gd already does per-layer optimization
    # and uses parameter-space sampling (NN objective)
    return optimize_prior_precision_gd(
        model, calib_loader, accelerator, 
        n_steps=n_steps, lr=lr, init_precision=init_precision, n_samples=n_samples
    )





# ==============================================================================
# Configuration
# ==============================================================================
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="ReFT Laplace Experiments")
    parser.add_argument("--checkpoint_step", type=str, default="final",
                        help="Checkpoint step to evaluate (e.g., 5000, 6000, final)")
    parser.add_argument("--checkpoint_dir", type=str, default="./outputs_reft_map",
                        help="Directory containing checkpoints")
    return parser.parse_args()

cli_args = parse_args()

class Args:
    model_name_or_path = "/gemini/code/models/Llama-2-7b-chat-hf" 
    task_name = "ARC-Challenge"
    max_length = 300 
    per_device_train_batch_size = 2
    per_device_eval_batch_size = 2
    seed = 21                     
    intervention_positions = "f3+l2" 
    
    checkpoint_dir = cli_args.checkpoint_dir
    eval_steps = [cli_args.checkpoint_step]  # Use command line arg
    
    # Bayesian sampling params
    bayesian_samples = 50   # Number of MC samples for Bayesian prediction
    hutchinson_batches = 5    # Number of data batches for prior optimization
    
    prior_precision = 1.0
    output_dir = "./outputs_reft_laplace_givens_v2"

args = Args()


# ==============================================================================
# Helper Functions
# ==============================================================================
def calculate_metrics(preds, confs, labels, n_bins=10):
    p = np.array(preds); c = np.array(confs); l = np.array(labels)
    acc = np.mean(p == l)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (c > bin_boundaries[i]) & (c <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            ece += np.abs(np.mean(p[mask] == l[mask]) - np.mean(c[mask])) * np.mean(mask)
    return float(acc), float(ece), float(np.mean(c))


class WrappedReftModel(nn.Module):
    """ReFT Wrapper with optimized Givens interventions"""
    def __init__(self, reft_model, tokenizer, intervention_params):
        super().__init__()
        self.reft_model = reft_model
        
        self.first_n = int(intervention_params.split('+')[0][1:])
        self.last_n = int(intervention_params.split('+')[1][1:])
        
        self.id_list = [
            tokenizer.encode('A', add_special_tokens=False)[-1],
            tokenizer.encode('B', add_special_tokens=False)[-1],
            tokenizer.encode('C', add_special_tokens=False)[-1],
            tokenizer.encode('D', add_special_tokens=False)[-1]
        ]
        self.num_interventions = len(reft_model.interventions)
        print(f"[WrappedReftModel] Target Token IDs: {self.id_list}")
        print(f"[WrappedReftModel] Interventions: {self.num_interventions} layers")

    def forward(self, input_ids, attention_mask=None, **kwargs):
        kwargs.pop('labels', None)
        bs = input_ids.shape[0]
        real_lens = attention_mask.sum(dim=1).int()
        seq_len = input_ids.shape[1]
        
        samples_locs = []
        for i in range(bs):
            pad_len = seq_len - real_lens[i].item() 
            locs = get_intervention_locations(
                last_position=real_lens[i].item(), first_n=self.first_n, last_n=self.last_n,
                pad_mode="last", num_interventions=1, share_weights=True  
            )[0]
            samples_locs.append([l + pad_len for l in locs])

        target_unit_locations = [samples_locs] * self.num_interventions

        outputs = self.reft_model(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            unit_locations={"sources->base": (None, target_unit_locations)}
        )
        
        if isinstance(outputs, tuple): intervened_output = outputs[1]
        else: intervened_output = outputs
        logits = intervened_output.logits if hasattr(intervened_output, "logits") else intervened_output
        
        return logits[:, -1, self.id_list]
    
    def get_total_log_jacobian(self):
        """Sum log-Jacobians from all Givens interventions"""
        total_log_jac = 0.0
        for key, intervention in self.reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                _, log_jac = intervention.get_rotation_and_log_jac()
                total_log_jac = total_log_jac + log_jac
        return total_log_jac
    
    def get_all_givens_params(self):
        """Get list of all Givens delta_angles parameters"""
        params = []
        for key, intervention in self.reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                params.append(intervention.delta_angles)
        return params


def wrap_interventions_with_givens(reft_model, embed_dim, low_rank_dim):
    """Replace original interventions with optimized Givens wrappers"""
    new_interventions = {}
    count = 0
    for key, intervention in reft_model.interventions.items():
        if hasattr(intervention, 'rotate_layer'):
            wrapped = GivensReftIntervention(intervention, embed_dim, low_rank_dim)
            new_interventions[key] = wrapped
            count += 1
        else:
            new_interventions[key] = intervention
    
    reft_model.interventions = nn.ModuleDict(new_interventions)
    print(f"[wrap_interventions_with_givens] Wrapped {count} layers with JIT-optimized Givens")
    return reft_model


# ==============================================================================
# Main
# ==============================================================================
def main():
    print("="*60)
    print("ReFT Laplace with Full Givens - OPTIMIZED VERSION")
    print("  - JIT-compiled Givens transforms")
    print("  - Hutchinson diagonal Hessian estimator")
    print("="*60)
    
    accelerator = Accelerator(mixed_precision="bf16")
    set_seed(args.seed)
    if accelerator.is_main_process: 
        os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load Data
    print("\n[1] Loading Data...")
    raw_datasets = load_dataset("ai2_arc", args.task_name)
    for split in raw_datasets.keys():
        raw_datasets[split] = raw_datasets[split].filter(lambda x: len(x['choices']['label']) == 4)
    print(f"    Train: {len(raw_datasets['train'])}, Val: {len(raw_datasets['validation'])}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False, padding_side='left')
    tokenizer.pad_token = tokenizer.bos_token
    tokenizer.model_max_length = 4096
    
    def preprocess_function(examples):
        bs = len(examples['question'])
        input_texts, labels = [], []
        for i in range(bs):
            c_texts = examples['choices'][i]['text']
            formatted_choices = [t + '.' if not t.endswith('.') else t for t in c_texts]
            formatted_choices = [t[0].upper() + t[1:] if t else t for t in formatted_choices]
            c_labels = examples['choices'][i]['label']
            choices_str = ' '.join([f'{l}. {t}' for l, t in zip(c_labels, formatted_choices)])
            prompt = f"Select one of the choices that answers the following question: {examples['question'][i]} Choices: {choices_str} Answer:"
            input_texts.append(prompt)
            labels.append({"A":0,"B":1,"C":2,"D":3,"1":0,"2":1,"3":2,"4":3}.get(examples['answerKey'][i], -1))
        
        result = tokenizer(input_texts, padding="max_length", max_length=args.max_length, truncation=True)
        result["labels"] = labels
        return result

    with accelerator.main_process_first():
        tokenized_datasets = raw_datasets.map(preprocess_function, batched=True, remove_columns=raw_datasets["train"].column_names)

    # =========================================================================
    # DATA SPLIT STRATEGY (laplace-lora style):
    # - Split TRAIN into 90% train + 10% calibration
    # - Use calibration set for prior precision optimization
    # - Use original VALIDATION set for final evaluation (pristine, no leakage)
    # =========================================================================
    train_val_split = tokenized_datasets["train"].train_test_split(test_size=0.1, seed=args.seed)
    train_dataset = train_val_split["train"]
    calib_dataset = train_val_split["test"]  # 10% for calibration
    
    print(f"    [Data Split] Train: {len(train_dataset)}, Calibration: {len(calib_dataset)}, Validation: {len(tokenized_datasets['validation'])}")
    
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_dl = DataLoader(train_dataset, shuffle=False, collate_fn=collator, batch_size=args.per_device_train_batch_size)
    calib_dl = DataLoader(calib_dataset, shuffle=False, collate_fn=collator, batch_size=args.per_device_eval_batch_size)
    eval_dl = DataLoader(tokenized_datasets["validation"], collate_fn=collator, batch_size=args.per_device_eval_batch_size)
    test_dl = DataLoader(tokenized_datasets["test"], collate_fn=collator, batch_size=args.per_device_eval_batch_size)

    results_log = []

    for step in args.eval_steps:
        print(f"\n{'='*60}")
        print(f"[2] Processing checkpoint: {step}")
        print('='*60)
        
        # Robust path construction: check multiple possibilities
        step_str = str(step)
        possible_paths = [
            f"{args.checkpoint_dir}/{step_str}",
            f"{args.checkpoint_dir}/step_{step_str}",
            f"{args.checkpoint_dir}/checkpoint-{step_str}",
            f"{args.checkpoint_dir}/{step_str}/final" # in case of nested
        ]
        if step == "final":
            possible_paths.insert(0, f"{args.checkpoint_dir}/final")
        
        ckpt_dir = None
        for p in possible_paths:
            if os.path.exists(p):
                ckpt_dir = p
                break
        
        # Load base model
        print("\n[2.1] Loading base model...")
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path, torch_dtype=torch.bfloat16, use_cache=False
        )
        embed_dim = base_model.config.hidden_size
        low_rank_dim = 4
        print(f"      embed_dim={embed_dim}, low_rank_dim={low_rank_dim}")
        
        # Load ReFT model using PyReFT's native load method
        print("\n[2.2] Loading ReFT checkpoint using PyReFT native method...")
        if ckpt_dir is not None:
            print(f"      Loading from: {ckpt_dir}")
            # PyReFT/PyVene's load method properly handles their checkpoint format
            reft_model = pyreft.ReftModel.load(ckpt_dir, base_model)
            print(f"      Successfully loaded ReFT model!")
        else:
            # CRITICAL: Fail instead of creating new model to avoid 8h of useless run
            error_msg = f"\n[CRITICAL ERROR] Checkpoint NOT found after trying: {possible_paths}"
            print(error_msg)
            import sys
            sys.exit(1) # Exit with error code

        
        # =====================================================================
        # [2.5] BASELINE: Evaluate ORIGINAL ReFT Model (Before Givens Wrapping)
        # =====================================================================
        print("\n[2.5] BASELINE: Evaluating ORIGINAL ReFT model (before Givens)...")
        
        # Create a temporary wrapper WITHOUT Givens conversion
        class OriginalReftWrapper(nn.Module):
            def __init__(self, reft_model, tokenizer, intervention_params):
                super().__init__()
                self.reft_model = reft_model
                self.first_n = int(intervention_params.split('+')[0][1:])
                self.last_n = int(intervention_params.split('+')[1][1:])
                self.id_list = [
                    tokenizer.encode('A', add_special_tokens=False)[-1],
                    tokenizer.encode('B', add_special_tokens=False)[-1],
                    tokenizer.encode('C', add_special_tokens=False)[-1],
                    tokenizer.encode('D', add_special_tokens=False)[-1]
                ]
                self.num_interventions = len(reft_model.interventions)

            def forward(self, input_ids, attention_mask=None, **kwargs):
                kwargs.pop('labels', None)
                bs = input_ids.shape[0]
                real_lens = attention_mask.sum(dim=1).int()
                seq_len = input_ids.shape[1]
                
                samples_locs = []
                for i in range(bs):
                    pad_len = seq_len - real_lens[i].item() 
                    locs = get_intervention_locations(
                        last_position=real_lens[i].item(), first_n=self.first_n, last_n=self.last_n,
                        pad_mode="last", num_interventions=1, share_weights=True  
                    )[0]
                    samples_locs.append([l + pad_len for l in locs])

                target_unit_locations = [samples_locs] * self.num_interventions

                outputs = self.reft_model(
                    {"input_ids": input_ids, "attention_mask": attention_mask},
                    unit_locations={"sources->base": (None, target_unit_locations)}
                )
                
                if isinstance(outputs, tuple): intervened_output = outputs[1]
                else: intervened_output = outputs
                logits = intervened_output.logits if hasattr(intervened_output, "logits") else intervened_output
                
                return logits[:, -1, self.id_list]
        
        original_model = OriginalReftWrapper(reft_model, tokenizer, args.intervention_positions)
        original_model = accelerator.prepare(original_model)
        original_model.eval()
        
        preds_orig, labels_orig, confs_orig = [], [], []
        for batch_idx, batch in enumerate(tqdm(eval_dl, desc="Baseline Eval")):
            batch = {k: v.to(accelerator.device) for k, v in batch.items()}
            batch_labels = batch.pop('labels')
            
            with torch.no_grad():
                logits = original_model(**batch)
                probs = torch.softmax(logits, dim=-1)
            
            p = probs.argmax(dim=-1)
            c = probs.max(dim=-1).values
            
            preds_orig.extend(p.float().cpu().numpy())
            labels_orig.extend(batch_labels.float().cpu().numpy())
            confs_orig.extend(c.float().cpu().numpy())
        
        acc_orig, ece_orig, conf_orig = calculate_metrics(preds_orig, confs_orig, labels_orig)
        print(f"\n[BASELINE] Original ReFT Model Results:")
        print(f"  Accuracy: {acc_orig:.4f}")
        print(f"  ECE: {ece_orig:.4f}")
        print(f"  Avg Confidence: {conf_orig:.4f}")
        
        del original_model
        torch.cuda.empty_cache()
        
        # Wrap with optimized Givens
        print("\n[2.6] Wrapping with JIT-optimized Givens...")
        import time
        t0 = time.time()
        reft_model = wrap_interventions_with_givens(reft_model, embed_dim, low_rank_dim)
        print(f"      Wrapping time: {time.time() - t0:.2f}s")
        
        # Debug: Print summary
        total_givens_params = 0
        for key, intervention in reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                total_givens_params += intervention.delta_angles.numel()
        print(f"      Total Givens params: {total_givens_params:,}")
        
        model = WrappedReftModel(reft_model, tokenizer, args.intervention_positions)
        
        # Move to device
        model = accelerator.prepare(model)
        train_dl_prep = accelerator.prepare(train_dl)
        eval_dl_prep = accelerator.prepare(eval_dl)
        
        # =======================================================================
        # DEBUG: Set to True to skip Steps 3-8 and jump directly to Step 8.5
        # =======================================================================
        DEBUG_SKIP_EARLY_STEPS = False  # Run full experiment
        
        if DEBUG_SKIP_EARLY_STEPS:
            print("\n" + "="*70)
            print("[DEBUG] Skipping Steps 3-8, jumping to Step 8.5...")
            print("="*70)
            # Initialize required variables with placeholders
            diag_H_list = compute_analytic_diagonal_hessian(model)
            acc, ece, avg_conf = 0.0, 0.0, 0.0  # Placeholders for MAP metrics
        
        # Steps 3-8 only run if not skipping
        if not DEBUG_SKIP_EARLY_STEPS:
            # =====================================================================
            # [3] Test JIT Performance
            # =====================================================================
            print("\n[3] Testing JIT-compiled forward pass...")
            model.train()
            
            test_batch = next(iter(train_dl_prep))
            test_labels = test_batch.pop('labels')
        
            # Warm up JIT
            _ = model(**test_batch)
            
            # Time forward pass
            import time
            t0 = time.time()
            for _ in range(3):
                logits = model(**test_batch)
            t_forward = (time.time() - t0) / 3
            print(f"    Forward pass time: {t_forward:.3f}s per batch")
            
            log_jac = model.get_total_log_jacobian()
            print(f"    Total log-Jacobian: {log_jac.item():.6f}")
            
            # Check orthogonality
            ortho_errors = []
            for key, intervention in model.reft_model.interventions.items():
                if isinstance(intervention, GivensReftIntervention):
                    err = intervention.compute_orthogonality_error()
                    ortho_errors.append(err)
            print(f"    Avg orthogonality error: {np.mean(ortho_errors):.2e}")
            
            # =====================================================================
            # [4] Test Gradient Flow
            # =====================================================================
            print("\n[4] Testing gradient flow...")
            model.zero_grad()
            logits = model(**test_batch)
            log_jac = model.get_total_log_jacobian()
            loss = F.cross_entropy(logits, test_labels) - log_jac
            loss.backward()
            
            givens_params = model.get_all_givens_params()
            grad_norms = [p.grad.norm().item() if p.grad is not None else 0.0 for p in givens_params]
            print(f"    CE loss: {F.cross_entropy(logits.detach(), test_labels).item():.4f}")
            print(f"    Gradient norms (first 3 layers): {grad_norms[:3]}")
            print(f"    Gradient flow: {'OK' if all(g > 0 for g in grad_norms[:3]) else 'FAILED'}")
        
            # =====================================================================
            # [5] Test Analytic Hessian (Log-Jacobian)
            # =====================================================================
            print("\n[5] Calculating Analytic Diagonal Hessian (Log-Jacobian term)...")
            print("    Note: Using closed-form solution H = w * sec^2(theta).")
            print("          Skipping numerical Hessian due to Manual Backward limitations.")
            
            t0 = time.time()
            diag_H_list = compute_analytic_diagonal_hessian(model)
            t_hess = time.time() - t0
            
            print(f"    Analytic calculation time: {t_hess:.6f}s")
            if len(diag_H_list) > 0:
                h_example = diag_H_list[0]
                print(f"    Diag Hessian shape (Layer 0): {h_example.shape}")
                print(f"    Diag Hessian stats: min={h_example.min():.4f}, max={h_example.max():.4f}, mean={h_example.mean():.4f}")
            
            # =====================================================================
            # [6] Quick MAP Evaluation
            # =====================================================================
            print("\n[6] Running MAP evaluation...")
            model.eval()
            preds, labels_list, confs = [], [], []
            
            for batch_idx, batch in enumerate(tqdm(eval_dl_prep, desc="Evaluating")):
                batch_labels = batch.pop('labels')
                
                with torch.no_grad():
                    logits = model(**batch)
                    probs = torch.softmax(logits, dim=-1)
                
                p = probs.argmax(dim=-1)
                c = probs.max(dim=-1).values
                
                preds.extend(p.float().cpu().numpy())
                labels_list.extend(batch_labels.float().cpu().numpy())
                confs.extend(c.float().cpu().numpy())
                
            
            acc, ece, avg_conf = calculate_metrics(preds, confs, labels_list)
            
            print(f"\n[Results] MAP Evaluation:")
            print(f"  Accuracy: {acc:.4f}")
            print(f"  ECE: {ece:.4f}")
            print(f"  Avg Confidence: {avg_conf:.4f}")
            
            # =====================================================================
            # [7] Optimize Prior Precision (using CALIBRATION set, not validation)
            # =====================================================================
            print("\n[7] Optimizing Prior Precision on Calibration Set...")
            optimized_precision = optimize_prior_precision_gd(
                model, calib_dl, accelerator,  # Use calib_dl from train split
                n_steps=20,     # Faster 
                lr=0.1,
                n_samples=5,    # Faster
                init_precision=args.prior_precision
            )
            
            # =====================================================================
            # [8] Givens Bayesian Evaluation (with optimized precision)
            # =====================================================================
            print("\n[8] Running Givens Bayesian Evaluation (with optimized precision)...")
            bayes_res = run_givens_bayesian_evaluation(
                model, eval_dl, accelerator, 
                n_samples=args.bayesian_samples,
                prior_precision=optimized_precision  # Use optimized value!
            )
            
            print(f"\n[Results] Givens Bayesian Evaluation:")
            print(f"  Accuracy: {bayes_res['acc']:.4f}")
            print(f"  ECE: {bayes_res['ece']:.4f}")
            print(f"  Avg Confidence: {bayes_res['conf']:.4f}")
            print(f"  NLL: {bayes_res['nll']:.4f}")
            
            # Comparison
            print(f"\n[Comparison] MAP vs Bayesian (Diagonal NN):")
            print(f"  Accuracy: {acc:.4f} -> {bayes_res['acc']:.4f} ({bayes_res['acc'] - acc:+.4f})")
            print(f"  ECE:      {ece:.4f} -> {bayes_res['ece']:.4f} ({bayes_res['ece'] - ece:+.4f})")
        
        # =====================================================================
        # [8.5] Diagonal + GLM (Functional) Evaluation
        # Uses same Diagonal Hessian as Step 8, but samples in function space
        # =====================================================================
        # [8.5] Diagonal GLM (Functional) Evaluation
        print("\n[8.5] Running Diagonal GLM (Functional) Evaluation (Per-Layer Optimization)...")
        
        # 1. Compute J_calib if not already available
        if 'J_calib' not in locals():
             print("Computing J_calib for Diag GLM optimization...")
             J_calib, calib_f_mu, calib_labels = compute_jacobian_from_loader(
                model, calib_dl, accelerator, max_samples=len(calib_dataset)
             )
        
        # 2. Recompute H_geo_diag from model state
        H_geo_list_tmp = []
        for key, intervention in model.reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                theta = (intervention.angles_map + intervention.delta_angles).flatten()
                w = intervention._jac_weights.flatten()
                h = w * (1 + torch.tan(theta)**2)
                H_geo_list_tmp.append(h.detach().cpu())
        H_geo_diag_tmp = torch.cat(H_geo_list_tmp).float()
        
        # 3. Optimize Per-Layer Precision using the new function!
        diag_glm_precision = optimize_prior_precision_diagonal_glm_perlayer(
             model, H_geo_diag_tmp, J_calib, calib_f_mu, calib_labels,
             accelerator, n_layers=32,
             n_steps=20, lr=0.1, init_precision=1.0, n_functional_samples=50
        )
        print(f"  [Diagonal GLM] Optimized Per-Layer Precision Mean: {diag_glm_precision.mean().item():.4f}")
        
        # 4. Build D_diag with per-layer optimized precision
        # Expand per-layer to per-param
        params_per_layer = H_geo_diag_tmp.shape[0] // 32
        diag_glm_prec_expanded = diag_glm_precision.repeat_interleave(params_per_layer)
        if diag_glm_prec_expanded.shape[0] < H_geo_diag_tmp.shape[0]:
            remainder = H_geo_diag_tmp.shape[0] - diag_glm_prec_expanded.shape[0]
            diag_glm_prec_expanded = torch.cat([diag_glm_prec_expanded, diag_glm_precision[-1].expand(remainder)])
        D_diag_glm_separate = (H_geo_diag_tmp + diag_glm_prec_expanded.cpu()).float()
        
        diag_glm_res = run_diagonal_glm_bayesian_evaluation(
            model, D_diag_glm_separate, eval_dl, accelerator,
            n_samples=args.bayesian_samples
        )
        
        print(f"\n[Results] Diagonal GLM Bayesian Evaluation:")
        print(f"  Accuracy: {diag_glm_res['acc']:.4f}")
        print(f"  ECE: {diag_glm_res['ece']:.4f}")
        print(f"  Avg Confidence: {diag_glm_res['conf']:.4f}")
        print(f"  NLL: {diag_glm_res['nll']:.4f}")
        
        # =====================================================================
        # [9] Block K-FAC GLM Evaluation (Layer-Decoupled)
        # =====================================================================
        print("\n" + "="*70)
        print("[9] Block K-FAC GLM Evaluation (Layer-Decoupled)")
        print("="*70)
        
        # 9.1 Compute Per-Layer Jacobians on Training Set
        print(f"\n[9.1] Computing Per-Layer Jacobians on Train Set ({len(train_dataset)} samples)...")
        J_train_layers, train_f_mu, _ = compute_jacobian_from_loader_perlayer(
            model, train_dl, accelerator, max_samples=len(train_dataset)
        )
        n_layers = len(J_train_layers)
        
        # 9.2 Compute Per-Layer Hessians
        print(f"\n[9.2] Building Per-Layer Diagonal Hessians...")
        H_geo_layers = []
        theta_map_layers = []
        for key, intervention in model.reft_model.interventions.items():
            if isinstance(intervention, GivensReftIntervention):
                theta = (intervention.angles_map + intervention.delta_angles).flatten()
                w = intervention._jac_weights.flatten()
                h = w * (1 + torch.tan(theta.float())**2)
                H_geo_layers.append(h.detach().cpu())
                theta_map_layers.append(theta.detach().cpu())
        
        # 9.3 Optimize Per-Layer λ for Block GLM (using GLM functional objective)
        # Note: We reuse the Diagonal GLM optimizer for λ. The actual Block K-FAC 
        # evaluation uses full LowRank structure, but λ is tuned with Diagonal approx.
        print(f"\n[9.3] Optimizing Per-Layer λ for Block GLM (GLM Functional Objective)...")
        
        # Compute J_calib if not already available (should be from Step 8.5)
        if 'J_calib' not in locals():
            print("  Computing J_calib for Block GLM optimization...")
            J_calib, calib_f_mu, calib_labels = compute_jacobian_from_loader(
                model, calib_dl, accelerator, max_samples=len(calib_dataset)
            )
        
        # Build H_geo_diag for optimizer
        H_geo_diag_tmp = torch.cat([h.flatten() for h in H_geo_layers]).float()
        
        block_glm_precision = optimize_prior_precision_diagonal_glm_perlayer(
            model, H_geo_diag_tmp, J_calib, calib_f_mu, calib_labels,
            accelerator, n_layers=n_layers,
            n_steps=20, lr=0.1, init_precision=1.0, n_functional_samples=50
        )
        print(f"  Block GLM Precision Mean: {block_glm_precision.mean().item():.4f}")
        
        # 9.4 Build Per-Layer D_diag
        D_diag_layers = []
        for l in range(n_layers):
            prec_l = block_glm_precision[l].item() if l < len(block_glm_precision) else block_glm_precision.mean().item()
            D_l = H_geo_layers[l] + prec_l
            D_diag_layers.append(D_l.float())
        
        # 9.5 Build BlockwiseLowRankLaplace
        print(f"\n[9.4] Building BlockwiseLowRankLaplace (with Exact GGN correction)...")
        H_scale = 1.0  # Using full training set
        block_laplace = BlockwiseLowRankLaplace(
            D_diag_layers, J_train_layers, logits=train_f_mu, H_scale=H_scale, device=accelerator.device
        )
        
        # 9.6 Run Block GLM Evaluation
        print(f"\n[9.5] Running Block GLM Evaluation...")
        block_glm_res = run_block_glm_bayesian_evaluation(
            model, block_laplace, eval_dl, accelerator,
            n_samples=args.bayesian_samples
        )
        
        print(f"\n[Results] Block K-FAC GLM Evaluation:")
        print(f"  Accuracy: {block_glm_res['acc']:.4f}")
        print(f"  ECE: {block_glm_res['ece']:.4f}")
        print(f"  Avg Confidence: {block_glm_res['conf']:.4f}")
        print(f"  NLL: {block_glm_res['nll']:.4f}")
        
        # =====================================================================
        # [10] Block K-FAC NN Evaluation (Layer-Decoupled)
        # =====================================================================
        print("\n" + "="*70)
        print("[10] Block K-FAC NN Evaluation (Layer-Decoupled)")
        print("="*70)
        
        # 10.1 Optimize Per-Layer λ for Block NN (SEPARATE from GLM!)
        print(f"\n[10.1] Optimizing Per-Layer λ for Block NN (Separate from GLM)...")
        block_nn_precision = optimize_prior_precision_lowrank_nn_perlayer(
            model, calib_dl, accelerator,
            n_steps=20, lr=0.1, init_precision=1.0, n_samples=10
        )
        print(f"  Block NN Precision Mean: {block_nn_precision.mean().item():.4f}")
        
        # 10.2 Rebuild BlockwiseLowRankLaplace with NN-optimized precision
        D_diag_layers_nn = []
        for l in range(n_layers):
            prec_l = block_nn_precision[l].item() if l < len(block_nn_precision) else block_nn_precision.mean().item()
            D_l = H_geo_layers[l] + prec_l
            D_diag_layers_nn.append(D_l.float())
        
        block_laplace_nn = BlockwiseLowRankLaplace(
            D_diag_layers_nn, J_train_layers, H_scale=H_scale, device=accelerator.device
        )
        
        # 10.3 Run Block NN Evaluation
        print(f"\n[10.2] Running Block NN Evaluation...")
        block_nn_res = run_block_nn_bayesian_evaluation(
            model, block_laplace_nn, theta_map_layers, eval_dl, accelerator,
            n_samples=args.bayesian_samples
        )
        
        print(f"\n[Results] Block K-FAC NN Evaluation:")
        print(f"  Accuracy: {block_nn_res['acc']:.4f}")
        print(f"  ECE: {block_nn_res['ece']:.4f}")
        print(f"  Avg Confidence: {block_nn_res['conf']:.4f}")
        print(f"  NLL: {block_nn_res['nll']:.4f}")
        
        # Rename for final comparison
        glm_res = block_glm_res
        lowrank_nn_res = block_nn_res
        
        print(f"\n[Results] Low Rank NN Bayesian Evaluation (Validation Set):")
        print(f"  Accuracy: {lowrank_nn_res['acc']:.4f}")
        print(f"  ECE: {lowrank_nn_res['ece']:.4f}")
        print(f"  Avg Confidence: {lowrank_nn_res['conf']:.4f}")
        print(f"  NLL: {lowrank_nn_res['nll']:.4f}")
        
        # Final Comparison (now includes all 5 methods: 2x2 matrix + MAP)
        print(f"\n" + "="*70)
        print(f"[Final Comparison] 2x2 Experiment Matrix + MAP")
        print(f"="*70)
        print(f"{'Method':<25} {'Accuracy':<12} {'ECE':<12}")
        print(f"-"*70)
        # Use fallbacks for variables that may not be defined if steps were skipped
        map_acc = acc if 'acc' in dir() else 0.0
        map_ece = ece if 'ece' in dir() else 0.0
        diag_nn_acc = bayes_res['acc'] if 'bayes_res' in dir() else 'N/A'
        diag_nn_ece = bayes_res['ece'] if 'bayes_res' in dir() else 'N/A'
        print(f"{'MAP':<25} {map_acc:<12.4f} {map_ece:<12.4f}")
        if 'bayes_res' in dir():
            print(f"{'Diagonal + NN':<25} {bayes_res['acc']:<12.4f} {bayes_res['ece']:<12.4f}")
        else:
            print(f"{'Diagonal + NN':<25} {'SKIPPED':<12} {'SKIPPED':<12}")
        print(f"{'Diagonal + GLM':<25} {diag_glm_res['acc']:<12.4f} {diag_glm_res['ece']:<12.4f}")
        print(f"{'LowRank + GLM':<25} {glm_res['acc']:<12.4f} {glm_res['ece']:<12.4f}")
        print(f"{'LowRank + NN':<25} {lowrank_nn_res['acc']:<12.4f} {lowrank_nn_res['ece']:<12.4f}")
        print(f"="*70)
        
        results_log.append({
            "step": step,
            "map_accuracy": acc,
            "map_ece": ece,
            "map_confidence": avg_conf,
            # Diagonal + NN (conditional)
            "diag_nn_prior_precision": optimized_precision.tolist() if 'optimized_precision' in dir() and torch.is_tensor(optimized_precision) else (optimized_precision if 'optimized_precision' in dir() else None),
            "diag_nn_accuracy": bayes_res['acc'] if 'bayes_res' in dir() else None,
            "diag_nn_ece": bayes_res['ece'] if 'bayes_res' in dir() else None,
            "diag_nn_nll": bayes_res['nll'] if 'bayes_res' in dir() else None,
            # Diagonal + GLM
            "diag_glm_accuracy": diag_glm_res['acc'],
            "diag_glm_ece": diag_glm_res['ece'],
            "diag_glm_nll": diag_glm_res['nll'],
            # LowRank + GLM
            "lowrank_glm_prior_precision": float(block_glm_precision.mean().item()) if 'block_glm_precision' in dir() else None,
            "lowrank_glm_accuracy": glm_res['acc'],
            "lowrank_glm_ece": glm_res['ece'],
            "lowrank_glm_nll": glm_res['nll'],
            # LowRank + NN
            "lowrank_nn_accuracy": lowrank_nn_res['acc'],
            "lowrank_nn_ece": lowrank_nn_res['ece'],
            "lowrank_nn_nll": lowrank_nn_res['nll'],
            # Metadata (conditional)
            "total_givens_params": total_givens_params if 'total_givens_params' in dir() else None,
            "forward_time_per_batch": t_forward if 't_forward' in dir() else None,
            "hessian_time": t_hess if 't_hess' in dir() else None,
            "hessian_samples": N_computed_train if 'N_computed_train' in dir() else None,
            "calib_samples": calib_labels.shape[0]
        })
        
        # Cleanup
        del base_model, reft_model, model
        torch.cuda.empty_cache()
    
    # Save results
    if accelerator.is_main_process:
        with open(f"{args.output_dir}/results.json", "w") as f:
            json.dump(results_log, f, indent=2)
        print(f"\nResults saved to {args.output_dir}/results.json")


if __name__ == "__main__":
    main()
