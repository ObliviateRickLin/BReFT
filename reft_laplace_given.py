# =============================================================================
# ReFT Laplace Revised - CORRECT Post-hoc Bayes & GGN
# 
# THEORETICAL FIXES & UPDATES:
# 1. Hessian = Lambda * I + H_scale * GGN (J^T * W * J)
#    (Use H_scale = N_full / N_subset to correct precision scale)
# 2. NN Sampling now correctly returns (S, D) and injects into delta_angles.
# 3. LowRank Woodbury Formula corrected (1/lam^2 coefficient).
# 4. Evaluation memory and scalar handling fixed.
# 5. Added ECE (Expected Calibration Error) metric.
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
import copy

# ==============================================================================
# MONKEY PATCHES
# ==============================================================================
import pyvene.models.intervenable_base
def safe_str(self):
    return f"<{self.__class__.__name__} (Patched)>"
pyvene.models.intervenable_base.BaseModel.__str__ = safe_str
print("[System] Applied PyVene patch.")


# ==============================================================================
# JIT-Compiled Givens Functions (REUSED from reft_laplace_given.py)
# ==============================================================================
try:
    from numba import njit, prange
    import numba
    print("[System] Numba detected. Using optimized Givens kernels.")
except ImportError:
    print("[System] Numba not found. Please install numba for acceleration.")
    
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
    """
    d = angles.shape[0]
    grad_angles = np.zeros(d, dtype=np.float32)
    current_Y = Y.copy()
    current_M = grad_Y.copy()
    idx = 0 
    
    for i in range(p):
        for j in range(i + 1, n):
            theta = angles[idx]
            c = np.cos(theta)
            s = np.sin(theta)
            
            Y_i_curr = current_Y[i].copy()
            Y_j_curr = current_Y[j].copy()
            
            Y_i_prev = c * Y_i_curr + s * Y_j_curr
            Y_j_prev = -s * Y_i_curr + c * Y_j_curr
            
            term1 = np.dot(current_M[i], -s * Y_i_prev - c * Y_j_prev)
            term2 = np.dot(current_M[j], c * Y_i_prev - s * Y_j_prev)
            grad_angles[idx] = term1 + term2
            
            M_i_curr = current_M[i].copy()
            M_j_curr = current_M[j].copy()
            
            current_M[i] = c * M_i_curr + s * M_j_curr
            current_M[j] = -s * M_i_curr + c * M_j_curr
            
            current_Y[i] = Y_i_prev
            current_Y[j] = Y_j_prev
            
            idx += 1
            
    return grad_angles

@torch.jit.script
def Y_to_givens_jit(Y: torch.Tensor) -> torch.Tensor:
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

class GivensAutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, angles, n, p):
        angles_np = angles.detach().cpu().numpy().astype(np.float32)
        Y_np = givens_forward_numba(angles_np, n, p)
        Y = torch.from_numpy(Y_np)
        ctx.save_for_backward(Y, angles)
        ctx.n = n
        ctx.p = p
        return Y.to(angles.device)

    @staticmethod
    def backward(ctx, grad_Y):
        Y, angles = ctx.saved_tensors
        n = ctx.n
        p = ctx.p
        grad_Y_np = grad_Y.detach().cpu().numpy().astype(np.float32)
        Y_np = Y.detach().cpu().numpy().astype(np.float32)
        angles_np = angles.detach().cpu().numpy().astype(np.float32)
        grad_angles_np = givens_backward_numba(grad_Y_np, Y_np, angles_np, n, p)
        grad_angles = torch.from_numpy(grad_angles_np).to(angles.device)
        return grad_angles, None, None

# ==============================================================================
# Revised Givens ReFT Intervention
# ==============================================================================
class GivensReftIntervention(nn.Module):
    def __init__(self, original_intervention, embed_dim, low_rank_dim):
        super().__init__()
        self.is_source_constant = getattr(original_intervention, 'is_source_constant', True)
        self.is_repr_distributed = getattr(original_intervention, 'is_repr_distributed', True)
        self.keep_last_dim = getattr(original_intervention, 'keep_last_dim', True)
        self.use_fast = getattr(original_intervention, 'use_fast', False)
        self.embed_dim = embed_dim
        
        self.learned_source = original_intervention.learned_source
        self.dropout = original_intervention.dropout
        self.act_fn = original_intervention.act_fn
        
        # Initial Orthogonal Matrix
        ortho_weight = original_intervention.rotate_layer.weight
        if ortho_weight.shape[0] < ortho_weight.shape[1]:
            R_map = ortho_weight.T.detach().clone()
        else:
            R_map = ortho_weight.detach().clone()
            
        target_dtype = torch.float32 # FORCE FP32
        target_device = self.learned_source.weight.device
        
        angles_map = Y_to_givens_jit(R_map.to(torch.float32))
        self.register_buffer('angles_map', angles_map.to(target_dtype))
        
        n, p = embed_dim, low_rank_dim
        d = n * p - p * (p + 1) // 2
        # Delta angles: MAP at 0
        self.delta_angles = nn.Parameter(torch.zeros(d, dtype=target_dtype, device=target_device))
        
        self.n = n
        self.p = p
        
        weights = []
        for i in range(p):
            for j in range(i + 1, n):
                weights.append(j - i - 1)
        jac_weights = torch.tensor(weights, dtype=target_dtype, device=target_device)
        self.register_buffer('_jac_weights', jac_weights)
        
        print(f"[GivensReftIntervention] n={n}, p={p}, d={d}")

    def get_rotation(self, override_angles=None):
        if override_angles is not None:
            # Override is FULL ANGLES (map + delta')
            total_angles = override_angles.float()
        else:
            # Default: map + delta
            total_angles = (self.angles_map + self.delta_angles).float()
            
        R = GivensAutogradFunction.apply(total_angles, self.n, self.p)
        return R.to(self.delta_angles.device)

    def forward(self, base, source=None, subspaces=None, override_angles=None):
        R = self.get_rotation(override_angles=override_angles)
        R = R.to(base.dtype)
        
        rotated_base = base @ R
        learned = self.act_fn(self.learned_source(base))
        # ReFT logic: output = base + (learned - base@R)@R^T
        output = base + torch.matmul(
            (learned - rotated_base).to(R.dtype), 
            R.T
        )
        return self.dropout(output.to(base.dtype))

    def get_geometric_hessian(self):
        """Debug function"""
        theta = self.angles_map + self.delta_angles
        w = self._jac_weights
        tan_theta = torch.tan(theta.float())
        sec2_theta = 1 + tan_theta**2
        return w.float() * sec2_theta

# ==============================================================================
# Jacobian Computation & Whitening
# ==============================================================================
def whiten_jacobian(J, logits):
    probs = torch.softmax(logits.float(), dim=-1)
    # Clamp probabilities to prevent vanishing Hessian (W -> 0) if model is overconfident
    probs = probs.clamp(min=1e-4, max=1.0 - 1e-4)
    N, C = probs.shape
    device = J.device
    
    p_diag = torch.diag_embed(probs)
    p_outer = torch.bmm(probs.unsqueeze(2), probs.unsqueeze(1))
    W = p_diag - p_outer
    
    # Robust Eigendecomposition with jitter
    W = W + 1e-6 * torch.eye(C, device=device).unsqueeze(0)
    
    try:
        L_eig, U = torch.linalg.eigh(W)
    except Exception as e:
        print(f"  [Warning] Eigh failed: {e}. Fallback to diag approx.")
        sqrt_W = torch.diag_embed(torch.sqrt(probs * (1 - probs) + 1e-6))
        J_tilde = torch.bmm(sqrt_W, J)
        return J_tilde.view(N*C, -1)

    L_plus = L_eig.clamp(min=1e-6)
    L_sqrt = torch.sqrt(L_plus)
    
    sqrt_W = torch.bmm(U, torch.diag_embed(L_sqrt))
    sqrt_W = torch.bmm(sqrt_W, U.transpose(1, 2))
    
    J_tilde = torch.bmm(sqrt_W, J)
    return J_tilde.view(N*C, -1)

def compute_whitened_jacobian_per_layer(model, loader, accelerator, max_samples=None):
    model.eval()
    layers = [m for m in model.modules() if isinstance(m, GivensReftIntervention)]
    n_layers = len(layers)
    J_tilde_layers = [[] for _ in range(n_layers)]
    all_logits = []
    all_labels = []
    n_samples_processed = 0
    
    for layer in layers:
        layer.delta_angles.requires_grad_(True)
        
    for batch in tqdm(loader, desc="Computing Jacobians"):
        if max_samples and n_samples_processed >= max_samples:
            break
            
        batch_labels = batch.pop('labels')
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}
        bs = batch['input_ids'].shape[0]
        
        logits = model(**batch)
        n_classes = logits.shape[1]
        
        all_grads = [[[] for _ in range(bs)] for _ in range(n_layers)]
        
        for i in range(bs):
            for c in range(n_classes):
                model.zero_grad()
                # DISABLE AUTOCAST FOR JACOBIAN
                with torch.cuda.amp.autocast(enabled=False):
                    logits_fp32 = logits.float()
                    score = logits_fp32[i, c]
                    # Retain graph unless it's the very last item in batch
                    is_last = (i == bs - 1) and (c == n_classes - 1)
                    score.backward(retain_graph=(not is_last))
                
                for l_idx, layer in enumerate(layers):
                    if layer.delta_angles.grad is not None:
                        g = layer.delta_angles.grad.flatten().detach()
                    else:
                        g = torch.zeros_like(layer.delta_angles).flatten()
                    all_grads[l_idx][i].append(g)
            model.zero_grad()
            
        for l_idx in range(n_layers):
            raw_J_list = []
            for i in range(bs):
                raw_J_list.append(torch.stack(all_grads[l_idx][i])) 
            raw_J = torch.stack(raw_J_list).to(logits.dtype).float()
            J_tilde = whiten_jacobian(raw_J, logits.detach())
            J_tilde_layers[l_idx].append(J_tilde.cpu())
        
        all_logits.append(logits.detach().cpu())
        all_labels.append(batch_labels.cpu())
        n_samples_processed += bs
        
    final_J_tilde_layers = [torch.cat(l, dim=0) for l in J_tilde_layers]
    final_logits = torch.cat(all_logits, dim=0)
    final_labels = torch.cat(all_labels, dim=0)
    
    # LOG J INFO
    print("\n[J_tilde Stats Check]")
    for li, Jt in enumerate(final_J_tilde_layers):
        if li < 3: # Print first 3 layers only
            print(f"  Layer {li}: AbsMean={Jt.abs().mean().item():.4e}, Max={Jt.abs().max().item():.4e}")
    
    for layer in layers:
        layer.delta_angles.requires_grad_(False)
        
    return final_J_tilde_layers, final_logits, final_labels

# ==============================================================================
# H_geo Logging
# ==============================================================================
def log_hessian_stats(model, J_tilde_layers):
    print("\n[Hessian Stats] Geometric vs Data (GGN)")
    layers = [m for m in model.modules() if isinstance(m, GivensReftIntervention)]
    for idx, (layer, J_tilde) in enumerate(zip(layers, J_tilde_layers)):
        h_geo = layer.get_geometric_hessian().detach()
        J_tilde_gpu = J_tilde.to(layer.delta_angles.device)
        h_data_diag = (J_tilde_gpu ** 2).sum(dim=0)
        
        print(f"  Layer {idx}: Ratio (Mean) H_data / H_geo: {h_data_diag.mean() / (h_geo.mean() + 1e-6):.2f}x")

# ==============================================================================
# Metric Utilities
# ==============================================================================
def compute_ece(probs, labels, n_bins=15):
    """
    Expected Calibration Error
    """
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    confidences, predictions = torch.max(probs, 1)
    accuracies = predictions.eq(labels)
    
    ece = torch.zeros(1, device=probs.device)
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            accuracy = accuracies[in_bin].float().mean()
            avg_confidence = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence - accuracy) * prop_in_bin
            
    return ece.item()

# ==============================================================================
# Laplace Representations (Block-wise)
# ==============================================================================
class BlockDiagonalLaplace:
    def __init__(self, J_tilde_layers, prior_precisions, device):
        self.means = []     
        self.sigmas = []    
        self.device = device
        
        for J_t, prec in zip(J_tilde_layers, prior_precisions):
            J_t = J_t.to(device)
            # J_t is ALREADY scaled by sqrt(H_scale) in main!
            H_diag = (J_t ** 2).sum(dim=0)
            H_total = H_diag + prec
            Sigma = 1.0 / H_total.clamp(min=1e-6)
            
            self.sigmas.append(Sigma)
            self.means.append(torch.zeros_like(Sigma)) 

    def sample(self, n_samples):
        """
        Return list of [S, D] tensors matrix
        """
        samples_layers = []
        for mu, sigma in zip(self.means, self.sigmas):
            std = torch.sqrt(sigma) # (D,)
            # eps: (S, D)
            eps = torch.randn(n_samples, mu.numel(), device=self.device)
            # mu: (D,) -> (1, D)
            mu_exp = mu.unsqueeze(0)
            std_exp = std.unsqueeze(0)
            
            s = mu_exp + eps * std_exp
            samples_layers.append(s)
        return samples_layers

    def predictive_variance(self, J_layers):
        batch_size = J_layers[0].shape[0]
        n_classes = J_layers[0].shape[1]
        total_var = torch.zeros(batch_size, n_classes, n_classes, device=self.device)
        
        for J, Sigma in zip(J_layers, self.sigmas):
            J = J.to(self.device).float()
            Sigma = Sigma.to(self.device).float()
            J_scaled = J * torch.sqrt(Sigma).reshape(1, 1, -1)
            Var_l = torch.matmul(J_scaled, J_scaled.transpose(1, 2))
            total_var += Var_l
        return total_var


class BlockLowRankLaplace:
    def __init__(self, J_tilde_layers, prior_precisions, device):
        self.J_tilde_layers = [j.to(device).float() for j in J_tilde_layers]
        self.precisions = prior_precisions 
        self.device = device
        self.K_invs = [] 
        
        print("  [LowRank] Precomputing Woodbury Inverses...")
        for J, lam in zip(self.J_tilde_layers, self.precisions):
            N, D = J.shape
            lam = float(lam)
            
            # K = I + J @ J.T / lam
            # J is already scaled by sqrt(H_scale)
            J_scaled = J / np.sqrt(lam)
            K = torch.eye(N, device=device) + J_scaled @ J_scaled.T
            
            L_K = torch.linalg.cholesky(K + 1e-4 * torch.eye(N, device=device))
            self.K_invs.append(L_K)

    def sample(self, n_samples):
        """
        Sample theta ~ N(0, H^{-1})
        """
        samples_layers = []
        for J, lam, L_K in zip(self.J_tilde_layers, self.precisions, self.K_invs):
            N, D = J.shape
            lam = float(lam)
            
            layer_samples = []
            for _ in range(n_samples):
                z_d = torch.randn(D, device=self.device)
                z_n = torch.randn(N, device=self.device)
                
                b = np.sqrt(lam) * z_d + J.T @ z_n
                
                # CORRECT Woodbury Formula:
                # y = K^{-1} (J b / lam)
                rhs = (J @ b / lam).unsqueeze(1)
                y = torch.cholesky_solve(rhs, L_K).squeeze(1)
                
                # x = b/lam - J^T y / lam
                x = (b / lam) - (J.T @ y) / lam
                layer_samples.append(x)
                
            samples_layers.append(torch.stack(layer_samples, dim=0)) # (S, D)
        return samples_layers

    def predictive_variance(self, J_new_layers):
        bs, nc = J_new_layers[0].shape[:2]
        total_var = torch.zeros(bs, nc, nc, device=self.device)
        
        for J_new, J_train, lam, L_K in zip(J_new_layers, self.J_tilde_layers, self.precisions, self.K_invs):
            J_new = J_new.to(self.device).float()
            lam = float(lam)
            
            term1 = torch.matmul(J_new, J_new.transpose(1, 2)) / lam
            A = torch.matmul(J_new, J_train.T)
            
            A_flat = A.view(-1, A.shape[-1])
            X_flat_T = torch.cholesky_solve(A_flat.T, L_K)
            X_flat = X_flat_T.T
            X = X_flat.view(bs, nc, -1)
            
            term2 = torch.matmul(A, X.transpose(1, 2)) / (lam**2)
            total_var += (term1 - term2)
            
        return total_var


# ==============================================================================
# Evaluation Pipelines (FIXED)
# ==============================================================================
def eval_glm(model, laplace, eval_loader, accelerator, n_samples=30):
    model.eval()
    preds, labels_list, confs = [], [], []
    all_prob_means = []

    nll_sum = 0
    cnt = 0
    layers = [m for m in model.modules() if isinstance(m, GivensReftIntervention)]
    n_layers = len(layers)

    # ENABLE GRADS for GLM Jacobian
    for l in layers:
        l.delta_angles.requires_grad_(True)

    for batch_idx, batch in enumerate(tqdm(eval_loader, desc="GLM Eval")):
        labels = batch.pop('labels')
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}

        logits = model(**batch)  # (bs, nc)
        bs, nc = logits.shape
        f_mu = logits

        # -------- raw Jacobians wrt delta_angles --------
        J_layers = [[] for _ in range(n_layers)]
        for i in range(bs):
            for c in range(nc):
                model.zero_grad()
                with torch.cuda.amp.autocast(enabled=False):
                    logits_fp32 = logits.float()
                    is_last = (i == bs - 1) and (c == nc - 1)
                    logits_fp32[i, c].backward(retain_graph=(not is_last))

                for l_idx, l in enumerate(layers):
                    g = l.delta_angles.grad.flatten().detach() if l.delta_angles.grad is not None \
                        else torch.zeros(l.delta_angles.numel(), device=l.delta_angles.device)
                    J_layers[l_idx].append(g)
            model.zero_grad()

        # shape: list[(bs,nc,D)]
        J_layers = [torch.stack(l_grads).view(bs, nc, -1) for l_grads in J_layers]

        # -------- IMPORTANT FIX: whiten per layer using current logits --------
        # whiten_jacobian expects (N,C,D) and logits (N,C), returns (N*C,D)
        J_tilde_layers = []
        for l_idx in range(n_layers):
            raw_J = J_layers[l_idx].float()
            J_tilde_flat = whiten_jacobian(raw_J, logits.detach())      # (bs*nc, D)
            J_tilde = J_tilde_flat.view(bs, nc, -1).contiguous()        # (bs, nc, D)
            J_tilde_layers.append(J_tilde)

        if batch_idx == 0:
            print(f"  [GLM Debug] J_tilde layer0 absmean: {J_tilde_layers[0].abs().mean().item():.4e}, "
                  f"max: {J_tilde_layers[0].abs().max().item():.4e}")

        # Predictive covariance in logit space (bs, nc, nc)
        Sigma_f = laplace.predictive_variance(J_tilde_layers)

        L_sig = torch.linalg.cholesky(
            Sigma_f + 1e-4 * torch.eye(nc, device=accelerator.device).unsqueeze(0)
        )
        eps = torch.randn(n_samples, bs, nc, 1, device=accelerator.device)
        f_samples = f_mu.unsqueeze(0).unsqueeze(-1) + torch.matmul(L_sig.unsqueeze(0), eps)
        f_samples = f_samples.squeeze(-1)  # (S, bs, nc)

        probs = torch.softmax(f_samples, dim=-1).mean(dim=0)  # (bs, nc)
        p = probs.argmax(dim=-1)
        c = probs.max(dim=-1).values
        nll = F.nll_loss(torch.log(probs.clamp(min=1e-10)), labels.to(accelerator.device), reduction='sum')

        preds.extend(p.cpu().numpy())
        confs.extend(c.detach().cpu().numpy())
        labels_list.extend(labels.cpu().numpy())
        all_prob_means.append(probs.detach())
        nll_sum += nll.item()
        cnt += bs

    acc = np.mean(np.array(preds) == np.array(labels_list))
    ece = compute_ece(torch.cat(all_prob_means), torch.tensor(labels_list, device=accelerator.device))

    for l in layers:
        l.delta_angles.requires_grad_(False)

    return acc, nll_sum / cnt, ece

def eval_nn(model, laplace, eval_loader, accelerator, n_samples=30):
    model.eval()
    preds, labels_list, confs = [], [], []
    all_prob_means = []
    
    nll_sum = 0
    cnt = 0
    layers = [m for m in model.modules() if isinstance(m, GivensReftIntervention)]
    orig_deltas = [l.delta_angles.data.clone() for l in layers]
    
    # Sample ONCE per eval loop for efficiency, or per batch?
    # Standard is to sample a set of model candidates and evaluate them on the whole set.
    # But here we do per-batch for consistency with code structure. 
    # Let's sample ONCE globally for this function call to simulate "Ensemble of N models"
    delta_samples = laplace.sample(n_samples) # list of (S, D)
    
    for batch in tqdm(eval_loader, desc="NN Eval"):
        labels = batch.pop('labels')
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}
        bs = batch['input_ids'].shape[0]
        
        all_probs = []
        for s in range(n_samples):
            # inject
            for l_idx, l in enumerate(layers):
                l.delta_angles.data = delta_samples[l_idx][s].to(l.delta_angles.dtype)
            
            with torch.no_grad():
                logits = model(**batch)
                all_probs.append(torch.softmax(logits, dim=-1))
        
        probs = torch.stack(all_probs).mean(dim=0)
        p = probs.argmax(dim=-1)
        c = probs.max(dim=-1).values
        nll = F.nll_loss(torch.log(probs.clamp(min=1e-10)), labels.to(accelerator.device), reduction='sum')
        
        preds.extend(p.cpu().numpy())
        confs.extend(c.detach().cpu().numpy()) # Detach fix
        labels_list.extend(labels.cpu().numpy())
        all_prob_means.append(probs.detach())
        nll_sum += nll.item()
        cnt += bs
        
    for l_idx, l in enumerate(layers):
        l.delta_angles.data = orig_deltas[l_idx]
        
    acc = np.mean(np.array(preds) == np.array(labels_list))
    ece = compute_ece(torch.cat(all_prob_means), torch.tensor(labels_list, device=accelerator.device))
    return acc, nll_sum/cnt, ece


# ==============================================================================
# Mains & Wrappers
# ==============================================================================
class WrappedReftModel(nn.Module):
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

def wrap_interventions_with_givens(reft_model, embed_dim, low_rank_dim):
    new_interventions = {}
    for key, intervention in reft_model.interventions.items():
        if hasattr(intervention, 'rotate_layer'):
            wrapped = GivensReftIntervention(intervention, embed_dim, low_rank_dim)
            new_interventions[key] = wrapped
        else:
            new_interventions[key] = intervention
    reft_model.interventions = nn.ModuleDict(new_interventions)
    return reft_model

import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="ReFT Laplace Revised")
    parser.add_argument("--checkpoint_dir", type=str, default="./outputs_reft_map", help="Dir containing checkpoints")
    parser.add_argument("--model_path", type=str, default="/gemini/code/models/Llama-2-7b-chat-hf")
    parser.add_argument("--task_name", type=str, default="ARC-Challenge")
    parser.add_argument("--max_samples", type=int, default=400, help="Samples for Hessian construction")
    parser.add_argument("--output_dir", type=str, default="./outputs_reft_laplace_revised")
    return parser.parse_args()

def optimize_prior_precision_diagonal_nn_perlayer(model, calib_loader, accelerator, n_steps=50, lr=0.1, 
                                 n_samples=5, init_precision=1.0):
    """
    Optimize PER-LAYER prior_precision using gradient descent on CALIBRATION set NLL.
    This uses NN sampling (sampling delta_angles directly).
    """
    # Count layers
    n_layers = sum(1 for _, intervention in model.reft_model.interventions.items() 
                   if isinstance(intervention, GivensReftIntervention))
    
    print(f"\n[Optimizing Per-Layer Prior Precision (Diagonal NN Sampling)]")
    print(f"  n_layers={n_layers}, n_steps={n_steps}, lr={lr}, n_samples={n_samples}")
    
    # Log-space parameterization for positivity (per-layer)
    log_precision = torch.full((n_layers,), np.log(init_precision), 
                               device=accelerator.device, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([log_precision], lr=lr)
    
    # Collect geometric Hessians and theta_MAP (fixed during optimization)
    h_geos = []
    theta_maps = []
    original_params = {} 
    layer_keys = [] 
    
    for key, intervention in model.reft_model.interventions.items():
        if isinstance(intervention, GivensReftIntervention):
            theta = (intervention.angles_map + intervention.delta_angles).float()
            w = intervention._jac_weights.float()
            h_geo = w * (1 + torch.tan(theta)**2)
            h_geos.append(h_geo.detach())
            theta_maps.append(theta.detach())
            original_params[key] = intervention.delta_angles
            layer_keys.append(key)
    
    # Collect ALL calibration batches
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
    
    for step in range(n_steps):
        optimizer.zero_grad()
        total_nll = 0.0
        
        for batch in calib_batches:
            precision = torch.exp(log_precision)
            batch_labels = batch['labels']
            batch_input = {k: v for k, v in batch.items() if k != 'labels'}
            
            all_probs = []
            
            for s in range(n_samples):
                idx = 0
                for key, intervention in model.reft_model.interventions.items():
                    if isinstance(intervention, GivensReftIntervention):
                        layer_prec = precision[idx]
                        h_total = h_geos[idx] + layer_prec
                        std = 1.0 / torch.sqrt(h_total.clamp(min=1e-6))
                        eps = torch.randn_like(std)
                        theta_s = theta_maps[idx] + std * eps
                        
                        diff_delta = (theta_s - intervention.angles_map.float()).to(original_params[key].dtype)
                        
                        # Parameter Swap
                        if 'delta_angles' in intervention._parameters:
                            del intervention._parameters['delta_angles']
                        intervention.delta_angles = diff_delta
                        idx += 1
                
                logits = model(**batch_input)
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs)
                
                # Restore
                for key, intervention in model.reft_model.interventions.items():
                    if isinstance(intervention, GivensReftIntervention):
                        if hasattr(intervention, 'delta_angles') and not isinstance(intervention.delta_angles, nn.Parameter):
                            delattr(intervention, 'delta_angles')
                        intervention.register_parameter('delta_angles', original_params[key])
            
            mean_probs = torch.stack(all_probs, dim=0).mean(dim=0)
            log_probs = torch.log(mean_probs.clamp(min=1e-10))
            nll = F.nll_loss(log_probs, batch_labels, reduction='sum')
            total_nll += nll.item()
            
            loss = nll / total_samples
            loss.backward()
            
        optimizer.step()
        
        if step % 10 == 0 or step == n_steps - 1:
             print(f"  Step {step:3d}: NLL={total_nll/total_samples:.4f}, Mean Lambda={torch.exp(log_precision).mean().item():.4f}")

    final_precision = torch.exp(log_precision).detach()
    return final_precision

def optimize_prior_precision_diagonal_glm_perlayer(
    model,
    calib_loader,
    accelerator,
    J_tilde_train_layers,          # list of (M, D_l), already whitened (and already *sqrt_scale if defined)
    n_steps=50,
    lr=0.1,
    init_precision=10.0,
    n_functional_samples=30,
):
    """
    Optimize per-layer lambda for Diagonal GLM using *functional sampling in logits space*.
    Consistent with whitened J used to build Hessian.
    """
    device = accelerator.device
    layers = [m for m in model.modules() if isinstance(m, GivensReftIntervention)]
    n_layers = len(layers)
    print(f"\n[Optimizing Per-Layer Prior Precision (Diagonal GLM, batch functional)]")
    print(f"  n_layers={n_layers}, n_steps={n_steps}, lr={lr}, n_func_samples={n_functional_samples}")

    # Precompute H_data_diag per layer from TRAIN (GGN diag in whitened space)
    H_data_diag_layers = []
    for Jt in J_tilde_train_layers:
        Jt_dev = Jt.to(device).float()            # (M, D_l)
        H_data_diag_layers.append((Jt_dev ** 2).sum(dim=0))  # (D_l,)

    log_precision = torch.full(
        (n_layers,), float(np.log(init_precision)),
        device=device, dtype=torch.float32, requires_grad=True
    )
    optimizer = torch.optim.Adam([log_precision], lr=lr)

    # enable grads for Jacobian extraction
    for l in layers:
        l.delta_angles.requires_grad_(True)

    for step in range(n_steps):
        optimizer.zero_grad()
        total_nll = 0.0
        total_cnt = 0

        for batch in tqdm(calib_loader, desc=f"DiagGLM-Lambda step {step+1}/{n_steps}", leave=False):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            logits = model(**batch)     # (bs, nc)
            bs, nc = logits.shape

            # --- raw Jacobians wrt delta_angles ---
            J_layers = [[] for _ in range(n_layers)]
            for i in range(bs):
                for c in range(nc):
                    model.zero_grad()
                    with torch.cuda.amp.autocast(enabled=False):
                        logits_fp32 = logits.float()
                        is_last = (i == bs - 1) and (c == nc - 1)
                        logits_fp32[i, c].backward(retain_graph=(not is_last))
                    for l_idx, l in enumerate(layers):
                        g = l.delta_angles.grad.flatten().detach() if l.delta_angles.grad is not None \
                            else torch.zeros(l.delta_angles.numel(), device=device)
                        J_layers[l_idx].append(g)
                model.zero_grad()
            J_layers = [torch.stack(lgr).view(bs, nc, -1) for lgr in J_layers]  # list[(bs,nc,D_l)]

            # --- whiten per layer ---
            J_tilde_layers = []
            for l_idx in range(n_layers):
                raw_J = J_layers[l_idx].float()
                Jt_flat = whiten_jacobian(raw_J, logits.detach())          # (bs*nc, D_l)
                Jt = Jt_flat.view(bs, nc, -1).contiguous()                 # (bs, nc, D_l)
                J_tilde_layers.append(Jt)

            # --- build Sigma_f (bs,nc,nc) from diagonal posterior per layer ---
            precision = torch.exp(log_precision)                           # (n_layers,)
            Sigma_f = torch.zeros(bs, nc, nc, device=device, dtype=torch.float32)

            for l_idx in range(n_layers):
                lam = precision[l_idx]
                Hdiag = H_data_diag_layers[l_idx]                          # (D_l,)
                Sigma_theta_diag = 1.0 / (Hdiag + lam).clamp(min=1e-8)     # (D_l,)
                Jt = J_tilde_layers[l_idx]                                 # (bs,nc,D_l)
                J_scaled = Jt * torch.sqrt(Sigma_theta_diag).view(1, 1, -1)
                Sigma_f += torch.matmul(J_scaled, J_scaled.transpose(1, 2))  # (bs,nc,nc)

            # functional sampling
            L = torch.linalg.cholesky(Sigma_f + 1e-4 * torch.eye(nc, device=device).unsqueeze(0))
            z = torch.randn(n_functional_samples, bs, nc, 1, device=device)
            f_samples = logits.float().unsqueeze(0).unsqueeze(-1) + torch.matmul(L.unsqueeze(0), z)
            f_samples = f_samples.squeeze(-1)                              # (S, bs, nc)

            probs = F.softmax(f_samples, dim=-1).mean(dim=0)               # (bs, nc)
            log_probs = torch.log(probs.clamp(min=1e-10))
            nll = F.nll_loss(log_probs, labels, reduction='sum')

            total_nll += nll.item()
            total_cnt += bs

            (nll / bs).backward() 

        optimizer.step()

        if step % 5 == 0 or step == n_steps - 1:
            with torch.no_grad():
                print(f"  Step {step:3d}: NLL={total_nll / max(total_cnt,1):.4f}, "
                      f"Mean Lambda={torch.exp(log_precision).mean().item():.4f}")

    for l in layers:
        l.delta_angles.requires_grad_(False)

    return torch.exp(log_precision).detach()

def optimize_prior_precision_lowrank_glm_perlayer(
    model,
    calib_loader,
    accelerator,
    J_tilde_train_layers,          # list of (M, D_l), whitened (and already *sqrt_scale if defined)
    n_steps=50,
    lr=0.1,
    init_precision=10.0,
    n_functional_samples=30,
    cholesky_jitter=1e-4,
):
    """
    Optimize per-layer lambda for LowRank GLM using Woodbury, producing Sigma_f per sample (bs,C,C).
    """
    device = accelerator.device
    layers = [m for m in model.modules() if isinstance(m, GivensReftIntervention)]
    n_layers = len(layers)
    print(f"\n[Optimizing Per-Layer Prior Precision (LowRank GLM, batch Woodbury)]")
    print(f"  n_layers={n_layers}, n_steps={n_steps}, lr={lr}, n_func_samples={n_functional_samples}")

    # Move train J per layer to device once
    Jtr_layers = [Jt.to(device).float() for Jt in J_tilde_train_layers]  # each: (M, D_l)
    M_sizes = [J.shape[0] for J in Jtr_layers]
    assert len(set(M_sizes)) == 1, "All train Jacobians should have same first dim (M=N_train*C)."
    M = M_sizes[0]

    log_precision = torch.full(
        (n_layers,), float(np.log(init_precision)),
        device=device, dtype=torch.float32, requires_grad=True
    )
    optimizer = torch.optim.Adam([log_precision], lr=lr)

    # enable grads for Jacobian extraction
    for l in layers:
        l.delta_angles.requires_grad_(True)

    eye_M = torch.eye(M, device=device, dtype=torch.float32)

    for step in range(n_steps):
        optimizer.zero_grad()
        total_nll = 0.0
        total_cnt = 0

        for batch in tqdm(calib_loader, desc=f"LowRankGLM-Lambda step {step+1}/{n_steps}", leave=False):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            logits = model(**batch)     # (bs, nc)
            bs, nc = logits.shape

            # --- raw Jacobians wrt delta_angles ---
            J_layers = [[] for _ in range(n_layers)]
            for i in range(bs):
                for c in range(nc):
                    model.zero_grad()
                    with torch.cuda.amp.autocast(enabled=False):
                        logits_fp32 = logits.float()
                        is_last = (i == bs - 1) and (c == nc - 1)
                        logits_fp32[i, c].backward(retain_graph=(not is_last))
                    for l_idx, l in enumerate(layers):
                        g = l.delta_angles.grad.flatten().detach() if l.delta_angles.grad is not None \
                            else torch.zeros(l.delta_angles.numel(), device=device)
                        J_layers[l_idx].append(g)
                model.zero_grad()
            J_layers = [torch.stack(lgr).view(bs, nc, -1) for lgr in J_layers]  # list[(bs,nc,D_l)]

            # --- whiten per layer ---
            Jnew_layers = []
            for l_idx in range(n_layers):
                raw_J = J_layers[l_idx].float()
                Jt_flat = whiten_jacobian(raw_J, logits.detach())          # (bs*nc, D_l)
                Jt = Jt_flat.view(bs, nc, -1).contiguous()                 # (bs, nc, D_l)
                Jnew_layers.append(Jt)

            precision = torch.exp(log_precision)                           # (n_layers,)
            Sigma_f = torch.zeros(bs, nc, nc, device=device, dtype=torch.float32)

            # --- Woodbury per layer, sum Sigma_f ---
            for l_idx in range(n_layers):
                lam = precision[l_idx]
                Jtr = Jtr_layers[l_idx]                                   # (M, D_l)
                Jnew = Jnew_layers[l_idx]                                 # (bs, nc, D_l)

                # term1 = Jnew Jnew^T / lam
                term1 = torch.matmul(Jnew, Jnew.transpose(1, 2)) / lam

                # K = I + (Jtr Jtr^T)/lam  using Jtr_scaled = Jtr / sqrt(lam)
                Jtr_scaled = Jtr / torch.sqrt(lam)
                K = eye_M + torch.matmul(Jtr_scaled, Jtr_scaled.transpose(0, 1))  # (M, M)
                L_K = torch.linalg.cholesky(K + cholesky_jitter * eye_M)

                # A = Jnew @ Jtr^T   (bs, nc, M)
                A = torch.matmul(Jnew, Jtr.transpose(0, 1))

                # Solve K^{-1} A^T efficiently:
                # RHS = [A_b^T] concatenated over batch -> (M, bs*nc)
                RHS = A.transpose(1, 2).contiguous().view(M, bs * nc)

                X = torch.cholesky_solve(RHS, L_K)  # (M, bs*nc)

                # reshape X to (bs, nc, M) as (K^{-1}A^T)^T
                X_reshaped = X.transpose(0, 1).contiguous().view(bs, nc, M)

                # term2 = A @ K^{-1} @ A^T / lam^2 = bmm(A, X_reshaped^T) / lam^2
                term2 = torch.bmm(A, X_reshaped.transpose(1, 2)) / (lam ** 2)

                Sigma_f += (term1 - term2)

            # functional sampling
            L = torch.linalg.cholesky(Sigma_f + 1e-4 * torch.eye(nc, device=device).unsqueeze(0))
            z = torch.randn(n_functional_samples, bs, nc, 1, device=device)
            f_samples = logits.float().unsqueeze(0).unsqueeze(-1) + torch.matmul(L.unsqueeze(0), z)
            f_samples = f_samples.squeeze(-1)                              # (S, bs, nc)

            probs = F.softmax(f_samples, dim=-1).mean(dim=0)               # (bs, nc)
            log_probs = torch.log(probs.clamp(min=1e-10))
            nll = F.nll_loss(log_probs, labels, reduction='sum')

            total_nll += nll.item()
            total_cnt += bs

            (nll / bs).backward()

        optimizer.step()

        if step % 5 == 0 or step == n_steps - 1:
            with torch.no_grad():
                print(f"  Step {step:3d}: NLL={total_nll / max(total_cnt,1):.4f}, "
                      f"Mean Lambda={torch.exp(log_precision).mean().item():.4f}")

    for l in layers:
        l.delta_angles.requires_grad_(False)

    return torch.exp(log_precision).detach()

def main():
    args = parse_args()
    print("="*60)
    print("ReFT Laplace Revised - CORRECT Post-hoc Bayes")
    print("="*60)
    
    accelerator = Accelerator(mixed_precision="bf16")
    set_seed(42)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load Data
    raw_datasets = load_dataset("ai2_arc", args.task_name)
    for split in raw_datasets.keys():
        raw_datasets[split] = raw_datasets[split].filter(lambda x: len(x['choices']['label']) == 4)
        
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False, padding_side='left')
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
        
        result = tokenizer(input_texts, padding="max_length", max_length=300, truncation=True)
        result["labels"] = labels
        return result

    with accelerator.main_process_first():
        tokenized_datasets = raw_datasets.map(preprocess_function, batched=True, remove_columns=raw_datasets["train"].column_names)
    
    # STRATEGY CHANGE: Use Validation for Calibration, Test for Evaluation
    # This avoids "In-Sample" calibration on training data.
    train_dataset = tokenized_datasets["train"]
    calib_dataset = tokenized_datasets["validation"]
    test_dataset = tokenized_datasets["test"]
    
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_dl = DataLoader(train_dataset, shuffle=False, collate_fn=collator, batch_size=2)
    calib_dl = DataLoader(calib_dataset, shuffle=False, collate_fn=collator, batch_size=2)
    eval_dl = DataLoader(test_dataset, collate_fn=collator, batch_size=2)
    
    # 2. Load Model
    base_model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, use_cache=False)
    ckpt_path = f"{args.checkpoint_dir}/final"
    if not os.path.exists(ckpt_path):
        ckpt_path = args.checkpoint_dir
    try:
        reft_model = pyreft.ReftModel.load(ckpt_path, base_model)
    except Exception as e:
        print(f"Error loading ReFT: {e}")
        return

    reft_model = wrap_interventions_with_givens(reft_model, 4096, 4)
    model = WrappedReftModel(reft_model, tokenizer, "f3+l2")
    model = accelerator.prepare(model)
    
    # 3. Compute Whitened Jacobians
    # Apply SCALING factor N_full / N_subset
    n_full = len(train_dataset)
    n_sub = min(n_full, args.max_samples)
    h_scale = n_full / n_sub
    print(f"\n[3] Computing Whitened Jacobians (N_sub={n_sub}, Scale={h_scale:.2f})...")
    
    J_tilde_train_layers, _, _ = compute_whitened_jacobian_per_layer(model, train_dl, accelerator, max_samples=args.max_samples)
    
    # Scale J_tilde upfront!
    # H = scale * J^T J. So J_new = sqrt(scale) * J.
    sqrt_scale = np.sqrt(h_scale)
    J_tilde_train_layers = [j * sqrt_scale for j in J_tilde_train_layers]
    
    # 4. Independent Optimization (Diagonal & LowRank Separate)
    print(f"\n[4] Optimizing Prior Precisions on Validation Set...")
    
    # 4.0 Pre-compute needed matrices
    # J_train (for H_data and Woodbury) was computed in Step 3 as J_tilde_train_layers
    # It is a LIST of tensors. We flatten it.
    J_train_flat = torch.cat([j.to(accelerator.device) for j in J_tilde_train_layers], dim=1)
    
    # J_val (for Calibration/Evaluation logic in Optimization)
    print("  Calculating Validation Jacobian...")
    J_val_layers, f_mu_val, labels_val = compute_whitened_jacobian_per_layer(
        model, calib_dl, accelerator, max_samples=args.max_samples
    )
    J_val_flat = torch.cat([j.to(accelerator.device) for j in J_val_layers], dim=1)
    
    layers = [m for m in model.modules() if isinstance(m, GivensReftIntervention)]
    
    # 4.1 Diagonal NN Optimization
    print("\n  >>> Optimizing DIAGONAL NN Precision...")
    opt_prec_diag_nn = optimize_prior_precision_diagonal_nn_perlayer(
        model, calib_dl, accelerator, 
        n_steps=50, lr=0.1, n_samples=10, init_precision=10.0
    )
    prec_list_diag_nn = opt_prec_diag_nn.tolist()
    print(f"  > Diag NN Precisions: Mean={np.mean(prec_list_diag_nn):.4f}")

    # 4.2 Diagonal GLM Optimization
    print("\n  >>> Optimizing DIAGONAL GLM Precision...")
    # Using the NEW batch-functional optimizer
    prec_list_diag_glm = optimize_prior_precision_diagonal_glm_perlayer(
        model, calib_dl, accelerator, J_tilde_train_layers,
        n_steps=50, lr=0.1, n_samples=30
    )
    # The return value is a tensor (n_layers,), convert to list
    prec_list_diag_glm = prec_list_diag_glm.tolist()
    print(f"  > Diag GLM Precisions: Mean={np.mean(prec_list_diag_glm):.4f}")

    # 4.3 LowRank GLM Optimization
    print("\n  >>> Optimizing LOWRANK GLM Precision...")
    # Using the NEW batch-functional optimizer
    prec_list_lowrank_glm = optimize_prior_precision_lowrank_glm_perlayer(
        model, calib_dl, accelerator, J_tilde_train_layers,
        n_steps=50, lr=0.1, n_functional_samples=30
    )
    # The return value is a tensor (n_layers,), convert to list
    prec_list_lowrank_glm = prec_list_lowrank_glm.tolist()
    print(f"  > LowRank GLM Precisions: Mean={np.mean(prec_list_lowrank_glm):.4f}")


    # 5. Final Evaluation (Test Set: eval_dl)
    results = {}
    
    def run_eval(name, laplace_cls, eval_fn, precisions):
        print(f"\n--- Experiment: {name} ---")
        lap = laplace_cls(J_tilde_train_layers, precisions, accelerator.device)
        acc, nll, ece = eval_fn(model, lap, eval_dl, accelerator, n_samples=30)
        print(f"  > Final Result: Acc {acc:.4f}, NLL {nll:.4f}, ECE {ece:.4f}")
        return {"acc": acc, "nll": nll, "ece": ece, "prec": precisions}

    results['diag_nn'] = run_eval("Diagonal + NN", BlockDiagonalLaplace, eval_nn, prec_list_diag_nn)
    results['diag_glm'] = run_eval("Diagonal + GLM", BlockDiagonalLaplace, eval_glm, prec_list_diag_glm)
    results['lowrank_glm'] = run_eval("LowRank + GLM", BlockLowRankLaplace, eval_glm, prec_list_lowrank_glm)
    results['lowrank_nn'] = run_eval("LowRank + NN", BlockLowRankLaplace, eval_nn, prec_list_lowrank_glm) # LowRank NN uses GLM optimized precision

    with open(f"{args.output_dir}/results_revised.json", "w") as f:
        json.dump(copy.deepcopy(results), f, indent=2)
    print("\nDone. Results saved.")

if __name__ == "__main__":
    main()
