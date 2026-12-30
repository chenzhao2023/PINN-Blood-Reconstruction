"""Dimensionless incompressible Navier–Stokes residuals and pressure metrics."""

import torch
from torch.nn import functional as F

from dataset import SCALES


def _grad(field, coords):
    if not field.requires_grad:
        return torch.zeros_like(coords)
    grad = torch.autograd.grad(field.sum(), coords, create_graph=True, allow_unused=True)[0]
    return grad if grad is not None else torch.zeros_like(coords)


def ns_residuals(pred, coords, reynolds):
    """Return three momentum residuals and the velocity divergence."""
    velocity = pred[..., 1:]
    dp = _grad(pred[..., 0], coords)[..., 1:]
    momentum = []
    divergence = 0
    for i, component in enumerate(velocity.unbind(-1)):
        d = _grad(component, coords)
        divergence = divergence + d[..., i + 1]
        laplace = sum(_grad(d[..., j], coords)[..., j] for j in (1, 2, 3))
        advection = (velocity * d[..., 1:]).sum(-1)
        momentum.append(d[..., 0] + advection + dp[..., i] - laplace / reynolds)
    return torch.stack([*momentum, divergence], dim=-1)


def compute_pinn_loss(
    model,
    image,
    mask,
    coords_star,
    labels_star,
    *,
    lambda_pde=1.0,
    lambda_data_v=1e5,
):
    coords = coords_star.reshape(len(image), -1, 4).detach().requires_grad_(lambda_pde != 0)
    target = labels_star.reshape_as(coords)
    pred = model(image, mask, coords)
    pressure = F.mse_loss(pred[..., 0], target[..., 0])
    velocity = (pred[..., 1:] - target[..., 1:]).square().sum(-1).mean()
    data = pressure + lambda_data_v * velocity
    pde = pred.new_zeros(())
    if lambda_pde:
        residual = ns_residuals(pred, coords, SCALES.reynolds)
        pde = lambda_pde * residual.square().sum(-1).mean()
    return data + pde


class PressureMetrics:
    """Pool absolute and squared errors over points. Average R² and r over patches."""

    def __init__(self):
        self.count = 0
        self.sse = self.sae = 0.0
        self.r2 = self.r = 0.0
        self.n_r2 = self.n_r = 0

    @torch.no_grad()
    def update(self, pred, target):
        x = pred[..., 0].flatten(1).double()
        y = target[..., 0].flatten(1).double()
        diff = x - y
        err = diff.square().sum(1)
        self.count += y.numel()
        self.sse += err.sum().item()
        self.sae += diff.abs().sum().item()
        x = x - x.mean(1, keepdim=True)
        y = y - y.mean(1, keepdim=True)
        ss = y.square().sum(1)
        denom = (ss * x.square().sum(1)).sqrt()
        ok = ss > 0
        self.r2 += (1 - err[ok] / ss[ok]).sum().item()
        self.n_r2 += ok.sum().item()
        ok = denom > 0
        self.r += ((x * y).sum(1)[ok] / denom[ok]).sum().item()
        self.n_r += ok.sum().item()

    def compute(self):
        mse = self.sse / self.count
        return {
            "mse_p": mse,
            "rmse_p": mse**0.5,
            "mae_p": self.sae / self.count,
            "r2_p": self.r2 / self.n_r2 if self.n_r2 else float("nan"),
            "pearson_p": self.r / self.n_r if self.n_r else float("nan"),
        }
