"""
Per-Gaussian colour utilities used by GaussianViewer.

Stateless helpers only — no torch globals, no imgui.
"""

import math

# ---------------------------------------------------------------------------
# Sphere-histogram resolution for angular-entropy computation.
# 8 azimuth × 4 elevation = 32 bins; max entropy = log(32) ≈ 3.47 nats.
# ---------------------------------------------------------------------------
N_AZ   = 8
N_EL   = 4
N_BINS = N_AZ * N_EL


def apply_colormap(values, lo=None, hi=None):
    """Map a scalar GPU tensor to RGB via matplotlib viridis.

    Parameters
    ----------
    values : torch.Tensor  (N,)
        Per-Gaussian scalar values already on the target device.
    lo, hi : float, optional
        Explicit normalisation bounds.  If omitted the tensor's own
        min / max are used (scene-relative normalisation).
        Pass lo=0, hi=math.log(N_BINS) for absolute entropy mapping.

    Returns
    -------
    torch.Tensor  (N, 3)  float32 on the same device as *values*.
    """
    import torch
    from matplotlib import colormaps
    viridis = colormaps["viridis"]

    v    = values.float()
    v_lo = v.min() if lo is None else torch.tensor(float(lo), dtype=torch.float32)
    v_hi = v.max() if hi is None else torch.tensor(float(hi), dtype=torch.float32)
    t    = ((v - v_lo) / (v_hi - v_lo).clamp(min=1e-6)).clamp(0.0, 1.0)

    rgba = viridis(t.cpu().numpy())                    # (N, 4) float64
    return torch.from_numpy(rgba[:, :3].astype("float32")).to(values.device)


def max_entropy():
    """Theoretical maximum entropy for the current sphere-bin configuration."""
    return math.log(N_BINS)
