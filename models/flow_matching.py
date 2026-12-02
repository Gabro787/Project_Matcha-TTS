import torch


def compute_ot_cfm(x0, x1, t, sigma_min=1e-4):
    """
    Compute the OT-CFM trajectory and target velocity.

    Args:
        x0: Initial Gaussian noise (B, M, T).
        x1: Target mel-spectrogram (B, M, T).
        t: Flow matching time in [0, 1], shape (B,).
        sigma_min: Minimum noise standard deviation.

    Returns:
        xt: Intermediate state (B, M, T).
        u: Target velocity (B, M, T).
    """

    # Get the input dimensions
    # B: batch size, M: mel bands, T: time frames
    B, M, T = x0.shape

    # Reshape t to use the same time for all values of each sample
    t = t.reshape(B, 1, 1)

    # Compute the intermediate state between noise and target
    # A small amount of noise remains at t = 1
    xt = (1 - (1 - sigma_min) * t) * x0 + t * x1

    # Compute the target velocity by differentiating xt
    # with respect to t
    u = x1 - (1 - sigma_min) * x0

    return xt, u