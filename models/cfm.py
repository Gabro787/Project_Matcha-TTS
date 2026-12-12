import torch
import torch.nn as nn

from models.decoder import Decoder

from models.flow_matching import (
    compute_ot_cfm,
    compute_cfm_loss,
    euler_solver
)


class ConditionalFlowMatching(nn.Module):
    """Conditional flow matching for mel-spectrogram generation."""

    def __init__(
        self,
        mel_dim=80,
        channels=(256, 256),
        time_dim=1024,
        num_heads=2,
        sigma_min=1e-4,
        head_dim=64,
        dropout=0.05,
    ):
        """Configure le U-Net utilisé pour la perte et la synthèse."""
        super().__init__()

        self.sigma_min = sigma_min

        self.decoder = Decoder(
            mel_dim=mel_dim,
            channels=channels,
            time_dim=time_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
        )

    def compute_loss(self, x1, mu, mask):
        """
        Compute the conditional flow matching training loss.

        Args:
            x1: Target mel-spectrogram (B, M, T).
            mu: Text conditioning (B, M, T).
            mask: Valid frame mask (B, 1, T).

        Returns:
            loss: Scalar training loss.
        """

        B = x1.shape[0]

        # Generate initial Gaussian noise
        x0 = torch.randn_like(x1)

        # Sample a random time for each example
        t = torch.rand(
            B,
            device=x1.device,
            dtype=x1.dtype
        )

        # Compute the trajectory and target velocity
        xt, u = compute_ot_cfm(
            x0, x1, t, self.sigma_min
        )

        # Ignore padding frames
        xt = xt * mask
        u = u * mask

        # Predict the velocity
        u_pred = self.decoder(
            xt, t, mu, mask
        )

        # Compute the masked training loss
        loss = compute_cfm_loss(
            u_pred, u, mask
        )

        return loss

    def forward(self, x1, mu, mask):
        """Renvoie la perte OT-CFM sur les trames valides."""
        return self.compute_loss(x1, mu, mask)

    @torch.no_grad()
    def generate(
        self,
        mu,
        mask,
        n_steps=10,
        temperature=0.667
    ):
        """
        Generate a mel-spectrogram from Gaussian noise.

        Args:
            mu: Text conditioning (B, M, T).
            mask: Valid frame mask (B, 1, T).
            n_steps: Number of Euler integration steps.
            temperature: Initial noise scale.

        Returns:
            x: Generated mel-spectrogram (B, M, T).
        """

        if temperature < 0:
            raise ValueError(
                "temperature must be non-negative"
            )

        # Sample the initial noise
        x0 = torch.randn_like(mu) * temperature

        # Ignore padding frames
        x0 = x0 * mask

        # Solve the flow matching ODE
        x = euler_solver(
            self.decoder,
            x0,
            mu,
            mask,
            n_steps
        )

        return x
