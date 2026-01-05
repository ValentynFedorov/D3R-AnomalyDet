import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    """Convolutional Autoencoder for high-fidelity reconstruction.

    Input: (B, 3, 128, 128) images in [0, 1].
    """

    def __init__(self, img_channels: int = 3, base_channels: int = 32):
        super().__init__()

        c = base_channels

        # Encoder: downsample spatially, increase channels
        self.encoder = nn.Sequential(
            # (B, 3, 128, 128) -> (B, c, 64, 64)
            nn.Conv2d(img_channels, c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),

            # (B, c, 64, 64) -> (B, 2c, 32, 32)
            nn.Conv2d(c, 2 * c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(2 * c),
            nn.ReLU(inplace=True),

            # (B, 2c, 32, 32) -> (B, 4c, 16, 16)
            nn.Conv2d(2 * c, 4 * c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(4 * c),
            nn.ReLU(inplace=True),

            # (B, 4c, 16, 16) -> (B, 8c, 8, 8)
            nn.Conv2d(4 * c, 8 * c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(8 * c),
            nn.ReLU(inplace=True),
        )

        # Decoder: upsample back to original resolution
        self.decoder = nn.Sequential(
            # (B, 8c, 8, 8) -> (B, 4c, 16, 16)
            nn.ConvTranspose2d(8 * c, 4 * c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(4 * c),
            nn.ReLU(inplace=True),

            # (B, 4c, 16, 16) -> (B, 2c, 32, 32)
            nn.ConvTranspose2d(4 * c, 2 * c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(2 * c),
            nn.ReLU(inplace=True),

            # (B, 2c, 32, 32) -> (B, c, 64, 64)
            nn.ConvTranspose2d(2 * c, c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),

            # (B, c, 64, 64) -> (B, 3, 128, 128)
            nn.ConvTranspose2d(c, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # Output in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        code = self.encoder(x)
        reconstruction = self.decoder(code)
        return reconstruction
