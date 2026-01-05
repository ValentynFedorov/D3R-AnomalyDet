import torch
import torch.nn.functional as F


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute L1 loss on image gradients (Sobel filters).

    This encourages the model to preserve sharp edges (high-frequency content),
    which is critical for detecting structural anomalies like cracks and scratches.

    Args:
        pred: (B, C, H, W) predicted images
        target: (B, C, H, W) ground-truth images

    Returns:
        scalar gradient loss
    """
    device = pred.device
    dtype = pred.dtype

    # Sobel filters (X and Y)
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=dtype, device=device
    ).view(1, 1, 3, 3)

    # Repeat for all channels (depthwise convolution)
    c = pred.size(1)
    sobel_x = sobel_x.repeat(c, 1, 1, 1)
    sobel_y = sobel_y.repeat(c, 1, 1, 1)

    # Compute gradients
    pred_dx = F.conv2d(pred, sobel_x, padding=1, groups=c)
    pred_dy = F.conv2d(pred, sobel_y, padding=1, groups=c)

    target_dx = F.conv2d(target, sobel_x, padding=1, groups=c)
    target_dy = F.conv2d(target, sobel_y, padding=1, groups=c)

    # L1 loss on gradient magnitude
    loss = F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)
    return loss


def compute_gradient_magnitude(img: torch.Tensor) -> torch.Tensor:
    """Compute gradient magnitude (for visualization).

    Args:
        img: (B, C, H, W)

    Returns:
        (B, H, W) float tensor with gradient magnitude
    """
    device = img.device
    dtype = img.dtype

    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=dtype, device=device
    ).view(1, 1, 3, 3)

    c = img.size(1)
    sobel_x = sobel_x.repeat(c, 1, 1, 1)
    sobel_y = sobel_y.repeat(c, 1, 1, 1)

    dx = F.conv2d(img, sobel_x, padding=1, groups=c)
    dy = F.conv2d(img, sobel_y, padding=1, groups=c)

    mag = torch.sqrt(dx.pow(2) + dy.pow(2) + 1e-8).mean(dim=1)
    return mag
