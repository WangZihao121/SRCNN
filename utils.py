import torch
import numpy as np
from typing import Union
import torch.nn.functional as F

def convert_rgb_to_y(img: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    if isinstance(img, np.ndarray):
        return 16. + (64.738 * img[..., 0] + 129.057 * img[..., 1] + 25.064 * img[..., 2]) / 256.
    elif isinstance(img, torch.Tensor):
        if len(img.shape) == 4:
            img = img.squeeze(0)
        return 16. + (64.738 * img[0, ...] + 129.057 * img[1, ...] + 25.064 * img[2, ...]) / 256.
    else:
        raise TypeError(f'Unsupported image type: {type(img)}')

def convert_rgb_to_ycbcr(img: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    if isinstance(img, np.ndarray):
        y = 16. + (64.738 * img[..., 0] + 129.057 * img[..., 1] + 25.064 * img[..., 2]) / 256.
        cb = 128. + (-37.945 * img[..., 0] - 74.494 * img[..., 1] + 112.439 * img[..., 2]) / 256.
        cr = 128. + (112.439 * img[..., 0] - 94.154 * img[..., 1] - 18.285 * img[..., 2]) / 256.
        return np.stack([y, cb, cr], axis=-1)
    elif isinstance(img, torch.Tensor):
        if len(img.shape) == 4:
            img = img.squeeze(0)
        y = 16. + (64.738 * img[0, ...] + 129.057 * img[1, ...] + 25.064 * img[2, ...]) / 256.
        cb = 128. + (-37.945 * img[0, ...] - 74.494 * img[1, ...] + 112.439 * img[2, ...]) / 256.
        cr = 128. + (112.439 * img[0, ...] - 94.154 * img[1, ...] - 18.285 * img[2, ...]) / 256.
        return torch.stack([y, cb, cr], dim=0)
    else:
        raise TypeError(f'Unsupported image type: {type(img)}')

def convert_ycbcr_to_rgb(img: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    if isinstance(img, np.ndarray):
        r = 298.082 * img[..., 0] / 256. + 408.583 * img[..., 2] / 256. - 222.921
        g = 298.082 * img[..., 0] / 256. - 100.291 * img[..., 1] / 256. - 208.120 * img[..., 2] / 256. + 135.576
        b = 298.082 * img[..., 0] / 256. + 516.412 * img[..., 1] / 256. - 276.836
        return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
    elif isinstance(img, torch.Tensor):
        if len(img.shape) == 4:
            img = img.squeeze(0)
        r = 298.082 * img[0, ...] / 256. + 408.583 * img[2, ...] / 256. - 222.921
        g = 298.082 * img[0, ...] / 256. - 100.291 * img[1, ...] / 256. - 208.120 * img[2, ...] / 256. + 135.576
        b = 298.082 * img[0, ...] / 256. + 516.412 * img[1, ...] / 256. - 276.836
        return torch.clamp(torch.stack([r, g, b], dim=0), 0, 255).byte()
    else:
        raise TypeError(f'Unsupported image type: {type(img)}')

def calc_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    return 10. * torch.log10(1. / torch.mean((img1 - img2) ** 2))

def calc_ssim(img1: torch.Tensor, img2: torch.Tensor) -> float:
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = img1.unsqueeze(0)
    img2 = img2.unsqueeze(0)
    kernel = torch.ones(1, 1, 11, 11) / 121
    kernel = kernel.to(img1.device)
    
    mu1 = F.conv2d(img1, kernel, padding=5, groups=1)
    mu2 = F.conv2d(img2, kernel, padding=5, groups=1)
    
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.conv2d(img1**2, kernel, padding=5, groups=1) - mu1_sq
    sigma2_sq = F.conv2d(img2**2, kernel, padding=5, groups=1) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, kernel, padding=5, groups=1) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()

class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def preprocess_image(img: Union[np.ndarray, torch.Tensor], device: torch.device) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        img = torch.from_numpy(img).to(device)
    img = img.to(device)
    if img.dtype != torch.float32:
        img = img.float()
    if img.max() > 1.0:
        img /= 255.0
    if len(img.shape) == 3:
        img = img.unsqueeze(0)
    return img

def bicubic_downsample(img: torch.Tensor, scale_factor: float) -> torch.Tensor:
    return F.interpolate(img, scale_factor=1/scale_factor, mode='bicubic', align_corners=False)

def bicubic_upsample(img: torch.Tensor, scale_factor: float) -> torch.Tensor:
    return F.interpolate(img, scale_factor=scale_factor, mode='bicubic', align_corners=False)
