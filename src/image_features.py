"""Fixed image transformations and representations from the experiment protocol."""

from math import ceil
import random

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2hsv
from skimage.feature import local_binary_pattern
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import InterpolationMode, functional as tf

from src.dataset import verify_file


def canonical_image(image, settings):
    if settings["exif_transpose"] or settings["rgb_conversion"] != "Pillow RGB":
        raise ValueError("Unsupported canonical orientation or RGB conversion")
    resized = tf.resize(image.convert("RGB"), [settings["resize_shorter_edge"]],
                        interpolation=InterpolationMode(settings["interpolation"]), antialias=settings["antialias"])
    return tf.center_crop(resized, settings["center_crop"])


def setup_torch(settings):
    seeds, env = settings["random_seeds"], settings["environment"]
    random.seed(seeds["python"])
    np.random.seed(seeds["numpy"])
    torch.manual_seed(seeds["torch"])
    torch.set_num_threads(env["cpu_threads"])
    torch.set_num_interop_threads(env["torch_interop_threads"])
    torch.use_deterministic_algorithms(settings["mobilenet"]["deterministic_algorithms"])


class MobileNetFeatures:
    def __init__(self, settings, root):
        self.settings = settings
        if (settings["architecture"] != "torchvision.models.mobilenet_v3_small"
                or settings["layer"] != "features_then_avgpool_then_flatten"
                or settings["device"] != "cpu" or settings["train_encoder"] or settings["augmentation"]):
            raise ValueError("Unsupported MobileNet architecture, layer or training settings")
        weights = MobileNet_V3_Small_Weights[settings["weights"].split(".")[-1]]
        checkpoint = root / settings["weights_cache"]
        verify_file(checkpoint, settings["weights_sha256"])
        self.transform = weights.transforms()
        if (weights.url != settings["weights_url"]
                or self.transform.resize_size != [settings["weights_resize_shorter_edge"]]
                or self.transform.crop_size * 2 != settings["weights_center_crop"]
                or self.transform.mean != settings["input_mean"]
                or self.transform.std != settings["input_std"]
                or self.transform.interpolation != InterpolationMode.BILINEAR
                or not self.transform.antialias):
            raise ValueError("Published checkpoint or transform disagrees with the frozen settings")
        self.model = mobilenet_v3_small(weights=None)
        self.model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, canonical):
        batch = torch.stack([self.transform(image) for image in canonical])
        pooled = self.model.avgpool(self.model.features(batch)).flatten(1)
        if pooled.shape != (len(canonical), self.settings["dimensions"]) or pooled.dtype != torch.float32:
            raise ValueError(f"Unexpected pooled MobileNet output {pooled.shape}, {pooled.dtype}")
        return pooled.numpy()


def histogram_blocks(settings):
    return tuple(zip(("hsv_h", "hsv_s", "hsv_v", "lbp_uniform"),
                     (*settings["hsv_marginal_bins"], settings["lbp_bins"]), strict=True))


def feature_names(settings):
    return {
        "mobilenet": [f"mobilenetv3_small_pool_{i:03d}" for i in range(settings["mobilenet"]["dimensions"])],
        "handcrafted": [f"{block}_{i:02d}" for block, width in histogram_blocks(settings["handcrafted"])
                        for i in range(width)],
    }


def handcrafted_features(canonical, settings):
    if settings["color_conversion"] != "skimage.color.rgb2hsv" or settings["histogram_normalization"] != "per_histogram_l1":
        raise ValueError("Unsupported descriptor color conversion or normalization")
    hsv = rgb2hsv(np.asarray(canonical, dtype=np.uint8))
    histograms = [np.histogram(hsv[:, :, i], bins=bins, range=settings["hsv_range"])[0]
                  for i, bins in enumerate(settings["hsv_marginal_bins"])]
    gray = np.asarray(canonical.convert("L"), dtype=np.uint8)
    lbp = local_binary_pattern(gray, settings["lbp_points"], settings["lbp_radius"], method=settings["lbp_method"])
    histograms.append(np.bincount(lbp.astype(int).ravel(), minlength=settings["lbp_bins"]))
    values = np.concatenate([hist / hist.sum() for hist in histograms]).astype(np.float32)
    if values.shape != (settings["dimensions"],):
        raise ValueError(f"Unexpected handcrafted descriptor width {len(values)}")
    return values


def corruption_examples(canonical, settings):
    """Yield independent protocol conditions from a single canonical raster."""
    pixels = np.asarray(canonical, dtype=np.float32)
    for factor in settings["darkening_factors"]:
        scaled = np.clip(np.floor(pixels * factor + 0.5), 0, 255).astype(np.uint8)
        yield f"darkening_{factor:.2f}", Image.fromarray(scaled)
    for sigma, kernel in zip(settings["gaussian_sigmas_px"], settings["gaussian_kernel_sizes"], strict=True):
        radius = ceil(3 * sigma)
        if kernel != 2 * radius + 1:
            raise ValueError(f"Invalid Gaussian kernel at sigma {sigma}")
        blur = gaussian_filter(pixels, sigma=sigma, radius=radius, axes=tuple(settings["gaussian_axes"]),
                               mode=settings["gaussian_edge_mode"])
        yield f"gaussian_blur_{sigma:.1f}", Image.fromarray(np.clip(np.floor(blur + 0.5), 0, 255).astype(np.uint8))
