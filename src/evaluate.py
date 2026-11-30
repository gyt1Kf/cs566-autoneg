import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def find_homography(image, reference, min_inliers=15):
    orb = cv2.ORB_create(5000)
    gray_image = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    gray_reference = cv2.equalizeHist(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY))
    keys_image, desc_image = orb.detectAndCompute(gray_image, None)
    keys_reference, desc_reference = orb.detectAndCompute(gray_reference, None)
    if desc_image is None or desc_reference is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc_image, desc_reference)
    if len(matches) < min_inliers:
        return None
    source = np.float32([keys_image[m.queryIdx].pt for m in matches])
    target = np.float32([keys_reference[m.trainIdx].pt for m in matches])
    homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
    if homography is None or not np.isfinite(homography).all() or inliers.sum() < min_inliers:
        return None
    return homography


def align(image, reference, homography):
    size = (reference.shape[1], reference.shape[0])
    if homography is None:
        raise ValueError("Cannot align image without a reliable homography.")
    return cv2.warpPerspective(image, homography, size, flags=cv2.INTER_LINEAR)


def alignment_mask(image, reference, homography):
    support = align(np.ones(image.shape[:2], np.float32), reference, homography)
    return cv2.erode((support > 0.999).astype(np.uint8), np.ones((7, 7), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def scores(image, reference, valid=None):
    if valid is None:
        valid = np.ones(image.shape[:2], bool)
        valid[:3] = valid[-3:] = False
        valid[:, :3] = valid[:, -3:] = False
    if valid.shape != image.shape[:2] or not np.any(valid):
        raise ValueError("Scoring requires a nonempty valid overlap mask.")
    psnr = peak_signal_noise_ratio(reference[valid], image[valid], data_range=255)
    _, ssim_map = structural_similarity(reference, image, channel_axis=2, data_range=255, full=True)
    ssim = ssim_map[valid].mean()
    lab_image, lab_reference = rgb2lab(image), rgb2lab(reference)
    delta_e = deltaE_ciede2000(lab_reference, lab_image)[valid].mean()
    chroma = np.linalg.norm(lab_image[..., 1:] - lab_reference[..., 1:], axis=2)[valid].mean()
    return psnr, ssim, delta_e, chroma
