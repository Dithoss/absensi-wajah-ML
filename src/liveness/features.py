import cv2
import numpy as np
from skimage.feature import local_binary_pattern
def fft_energy(img_gray):
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    h,w = mag.shape
    cy,cx = h//2, w//2
    r = min(cy, cx)
    inner = mag[cy- r//3:cy+ r//3, cx- r//3:cx+ r//3].sum()
    outer = mag.sum() - inner
    ratio = outer / (inner + 1e-6)
    return [ratio]

def lbp_hist(img_gray, P=8, R=1):
    lbp = local_binary_pattern(img_gray, P, R, method="uniform")
    hist, _  = np.histogram(lbp, bins=np.arange(0 , P+3), range=(0, P+2), density=True)
    return hist.tolist()

def extract_liveness_features(face_bgr):
    g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (160,160))
    f1 = fft_energy(g)
    f2 = lbp_hist(g, 8, 1)
    return np.array(f1 + f2, dtype=np.float32)