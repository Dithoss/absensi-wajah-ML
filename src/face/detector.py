import cv2, numpy as np
import insightface
from insightface.app import FaceAnalysis

class FaceDetector:
    def __init__(self, providers=None):
        self.app = FaceAnalysis(name="buffalo_l")  
        self.app.prepare(ctx_id=0 if providers and "CUDA" in str(providers) else -1)

    def detect_and_align(self, img_bgr):
        faces = self.app.get(img_bgr)
        if len(faces)==0:
            return None
        f = max(faces, key=lambda x: x.bbox[2]*x.bbox[3])
        aligned = insightface.utils.face_align.norm_crop(img_bgr, landmark=f.kps, image_size=112)
        return aligned, f
