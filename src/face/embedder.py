import numpy as np
from insightface.app import FaceAnalysis

class FaceEmbedder:
    def __init__(self):
        self.app = FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=0)

        def embed(self, aligned_bgr):
            return self.app.models["recognition"].get_feat(aligned_bgr[:, :, ::-1 ])