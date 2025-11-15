import os, joblib, numpy as np

class SpoofDetector:
    def __init__(self,model_dir):
        self.scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
        self.clf= joblib.load(os.path.join(model_dir, "svm_spoof.joblib"))
    def score(self, feat: np.ndarray) -> float:
        x = self.scaler.transform(feat.reshape(1,-1))
        p = self.clf.predict_proba(x)[0,1]
        return float(p)