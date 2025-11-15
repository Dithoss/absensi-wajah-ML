import numpy as np

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a)+1e-8)
    b = b / (np.linalg.norm(b)+1e-8)
    return float(np.dot(a,b))

def best_match(emb, gallery_dict):
    best_id, best_s = None, -1.0
    for uid, e in gallery_dict.items():
        s = cosine_sim(emb, e)
        if s > best_s:
            best_id, best_s = uid, s
    return best_id, best_s
