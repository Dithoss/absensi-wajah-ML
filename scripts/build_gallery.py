import os, cv2, numpy as np, json
from src.face.detector import FaceDetector
from src.face.embedder import FaceEmbedder
from src.store.gallery import save_gallery

def build_gallery():
    root = "data/enroll"
    det = FaceDetector()
    emb = FaceEmbedder()

    ids = []
    mats = []

    for user_id in os.listdir(root):
        folder = os.path.join(root, user_id)
        if not os.path.isdir(folder):
            continue

        pics = [os.path.join(folder, f) for f in os.listdir(folder)]
        if not pics:
            continue

        for p in pics:
            img = cv2.imread(p)
            out = det.detect_and_align(img)
            if out is None:
                continue
            aligned, _ = out
            e = emb.embed(aligned)
            ids.append(user_id)
            mats.append(e)
            break

    os.makedirs("data/models", exist_ok=True)
    save_gallery(ids, np.stack(mats, 0))

if __name__ == "__main__":
    build_gallery()
    print("✅ Gallery built.")
