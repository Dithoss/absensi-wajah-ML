import os, json, numpy as np

GALLERY_PATH = "data/models/gallery.npy"
INDEX_PATH   = "data/models/gallery_index.json"

def load_gallery():
    if not (os.path.exists(GALLERY_PATH) and os.path.exists(INDEX_PATH)):
        return {}, None
    arr = np.load(GALLERY_PATH)
    with open(INDEX_PATH,"r") as f:
        ids = json.load(f)
    return {uid: arr[i] for i,uid in enumerate(ids)}, arr

def save_gallery(id_list, emb_matrix):
    os.makedirs("data/models", exist_ok=True)
    np.save(GALLERY_PATH, emb_matrix)
    with open(INDEX_PATH, "w") as f:
        json.dump(id_list, f)
