import os
import cv2
import numpy as np
import joblib
from skimage.feature import local_binary_pattern
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

REAL_DIR = "data/spoof/real"
FAKE_DIR = "data/spoof/fake"
MODEL_OUT = "data/models/spoof_svm.pkl"

def extract_lbp(img, P=8, R=1):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=P + 2, range=(0, P + 2))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist


def load_dataset():
    X = []
    y = []

    for f in os.listdir(REAL_DIR):
        path = os.path.join(REAL_DIR, f)
        img = cv2.imread(path)
        if img is None:
            continue
        X.append(extract_lbp(img))
        y.append(1)

    for f in os.listdir(FAKE_DIR):
        path = os.path.join(FAKE_DIR, f)
        img = cv2.imread(path)
        if img is None:
            continue
        X.append(extract_lbp(img))
        y.append(0)

    return np.array(X), np.array(y)


def train():
    print("[INFO] Loading dataset...")
    X, y = load_dataset()

    print(f"[INFO] Total samples: {len(y)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("[INFO] Training SVM classifier...")
    clf = SVC(kernel="linear", probability=True)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("[INFO] Evaluation:")
    print(classification_report(y_test, preds))

    os.makedirs("data/models", exist_ok=True)
    joblib.dump(clf, MODEL_OUT)
    print(f"[INFO] Model saved to {MODEL_OUT}")

if __name__ == "__main__":
    train()

