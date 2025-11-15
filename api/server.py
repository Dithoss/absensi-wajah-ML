import os
import sys
import base64
import json
import uuid
import numpy as np
import cv2
import face_recognition
from fastapi import FastAPI, HTTPException, UploadFile, Form
from pydantic import BaseModel
from dotenv import load_dotenv
from sqlalchemy.orm import Session
from typing import Optional

# --- PATH SETUP ---
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(ROOT, "src"))

# --- LOCAL IMPORTS ---
from src.store.database import Base, engine, SessionLocal
from src.store.models.face_user import FaceUser
from src.store.gallery import load_gallery, save_gallery
from src.face.detector import FaceDetector
from src.face.embedder import FaceEmbedder
from src.face.matcher import best_match
from src.geo.geofence import in_geofence
from src.liveness.features import extract_liveness_features
from src.liveness.classifier import SpoofDetector

# --- INIT ---
Base.metadata.create_all(bind=engine)
app = FastAPI()
load_dotenv()

# -------------------------------------
# CONFIGURATIONS
# -------------------------------------
OFFICE_LAT = float(os.getenv("OFFICE_LAT", "-7.862171"))
OFFICE_LON = float(os.getenv("OFFICE_LON", "112.59008"))
GEOFENCE_M = float(os.getenv("GEOFENCE_M", "100"))

MATCH_THR = float(os.getenv("MATCH_THR", "0.75"))
LIVE_THR = float(os.getenv("LIVE_THR", "0.70"))

# -------------------------------------
# INIT COMPONENTS
# -------------------------------------
detector = FaceDetector()
embedder = FaceEmbedder()
try:
    spoof = SpoofDetector("data/models")
except:
    spoof = None

os.makedirs("data", exist_ok=True)
if not os.path.exists("data/gallery.npz"):
    save_gallery([], np.empty((0, 512)))

gallery_dict, _ = load_gallery()

# -------------------------------------
# MODELS
# -------------------------------------
class CreateUserReq(BaseModel):
    name: str

class EnrollReq(BaseModel):
    user_id: Optional[str] = "test_user"
    image: str
    prefix: Optional[str] = "auto"

class AttendReq(BaseModel):
    user_id: str
    image: str
    lat: float
    lon: float
    device_id: str
    ts: int

# -------------------------------------
# HELPERS
# -------------------------------------
def b64_to_bgr(b64_str):
    try:
        data = base64.b64decode(b64_str.split(",")[-1])
        img = np.frombuffer(data, np.uint8)
        return cv2.imdecode(img, cv2.IMREAD_COLOR)
    except:
        return None

# -------------------------------------
# CREATE USER
# -------------------------------------
@app.post("/create_user")
def create_user(req: CreateUserReq):
    user_id = str(uuid.uuid4())
    return {"user_id": user_id, "name": req.name}

# -------------------------------------
# ENROLL OTOMATIS (DARI WEBCAM)
# -------------------------------------
@app.post("/enroll_auto")
async def enroll_auto(user_id: str = Form(...), image: UploadFile = None):
    session = SessionLocal()

    if image:
        file_bytes = np.frombuffer(await image.read(), np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    else:
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise HTTPException(status_code=500, detail="Failed to capture from camera")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)

    if not encodings:
        raise HTTPException(status_code=400, detail="No face detected")

    embedding = encodings[0].tolist()

    new_user = FaceUser(
        id=user_id or str(uuid.uuid4()),
        name=f"User-{user_id}",
        embedding=embedding
    )

    session.add(new_user)
    session.commit()
    session.close()

    return {"detail": f"User {user_id} enrolled successfully"}

# -------------------------------------
# ENROLL VIA BASE64
# -------------------------------------
@app.post("/enroll")
def enroll_user(req: EnrollReq):
    bgr = b64_to_bgr(req.image)
    if bgr is None:
        raise HTTPException(400, "invalid base64")

    out = detector.detect_and_align(bgr)
    if out is None:
        raise HTTPException(400, "face not detected")

    aligned, _ = out
    emb = embedder.embed(aligned)

    global gallery_dict
    ids = list(gallery_dict.keys())
    mats = [gallery_dict[k] for k in ids]

    if req.user_id in gallery_dict:
        idx = ids.index(req.user_id)
        mats[idx] = emb
    else:
        ids.append(req.user_id)
        mats.append(emb)

    save_gallery(ids, np.stack(mats))
    gallery_dict, _ = load_gallery()

    return {
        "ok": True,
        "message": "User enrolled successfully",
        "user_id": req.user_id
    }

# -------------------------------------
# ATTENDANCE
# -------------------------------------
@app.post("/attend")
def attend(req: AttendReq):
    if req.user_id not in gallery_dict:
        raise HTTPException(404, "user not enrolled")

    bgr = b64_to_bgr(req.image)
    if bgr is None:
        raise HTTPException(400, "invalid base64")

    out = detector.detect_and_align(bgr)
    if out is None:
        raise HTTPException(400, "face not detected")

    aligned, _ = out

    if spoof:
        feat = extract_liveness_features(aligned)
        liveness_score = spoof.score(feat)
    else:
        liveness_score = 0.5

    emb = embedder.embed(aligned)
    uid, score = best_match(emb, gallery_dict)

    geo_ok = in_geofence(req.lat, req.lon, OFFICE_LAT, OFFICE_LON, GEOFENCE_M)

    ok = (
        uid == req.user_id and
        score >= MATCH_THR and
        liveness_score >= LIVE_THR and
        geo_ok
    )

    return {
        "ok": ok,
        "pred_user": uid,
        "match_score": float(score),
        "liveness_score": float(liveness_score),
        "geo_ok": geo_ok,
        "lat": req.lat,
        "lon": req.lon
    }

# -------------------------------------
# ROOT
# -------------------------------------
@app.get("/")
def root():
    return {"message": "Face Attendance API running"}
