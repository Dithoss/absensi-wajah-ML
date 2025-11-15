import base64
import cv2
import numpy as np
from api.server import enroll_auto, EnrollReq

cam = cv2.VideoCapture(0)
ret, frame = cam.read()
cam.release()

if not ret:
    raise RuntimeError("Kamera gagal menangkap gambar")

_, buf = cv2.imencode(".jpg", frame)
b64_str = base64.b64encode(buf).decode("utf-8")

req = EnrollReq(image=b64_str, prefix="test")

res = enroll_auto(req)

print(res)