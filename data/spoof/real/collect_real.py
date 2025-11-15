import cv2
import os

SAVE_DIR = "../../data/spoof/real"
os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise Exception("Camera not detected")

print("[INFO] Starting REAL dataset capture...")
print("Look at the camera. Press 'q' to stop early.")

count = 0
TARGET = 20

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("REAL Capture - Press q to stop", frame)

    # automatically save every 300 ms
    if count < TARGET:
        filename = f"{SAVE_DIR}/real_{count}.jpg"
        cv2.imwrite(filename, frame)
        count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if count >= TARGET:
        break

cap.release()
cv2.destroyAllWindows()

print(f"[DONE] Captured {count} REAL images")
