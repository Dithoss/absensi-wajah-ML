import os, json, time

LOG_PATH = "data/attendance_logs.json"

def write_attendance(user_id, ts, device_id, lat, lon, ok, match_score, liveness_score, geo_ok):
    os.makedirs("data", exist_ok=True)

    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r") as f:
            logs = json.load(f)
    else:
        logs = []

    logs.append({
        "user_id": user_id,
        "timestamp": ts,
        "device_id": device_id,
        "lat": lat,
        "lon": lon,
        "ok": ok,
        "match_score": match_score,
        "liveness_score": liveness_score,
        "geo_ok": geo_ok,
        "created_at": int(time.time())
    })

    with open(LOG_PATH, "w") as f:
        json.dump(logs, f, indent=2)
