from src.face.embedder import get_face_embedding
from src.store.models.face_user import FaceUser
from src.store.database import SessionLocal
import uuid, json

def enroll_user(user_id, name, image_path):
    session = SessionLocal()
    embedding = get_face_embedding(image_path)

    if embedding is None:
        raise ValueError("Face not detected")

    new_user = FaceUser(
        id=user_id or str(uuid.uuid4()),
        name=name,
        embedding=embedding.tolist()
    )

    session.add(new_user)
    session.commit()
    session.close()

    print(f"[✓] User {name} enrolled successfully.")
