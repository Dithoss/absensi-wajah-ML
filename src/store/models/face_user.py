from sqlalchemy import Column, String, JSON, DateTime, func
from src.store.database import Base 
class FaceUser(Base):
    __tablename__ = "face_users"

    id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    embedding = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())