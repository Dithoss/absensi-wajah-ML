from sqlalchemy import Column, String, DateTime, Float, ForeignKey, Enum, func
from src.store.database import Base
import enum

class StatusEnum(enum.Enum):
    IN = "IN"
    OUT = "OUT"

class Attendance(Base):
    __tablename__ = "attendances"

    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, ForeignKey("face_users.id"))
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    status = Column(Enum(StatusEnum))
    confidence = Column(Float)
