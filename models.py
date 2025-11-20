
from sqlalchemy import Column, Integer, String, Float
from database import Base

class Telur(Base):
    __tablename__ = "telur"

    id = Column(Integer, primary_key=True, index=True)
    image_path_kanan = Column(String(255))
    image_path_kiri = Column(String(255))
    berat = Column(Float)
    grade = Column(String(10))
    confidence = Column(Float)