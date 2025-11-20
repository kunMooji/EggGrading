# create_tables.py
from database import Base, engine
from models import Telur

Base.metadata.create_all(bind=engine)

print("Tabel berhasil dibuat!")
