from fastapi import FastAPI
from src.preprocess import prepare
from src.model import TicketModel
from src.config import *

x=prepare("  URGENT:   my ACCOUNT is locked!! ")
app = FastAPI()
@app.get("/health")
def health():
    m = TicketModel(MODEL_PATH)
    y,conf= m.predict([x])
    return {f"status": f"{y}"}


