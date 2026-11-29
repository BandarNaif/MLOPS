import os


MODEL_PATH  = os.getenv('MODEL_PATH',"/home/wakeb/Desktop/Personal/MLOPs Project/models/ticket_router.onnx")
MODEL_VERSION= os.getenv('MODEL_VERSION','ticket-router-1.0.0')
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "1000"))

