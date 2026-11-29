from pydoc import text
import re
import onnxruntime
import onnxruntime as rt
import numpy as np


# Variables
messages = [
    "I was charged twice for the renewal",
    "The app crashes when I open the dashboard",
    "  URGENT:   my ACCOUNT is locked since yesterday  ",
]
# helper functions
def prepare(input):
    lower = [char.lower().strip() for char in input]
    non_str = [re.sub(r'[^a-zA-Z0-9]', " ", char) for char in lower]
    clean_text = [re.sub(r'\s+', ' ', char) for char in non_str]
    return np.array(clean_text,dtype=object).reshape(-1,1)

#load model
model = onnxruntime.InferenceSession("/home/wakeb/Desktop/Personal/Delivery/models/ticket_router.onnx")
cleaned_input = prepare(messages)
outputs = model.run(None, {'text': cleaned_input})








