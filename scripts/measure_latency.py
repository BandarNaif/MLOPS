from pydoc import text
import re
import onnxruntime
import onnxruntime as rt
import numpy as np
from time import perf_counter


def prepare(input):
    lower = [char.lower().strip() for char in input]
    non_str = [re.sub(r'[^a-zA-Z0-9]', " ", char) for char in lower]
    clean_text = [re.sub(r'\s+', ' ', char) for char in non_str]
    return np.array(clean_text,dtype=object).reshape(-1,1)


#load model
model = onnxruntime.InferenceSession("/home/wakeb/Desktop/Personal/Delivery/models/ticket_router.onnx")
# mesaure latency
input = np.array("I was charged twice for the renewal",dtype=object).reshape(-1,1)
latency =[]
for i in range(1000):
    start= perf_counter()
    model.run(None, {'text': input})
    end= perf_counter()
    latency.append(end - start)

print(latency)
print(f'p50:{np.percentile(latency,50)}, P95:{np.percentile(latency,95)}, P99:{np.percentile(latency,99)},MAX: {np.max(latency)}')
