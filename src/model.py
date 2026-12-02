import numpy as np
import onnxruntime


class TicketModel:
    def __init__(self,path):
        self.path = path
        self.model = onnxruntime.InferenceSession(self.path)

    def predict(self,message: list[str]):
        x = np.array(message,dtype="object").reshape(-1,1)
        y , prob = self.model.run(None,{"text":x})
        return y,prob
