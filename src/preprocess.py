
import numpy as np
import re
def prepare(input):
    lower = input.lower()
    non_str = re.sub(r'[^a-zA-Z0-9]', " ", lower)
    return re.sub(r'\s+', ' ', non_str).strip()