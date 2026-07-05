# test.py

import torch
from models.deepfake_v3 import DeepfakeDetectorV3

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = DeepfakeDetectorV3().to(device)

checkpoint = torch.load(
    "models/deepfake_final_model.pth",
    map_location=device
)

model.load_state_dict(
    checkpoint,
    strict=True
)

print("SUCCESS!")