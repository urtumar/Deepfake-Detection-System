import torch
from models.inference import DeepfakeInference

infer = DeepfakeInference(
    model_path="models/deepfake_final_model.pth",
    thresholds_path="models/thresholds.json"
)

dummy = torch.randn(
    1,
    32,
    3,
    224,
    224
)

result = infer.predict(dummy)

print(result)