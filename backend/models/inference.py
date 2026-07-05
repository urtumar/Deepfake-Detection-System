import json
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
from PIL import Image
import torch.nn.functional as F

DEPLOY_SEQ_LEN = 16
UPLOAD_SEQ_LEN = 32

from .deepfake_v3 import (
    DeepfakeDetectorV3,
    IMAGENET_MEAN,
    IMAGENET_STD,
    OPT_THRESHOLD,
    REAL_THRESHOLD,
    FAKE_THRESHOLD
)


class DeepfakeInference:

    def __init__(
        self,
        model_path,
        thresholds_path,
        device=None
    ):

        self.device = (
            device
            if device is not None
            else torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        self.model = DeepfakeDetectorV3().to(
            self.device
        )

        checkpoint = torch.load(
            model_path,
            map_location=self.device
        )

        self.model.load_state_dict(
            checkpoint,
            strict=True
        )

        self.model.eval()

        with open(
            thresholds_path,
            "r"
        ) as f:
            th = json.load(f)

        self.opt_threshold = th[
            "opt_threshold"
        ]

        self.real_threshold = th[
            "real_threshold"
        ]

        self.fake_threshold = th[
            "fake_threshold"
        ]

    # ----------------------------------------------------------

    def predict(
        self,
        video_tensor
    ):

        """
        video_tensor:
            [1,32,3,224,224]
        """

        video_tensor = video_tensor.to(
            self.device
        )

        with torch.no_grad():

            logits = self.model(
                video_tensor
            )

            prob_fake = torch.sigmoid(
                logits
            ).item()

        if prob_fake < self.real_threshold:

            label = "REAL"

        elif prob_fake > self.fake_threshold:

            label = "FAKE"

        else:

            label = "UNCERTAIN"

        confidence = abs(
            prob_fake -
            self.opt_threshold
        )

        return {
            "label": label,
            "prob_fake": round(
                prob_fake,
                4
            ),
            "confidence": round(
                confidence,
                4
            ),
            "threshold": self.opt_threshold
        }
        


class GradCAM:

    def __init__(self, model):

        self.model = model

        self.raw_model = (
            model.module
            if isinstance(model, nn.DataParallel)
            else model
        )

        # final trainable EfficientNet block
        self.target_layer = (
            self.raw_model
            .spatial_branch
            .features[8]
        )

        self.activations = None
        self.gradients = None

        self.hooks = []

        self._register_hooks()

    def _register_hooks(self):

        def forward_hook(
            module,
            inp,
            out
        ):
            self.activations = out.detach()

        def backward_hook(
            module,
            grad_in,
            grad_out
        ):
            self.gradients = grad_out[0].detach()

        self.hooks.append(
            self.target_layer.register_forward_hook(
                forward_hook
            )
        )

        self.hooks.append(
            self.target_layer.register_full_backward_hook(
                backward_hook
            )
        )

    def remove_hooks(self):

        for h in self.hooks:
            h.remove()

    def generate(
        self,
        video_tensor
    ):

        self.model.eval()

        video_tensor = (
            video_tensor
            .to(next(self.model.parameters()).device)
            .requires_grad_(True)
        )

        logits = self.model(
            video_tensor
        )

        score = logits[0]

        self.model.zero_grad()

        score.backward()

        grads = self.gradients
        acts = self.activations

        weights = grads.mean(
            dim=(2,3),
            keepdim=True
        )

        cam = (
            weights
            *
            acts
        ).sum(
            dim=1
        )

        cam = F.relu(
            cam
        )

        cam_min = cam.flatten(1).min(1).values[:,None,None]
        cam_max = cam.flatten(1).max(1).values[:,None,None]

        cam = (
            cam - cam_min
        ) / (
            cam_max - cam_min + 1e-8
        )

        return cam.cpu().numpy()
    
class SequenceGradCAM:

    def __init__(self, model):

        self.gradcam = GradCAM(model)

        self.prev_cam = None
        self.last_video = None

    def generate(
        self,
        video_tensor=None,
        smooth_alpha=0.9
    ):

        if video_tensor is not None:
            self.last_video = video_tensor

        if self.last_video is None:
            return None

        cam = self.gradcam.generate(
            self.last_video
        )

        if cam is None:
            return None

        cam = cam[0]

        if self.prev_cam is None:
            self.prev_cam = cam
        else:
            self.prev_cam = (
                smooth_alpha * self.prev_cam
                +
                (1-smooth_alpha) * cam
            )

        return self.prev_cam

    def reset(self):
        self.prev_cam = None
        self.last_video = None

    def remove_hooks(self):
        self.gradcam.remove_hooks()
        
def load_v3_model(device=None):

    if device is None:
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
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

    model.eval()

    return model

def make_decision(prob_fake):

    if prob_fake < REAL_THRESHOLD:
        return (
            "REAL",
            abs(prob_fake - OPT_THRESHOLD)
        )

    elif prob_fake > FAKE_THRESHOLD:
        return (
            "FAKE",
            abs(prob_fake - OPT_THRESHOLD)
        )

    return (
        "UNCERTAIN",
        abs(prob_fake - OPT_THRESHOLD)
    )
    
def predict(
    model,
    video_tensor,
    device
):

    model.eval()

    video_tensor = video_tensor.to(device)

    with torch.no_grad():

        logits = model(
            video_tensor
        )

        prob_fake = torch.sigmoid(
            logits
        ).item()

    label, conf = make_decision(
        prob_fake
    )

    return {
        "label": label,
        "probability": prob_fake,
        "confidence": conf
    }
    


preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])



def bgr_frame_to_tensor(frame_bgr):

    rgb = cv2.cvtColor(
        frame_bgr,
        cv2.COLOR_BGR2RGB
    )

    rgb = cv2.resize(
        rgb,
        (224,224)
    )

    img = Image.fromarray(
        rgb
    )

    return preprocess(
        img
    )
    
def get_per_frame_scores(
    model,
    video_tensor,
    window=DEPLOY_SEQ_LEN
):
    """
    Computes per-frame fake scores using
    sliding-window inference.

    Input:
        video_tensor:
            (1,T,3,224,224)

    Output:
        List[T]
    """

    model.eval()

    T = video_tensor.size(1)

    scores = []

    with torch.no_grad():

        for i in range(T):

            start = max(
                0,
                i + 1 - window
            )

            clip = video_tensor[
                :,
                start:i+1
            ]

            # pad beginning
            if clip.size(1) < window:

                pad = clip[:,0:1].repeat(
                    1,
                    window - clip.size(1),
                    1,
                    1,
                    1
                )

                clip = torch.cat(
                    [pad, clip],
                    dim=1
                )

            logits = model(
                clip
            )

            prob = torch.sigmoid(
                logits
            ).item()

            scores.append(prob)

    return scores