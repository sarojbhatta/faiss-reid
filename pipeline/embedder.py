import numpy as np
import torch
import torch.nn.functional as F
import cv2


class AppearanceEmbedder:
    """
    Extracts a 512-d appearance embedding from a person crop.

    Tries torchreid (OSNet, ReID-trained) first; falls back to
    torchvision ResNet50 (ImageNet) if torchreid is not installed.
    The fallback is weaker but doesn't require extra setup.
    """

    INPUT_SIZE = (256, 128)  # H, W — standard ReID input

    def __init__(self, model_name: str = "osnet_x1_0",
                 weights: str | None = None,
                 device: str = "cpu",
                 fallback_torchvision: bool = True):
        self.device = torch.device(device)
        self._model, self._embed_dim = self._load_model(
            model_name, weights, fallback_torchvision
        )
        self._model.eval()

    def _load_model(self, model_name, weights, fallback):
        try:
            import torchreid
            model = torchreid.models.build_model(
                name=model_name,
                num_classes=1000,
                pretrained=True,
            )
            if weights:
                torchreid.utils.load_pretrained_weights(model, weights)
            model = model.to(self.device)
            print(f"torchreid {model_name} loaded.")
            return model, 512

        except ImportError:
            if not fallback:
                raise
            print("torchreid not installed — using ResNet50 fallback.")
            import torchvision.models as tv
            backbone = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2)
            # Drop classifier, keep global average pool → 2048-d
            model = torch.nn.Sequential(*list(backbone.children())[:-1])
            model = model.to(self.device)
            return model, 2048

    @torch.inference_mode()
    def embed(self, frame: np.ndarray, bbox: list[int],
              mask: np.ndarray | None = None) -> np.ndarray | None:
        """
        Crop the person from frame and return L2-normalized embedding.
        If mask (H, W) binary array is provided, the background is replaced
        with the ImageNet mean colour so the model focuses on the person,
        not the background or lighting conditions.
        Returns None if the crop is degenerate.
        """
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0 or min(crop.shape[:2]) < 10:
            return None

        if mask is not None:
            mask_crop = mask[y1:y2, x1:x2]
            if mask_crop.shape[:2] == crop.shape[:2]:
                # ImageNet mean in BGR uint8 — neutral background for pretrained models
                bg = np.array([104, 116, 124], dtype=np.uint8)
                background = np.full_like(crop, bg)
                person_mask = mask_crop[:, :, np.newaxis].astype(bool)
                crop = np.where(person_mask, crop, background)

        tensor = self._preprocess(crop)
        feat = self._model(tensor)
        feat = feat.view(feat.size(0), -1)  # flatten pool output
        feat = F.normalize(feat, p=2, dim=1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    def _preprocess(self, crop: np.ndarray) -> torch.Tensor:
        import torchvision.transforms.functional as TF
        from PIL import Image

        img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.INPUT_SIZE[1], self.INPUT_SIZE[0]))
        pil = Image.fromarray(img)
        tensor = TF.to_tensor(pil)
        tensor = TF.normalize(tensor,
                              mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        return tensor.unsqueeze(0).to(self.device)
