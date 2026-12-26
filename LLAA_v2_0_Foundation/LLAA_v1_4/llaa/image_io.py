import numpy as np
import cv2
import pydicom
from PIL import Image


def load_image(path):
    if path.lower().endswith((".dcm", ".dicom")):
        ds = pydicom.dcmread(path)
        a = ds.pixel_array.astype(np.float32)
        a = a * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
        if hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
            wc = float(np.asarray(ds.WindowCenter).flatten()[0])
            ww = float(np.asarray(ds.WindowWidth).flatten()[0])
            lo, hi = wc - ww/2, wc + ww/2
        else:
            lo, hi = np.percentile(a, [1, 99])
        a = np.clip((a-lo) / max(hi-lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
            a = 255-a
        rgb = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
        ps = getattr(ds, "PixelSpacing", None)
        # DICOM PixelSpacing order is row spacing, then column spacing.
        scale = (float(ps[0]), float(ps[1])) if ps is not None and len(ps) >= 2 else None
        return rgb, scale
    return np.asarray(Image.open(path).convert("RGB")), None
