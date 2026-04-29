import base64
import io
import os
import uuid
import cv2
import numpy as np
from PIL import Image
from fastapi import UploadFile, HTTPException

ACCEPTED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


async def load_image(file: UploadFile) -> tuple[Image.Image, int]:
    if file.content_type not in ACCEPTED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail={
                "code": "UNSUPPORTED_FILE_TYPE",
                "message": f"Accepted types: jpeg, png, webp. Got: {file.content_type}",
            },
        )
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail={"code": "IMAGE_DECODE_ERROR", "message": str(e)},
        )
    return image, len(contents)


def preprocess(image: Image.Image) -> tuple[Image.Image, str]:
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    if min(h, w) < 1000:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


    # Step 2: Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 3: Gentle Gaussian denoise
    # Small kernel to smooth sensor noise without blurring text strokes
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    # Step 4: Background flatten
    # MORPH_CLOSE with a 31x31 kernel fills small dark holes (letter strokes),
    # yielding an estimate of just the light background + watermarks. Dividing
    # the denoised image by that estimate pushes the watermark toward white
    # while text stays dark.
    bg_struct = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    background = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, bg_struct)
    src_f = denoised.astype(np.float32)
    bg_f = background.astype(np.float32) + 1.0
    flattened = np.clip((src_f / bg_f) * 255.0, 0, 255).astype(np.uint8)

    # Step 5: Normalize brightness and contrast
    # Stretches histogram to full 0-255 range for consistent OCR input
    normalized = cv2.normalize(flattened, None, 0, 255, cv2.NORM_MINMAX)

    # Step 6: Unsharp mask — sharpens text edges
    blurred = cv2.GaussianBlur(normalized, (0, 0), 3)
    result_rgb = cv2.addWeighted(normalized, 1.5, blurred, -0.5, 0)

    # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # gray = clahe.apply(gray)
    # gray = cv2.fastNlMeansDenoising(gray, h=10)
    # gray = _deskew(gray)
    # result_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


    result_pil = Image.fromarray(result_rgb)

    buf = io.BytesIO()
    result_pil.save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    # Save preprocessed image TODO:remove
    # UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
    # os.makedirs(UPLOAD_DIR, exist_ok=True)
    # unique_name = f"{uuid.uuid4().hex}.png"
    # preprocessed_path = os.path.join(UPLOAD_DIR, unique_name)
    # cv2.imwrite(preprocessed_path, result_rgb)

    return result_pil, b64


def _deskew(gray: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10
    )
    if lines is None:
        return gray

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 15:
            angles.append(angle)

    if not angles or abs(np.median(angles)) < 0.5:
        return gray

    angle = float(np.median(angles))
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def pil_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
