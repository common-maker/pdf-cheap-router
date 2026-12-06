"""OpenCV-based page image quality evaluator for deterministic PDF routing."""

from __future__ import annotations

import math
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field


class ImageQualityMetrics(BaseModel):
    """Deterministic image quality signals computed on a rendered PDF page."""

    blur_score: float = Field(ge=0.0, description="Laplacian variance (lower = blurrier)")
    contrast_score: float = Field(ge=0.0, description="Grayscale luminance std-dev (0-128)")
    skew_angle_deg: float = Field(ge=0.0, description="Estimated absolute skew angle in degrees")
    is_low_quality: bool = False
    quality_reasons: list[str] = Field(default_factory=list)
    backend: Literal["opencv", "fallback"] = "opencv"


def evaluate_page_image_quality(
    page: pymupdf.Page,
    dpi: int = 96,
    blur_threshold: float = 80.0,
    contrast_threshold: float = 18.0,
    skew_threshold_deg: float = 2.5,
) -> ImageQualityMetrics:
    """Measure blur, contrast, and skew on a PDF page image using OpenCV."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    width, height = pix.width, pix.height
    raw_bytes = pix.samples

    try:
        import cv2
        import numpy as np

        gray = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width))
        # Laplacian variance measures sharpness (higher = sharper, lower = blurrier)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast_score = float(gray.std())

        # Estimate absolute skew angle from dark foreground pixels via minAreaRect
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(binary > 0))
        skew_angle_deg = 0.0
        if len(coords) >= 50:
            angle = float(cv2.minAreaRect(coords)[-1])
            if angle < -45.0:
                angle = 90.0 + angle
            elif angle > 45.0:
                angle = angle - 90.0
            skew_angle_deg = abs(angle)
            # Filter 0/90 axis-aligned bounding box noise
            if skew_angle_deg > 20.0:
                skew_angle_deg = 0.0

        backend: Literal["opencv", "fallback"] = "opencv"
    except ImportError:
        # Pure-Python fallback when OpenCV is not installed
        n = max(1, len(raw_bytes))
        mean_val = sum(raw_bytes) / n
        var_val = sum((b - mean_val) ** 2 for b in raw_bytes[::4]) / max(1, n // 4)
        contrast_score = math.sqrt(var_val)
        blur_score = contrast_score * 5.0
        skew_angle_deg = 0.0
        backend = "fallback"

    reasons: list[str] = []
    if blur_score < blur_threshold:
        reasons.append("LOW_SHARPNESS_BLUR")
    if contrast_score < contrast_threshold:
        reasons.append("LOW_CONTRAST")
    if skew_angle_deg >= skew_threshold_deg:
        reasons.append("HIGH_SKEW_ANGLE")

    return ImageQualityMetrics(
        blur_score=round(blur_score, 2),
        contrast_score=round(contrast_score, 2),
        skew_angle_deg=round(skew_angle_deg, 2),
        is_low_quality=len(reasons) > 0,
        quality_reasons=reasons,
        backend=backend,
    )
