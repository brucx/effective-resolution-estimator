from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


SCALE_CANDIDATES = (1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125)
INTEGER_FACTORS = (2, 3, 4, 5, 6, 8)
INTERPOLATION_METHODS = ("nearest", "bilinear", "bicubic", "lanczos")
INTERPOLATION_CREDIBLE_THRESHOLD = 0.775

RESAMPLING = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


@dataclass(frozen=True)
class CandidateScore:
    scale: float
    size: tuple[int, int]
    ssim: float
    edge_similarity: float
    high_frequency_retention: float
    reconstruction_score: float


@dataclass(frozen=True)
class InterpolationScore:
    factor: int | None
    method: str | None
    size: tuple[int, int] | None
    ssim: float
    edge_similarity: float
    mse: float
    score: float
    margin: float


@dataclass(frozen=True)
class AnalysisResult:
    input: str
    physical_size: tuple[int, int]
    estimated_effective_size: tuple[int, int]
    is_likely_upscaled: bool
    estimated_scale_factor: int | None
    estimated_interpolation: str | None
    confidence: float
    scores: dict[str, float]
    recommendation: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": self.input,
            "physical_size": {
                "width": self.physical_size[0],
                "height": self.physical_size[1],
            },
            "estimated_effective_size": {
                "width": self.estimated_effective_size[0],
                "height": self.estimated_effective_size[1],
            },
            "is_likely_upscaled": self.is_likely_upscaled,
            "estimated_scale_factor": self.estimated_scale_factor,
            "estimated_interpolation": self.estimated_interpolation,
            "confidence": round(self.confidence, 4),
            "scores": {key: round(value, 4) for key, value in self.scores.items()},
            "recommendation": self.recommendation,
            "notes": self.notes,
        }


def estimate_effective_resolution(
    image_path: str | Path,
    *,
    min_confidence: float = 0.75,
) -> AnalysisResult:
    path = Path(image_path)
    with Image.open(path) as opened:
        image = _normalize_image(opened)

    physical_size = image.size
    original = _image_to_array(image)

    nearest = _detect_nearest_integer_upscale(original, physical_size)
    if nearest:
        candidate = CandidateScore(
            scale=nearest.size[0] / physical_size[0],
            size=nearest.size or physical_size,
            ssim=1.0,
            edge_similarity=1.0,
            high_frequency_retention=1.0,
            reconstruction_score=1.0,
        )
        confidence = _fuse_confidence(candidate, nearest, physical_size)
        is_likely_upscaled = confidence >= min_confidence
        return AnalysisResult(
            input=str(path),
            physical_size=physical_size,
            estimated_effective_size=nearest.size or physical_size,
            is_likely_upscaled=is_likely_upscaled,
            estimated_scale_factor=nearest.factor if is_likely_upscaled else None,
            estimated_interpolation="nearest" if is_likely_upscaled else None,
            confidence=confidence,
            scores={
                "ssim": 1.0,
                "edge_similarity": 1.0,
                "high_frequency_retention": 1.0,
                "reconstruction_score": 1.0,
                "interpolation_score": nearest.score,
                "quality_score": _quality_score(original),
            },
            recommendation=(
                "restore_to_effective_size" if is_likely_upscaled else "keep_original_size"
            ),
            notes=_build_notes(candidate, nearest, confidence, physical_size),
        )

    reconstruction_candidates = _score_reconstruction_candidates(image, original)
    best_reconstruction = _select_best_candidate(reconstruction_candidates)
    interpolation = _detect_interpolation(image, original)

    effective_size = best_reconstruction.size
    if interpolation.factor and interpolation.score >= INTERPOLATION_CREDIBLE_THRESHOLD:
        effective_size = interpolation.size or effective_size

    confidence = _fuse_confidence(best_reconstruction, interpolation, physical_size)
    notes = _build_notes(best_reconstruction, interpolation, confidence, physical_size)
    is_likely_upscaled = confidence >= min_confidence and effective_size != physical_size

    if not is_likely_upscaled:
        effective_size = physical_size

    return AnalysisResult(
        input=str(path),
        physical_size=physical_size,
        estimated_effective_size=effective_size,
        is_likely_upscaled=is_likely_upscaled,
        estimated_scale_factor=interpolation.factor if is_likely_upscaled else None,
        estimated_interpolation=interpolation.method if is_likely_upscaled else None,
        confidence=confidence,
        scores={
            "ssim": best_reconstruction.ssim,
            "edge_similarity": best_reconstruction.edge_similarity,
            "high_frequency_retention": best_reconstruction.high_frequency_retention,
            "reconstruction_score": best_reconstruction.reconstruction_score,
            "interpolation_score": interpolation.score,
            "quality_score": _quality_score(original),
        },
        recommendation=(
            "restore_to_effective_size" if is_likely_upscaled else "keep_original_size"
        ),
        notes=notes,
    )


def restore_image(
    image_path: str | Path,
    output_path: str | Path,
    *,
    min_confidence: float = 0.9,
) -> AnalysisResult:
    result = estimate_effective_resolution(image_path, min_confidence=min_confidence)
    if not result.is_likely_upscaled:
        return result

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as opened:
        image = _normalize_image(opened)
        method = result.estimated_interpolation or "lanczos"
        if method == "nearest":
            resampling = Image.Resampling.NEAREST
        else:
            resampling = Image.Resampling.LANCZOS
        image.resize(result.estimated_effective_size, resampling).save(output)
    return result


def _normalize_image(image: Image.Image) -> Image.Image:
    if image.mode in {"RGBA", "LA"}:
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image.convert("RGBA"))
    return image.convert("RGB")


def _image_to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image, dtype=np.float32) / 255.0


def _score_reconstruction_candidates(
    image: Image.Image, original: np.ndarray
) -> list[CandidateScore]:
    width, height = image.size
    candidates: dict[tuple[int, int], float] = {}
    for scale in SCALE_CANDIDATES:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        candidates[size] = min(width / size[0], height / size[1])

    for factor in INTEGER_FACTORS:
        if width % factor == 0 and height % factor == 0:
            candidates[(width // factor, height // factor)] = float(factor)

    scores = []
    for size, factor in sorted(candidates.items(), key=lambda item: item[0][0] * item[0][1]):
        if size == image.size:
            restored = image
        else:
            small = image.resize(size, Image.Resampling.LANCZOS)
            restored = small.resize(image.size, Image.Resampling.LANCZOS)
        restored_arr = _image_to_array(restored)
        ssim_score = _ssim(original, restored_arr)
        edge = _edge_similarity(original, restored_arr)
        frequency = _frequency_retention(original, restored_arr)
        reconstruction_score = _reconstruction_score(ssim_score, edge, frequency, factor)
        scores.append(
            CandidateScore(
                scale=size[0] / width,
                size=size,
                ssim=ssim_score,
                edge_similarity=edge,
                high_frequency_retention=frequency,
                reconstruction_score=reconstruction_score,
            )
        )
    return scores


def _select_best_candidate(candidates: list[CandidateScore]) -> CandidateScore:
    if not candidates:
        raise ValueError("no candidate sizes available")

    acceptable = [
        candidate
        for candidate in candidates
        if candidate.reconstruction_score >= 0.82
        and candidate.ssim >= 0.93
        and candidate.edge_similarity >= 0.82
    ]
    if acceptable:
        return min(acceptable, key=lambda candidate: candidate.size[0] * candidate.size[1])
    return max(candidates, key=lambda candidate: candidate.reconstruction_score)


def _detect_interpolation(image: Image.Image, original: np.ndarray) -> InterpolationScore:
    width, height = image.size
    results: list[InterpolationScore] = []

    for factor in INTEGER_FACTORS:
        if width % factor != 0 or height % factor != 0:
            continue
        small_size = (width // factor, height // factor)
        for method in INTERPOLATION_METHODS:
            down = image.resize(small_size, RESAMPLING[method])
            restored = down.resize(image.size, RESAMPLING[method])
            restored_arr = _image_to_array(restored)
            ssim_score = _ssim(original, restored_arr)
            edge = _edge_similarity(original, restored_arr)
            mse = _mse(original, restored_arr)
            block = _block_consistency(original, factor) if method == "nearest" else 0.0
            score = float(np.clip((ssim_score * 0.62) + (edge * 0.23) + (block * 0.15), 0, 1))
            results.append(
                InterpolationScore(
                    factor=factor,
                    method=method,
                    size=small_size,
                    ssim=ssim_score,
                    edge_similarity=edge,
                    mse=mse,
                    score=score,
                    margin=0.0,
                )
            )

    if not results:
        return InterpolationScore(None, None, None, 0.0, 0.0, 1.0, 0.0, 0.0)

    credible = [
        result
        for result in results
        if result.score >= INTERPOLATION_CREDIBLE_THRESHOLD
        and result.ssim >= 0.93
        and result.edge_similarity >= 0.76
    ]
    if credible:
        ranked = sorted(
            credible,
            key=lambda item: (item.factor or 0, item.score, -item.mse),
            reverse=True,
        )
    else:
        ranked = sorted(results, key=lambda item: (item.score, -item.mse), reverse=True)

    best = ranked[0]
    next_best = max((item.score for item in results if item != best), default=0.0)
    margin = max(0.0, best.score - next_best)
    return InterpolationScore(
        factor=best.factor,
        method=best.method,
        size=best.size,
        ssim=best.ssim,
        edge_similarity=best.edge_similarity,
        mse=best.mse,
        score=best.score,
        margin=margin,
    )


def _detect_nearest_integer_upscale(
    original: np.ndarray, physical_size: tuple[int, int]
) -> InterpolationScore | None:
    if float(np.std(original)) < 0.02:
        return None

    width, height = physical_size
    matches: list[tuple[int, float]] = []
    for factor in INTEGER_FACTORS:
        if width % factor != 0 or height % factor != 0:
            continue
        consistency = _block_consistency(original, factor)
        if consistency >= 0.985:
            matches.append((factor, consistency))

    if not matches:
        return None

    factor, consistency = max(matches, key=lambda item: item[0])
    return InterpolationScore(
        factor=factor,
        method="nearest",
        size=(width // factor, height // factor),
        ssim=1.0,
        edge_similarity=1.0,
        mse=0.0,
        score=float(consistency),
        margin=consistency,
    )


def _fuse_confidence(
    reconstruction: CandidateScore,
    interpolation: InterpolationScore,
    physical_size: tuple[int, int],
) -> float:
    scale_factor = (
        physical_size[0] / reconstruction.size[0]
        if reconstruction.size[0] > 0
        else 1.0
    )
    scale_bonus = float(np.clip((scale_factor - 1.0) / 3.0, 0.0, 0.08))
    confidence = (
        reconstruction.reconstruction_score * 0.35
        + interpolation.score * 0.25
        + reconstruction.edge_similarity * 0.15
        + reconstruction.high_frequency_retention * 0.15
        + _quality_proxy_from_scores(reconstruction) * 0.10
        + scale_bonus
    )
    if reconstruction.size == physical_size:
        confidence *= 0.45
    if interpolation.factor is None:
        confidence *= 0.80
    if interpolation.score < INTERPOLATION_CREDIBLE_THRESHOLD:
        confidence *= 0.65
    if interpolation.margin < 0.015 and (interpolation.factor or 1) > 1:
        confidence *= 0.95
    return float(np.clip(confidence, 0.0, 0.99))


def _build_notes(
    reconstruction: CandidateScore,
    interpolation: InterpolationScore,
    confidence: float,
    physical_size: tuple[int, int],
) -> list[str]:
    notes: list[str] = []
    factor = interpolation.factor
    if factor and interpolation.score >= INTERPOLATION_CREDIBLE_THRESHOLD:
        notes.append(
            f"{factor}x downscale-upscale reconstruction matches the original with "
            f"{interpolation.method} interpolation"
        )
    if reconstruction.size != physical_size:
        notes.append(
            f"{reconstruction.size[0]}x{reconstruction.size[1]} candidate keeps "
            f"SSIM {reconstruction.ssim:.3f} and edge similarity "
            f"{reconstruction.edge_similarity:.3f}"
        )
    if confidence >= 0.90:
        notes.append("high confidence; automatic restore is reasonable")
    elif confidence >= 0.75:
        notes.append("medium confidence; manual confirmation is recommended")
    elif confidence >= 0.60:
        notes.append("low confidence; image may contain redundant pixels")
    else:
        notes.append("confidence is too low to recommend restoration")
    return notes


def _quality_score(original: np.ndarray) -> float:
    gray = _to_gray(original)
    contrast = float(np.std(gray))
    edge_density = float(np.mean(_edge_magnitude(gray) > 0.05))
    return float(np.clip((contrast * 2.5) + (edge_density * 0.7), 0.0, 1.0))


def _quality_proxy_from_scores(candidate: CandidateScore) -> float:
    smoothness_hint = 1.0 - abs(candidate.edge_similarity - candidate.ssim)
    return float(np.clip(smoothness_hint, 0.0, 1.0))


def _reconstruction_score(ssim_score: float, edge: float, frequency: float, factor: float) -> float:
    penalty = 0.0 if factor <= 1.0 else min(0.08, (factor - 1.0) * 0.01)
    return float(np.clip((ssim_score * 0.58) + (edge * 0.27) + (frequency * 0.15) - penalty, 0, 1))


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    a, b = _metric_arrays(a, b)
    values = [_channel_ssim(a[..., channel], b[..., channel]) for channel in range(a.shape[-1])]
    return float(np.clip(np.mean(values), 0.0, 1.0))


def _channel_ssim(x: np.ndarray, y: np.ndarray) -> float:
    c1 = 0.01**2
    c2 = 0.03**2
    ux = float(np.mean(x))
    uy = float(np.mean(y))
    vx = float(np.var(x))
    vy = float(np.var(y))
    cov = float(np.mean((x - ux) * (y - uy)))
    numerator = (2 * ux * uy + c1) * (2 * cov + c2)
    denominator = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    if denominator <= 0:
        return 1.0
    return numerator / denominator


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    a, b = _metric_arrays(a, b)
    return float(np.mean((a - b) ** 2))


def _edge_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = _metric_arrays(a, b)
    edge_a = _edge_magnitude(_to_gray(a))
    edge_b = _edge_magnitude(_to_gray(b))
    diff = float(np.mean(np.abs(edge_a - edge_b)))
    denom = float(np.mean(edge_a) + np.mean(edge_b) + 1e-8)
    return float(np.clip(1.0 - (diff / denom), 0.0, 1.0))


def _frequency_retention(a: np.ndarray, b: np.ndarray) -> float:
    a, b = _metric_arrays(a, b, max_size=384)
    high_a = _high_frequency_energy(_to_gray(a))
    high_b = _high_frequency_energy(_to_gray(b))
    if high_a <= 1e-8 and high_b <= 1e-8:
        return 1.0
    return float(np.clip(1.0 - abs(high_a - high_b) / (high_a + 1e-8), 0.0, 1.0))


def _high_frequency_energy(gray: np.ndarray) -> float:
    fft = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.abs(fft)
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    cutoff = min(h, w) * 0.25
    mask = radius >= cutoff
    return float(np.mean(magnitude[mask])) if np.any(mask) else 0.0


def _to_gray(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return array
    return (array[..., 0] * 0.2126) + (array[..., 1] * 0.7152) + (array[..., 2] * 0.0722)


def _edge_magnitude(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="edge")
    gx = (
        -padded[:-2, :-2]
        + padded[:-2, 2:]
        - 2 * padded[1:-1, :-2]
        + 2 * padded[1:-1, 2:]
        - padded[2:, :-2]
        + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2]
        - 2 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
        + padded[2:, :-2]
        + 2 * padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    return np.sqrt(gx * gx + gy * gy) / 4.0


def _block_consistency(original: np.ndarray, factor: int) -> float:
    h, w = original.shape[:2]
    usable_h = h - (h % factor)
    usable_w = w - (w % factor)
    if usable_h == 0 or usable_w == 0:
        return 0.0
    blocks = original[:usable_h, :usable_w].reshape(
        usable_h // factor, factor, usable_w // factor, factor, original.shape[-1]
    )
    block_std = np.std(blocks, axis=(1, 3))
    mean_std = float(np.mean(block_std))
    return float(np.clip(1.0 - (mean_std * 28.0), 0.0, 1.0))


def _metric_arrays(
    a: np.ndarray, b: np.ndarray, *, max_size: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    h, w = a.shape[:2]
    stride = max(1, int(np.ceil(max(h, w) / max_size)))
    if stride == 1:
        return a, b
    return a[::stride, ::stride], b[::stride, ::stride]
