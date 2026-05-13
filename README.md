# Effective Resolution Estimator

Estimate whether an image has more physical pixels than independently
recoverable visual information. The MVP implements the `InfoRes` PRD as a
Python CLI with single-image analysis, JSON reports, batch reports, and guarded
restore output.

## Install

```bash
python3 -m pip install -e .
```

## CLI

Analyze one image:

```bash
effective-res analyze image.png
effective-res analyze image.png --json
```

Restore only when the confidence threshold is met:

```bash
effective-res restore image.png --output image.effective.png --min-confidence 0.9
effective-res restore image.png --dry-run --json
```

Batch report:

```bash
effective-res batch ./images --recursive --output report.json
effective-res batch ./images --output report.csv
effective-res batch ./images --output report.json --restore-dir ./restored
```

## Output

JSON output follows the PRD shape:

```json
{
  "input": "image.png",
  "physical_size": {"width": 128, "height": 128},
  "estimated_effective_size": {"width": 32, "height": 32},
  "is_likely_upscaled": true,
  "estimated_scale_factor": 4,
  "estimated_interpolation": "nearest",
  "confidence": 0.92,
  "scores": {
    "ssim": 0.997,
    "edge_similarity": 0.984,
    "high_frequency_retention": 0.961,
    "reconstruction_score": 0.97,
    "interpolation_score": 1.0,
    "quality_score": 0.91
  },
  "recommendation": "restore_to_effective_size",
  "notes": ["4x downscale-upscale reconstruction matches the original"]
}
```

## MVP Algorithm

- Reads PNG, JPEG, and WebP through Pillow.
- Searches PRD candidate scales plus integer factors `2x/3x/4x/5x/6x/8x`.
- Scores downscale-upscale reconstruction with a NumPy SSIM implementation.
- Compares Sobel edge maps for edge preservation.
- Uses FFT high-frequency energy as a lightweight frequency feature.
- Detects integer scaling across nearest, bilinear, bicubic, and Lanczos.
- Fuses reconstruction, interpolation, edge, frequency, and quality proxy
  scores into a confidence value.

The MVP intentionally avoids heavy perceptual/IQA model dependencies. LPIPS,
MS-SSIM, BRISQUE/NIQE, AI super-resolution detection, and forensic resampling
models are left as future extensions.

## Test

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```
