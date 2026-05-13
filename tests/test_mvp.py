import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from effective_res import estimate_effective_resolution, restore_image


class EffectiveResolutionMvpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(7)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_nearest_integer_factors_are_detected(self) -> None:
        for factor in (2, 3, 4, 5, 6, 8):
            with self.subTest(factor=factor):
                image = self._upscaled_random_image(factor, Image.Resampling.NEAREST)
                result = estimate_effective_resolution(image)
                self.assertTrue(result.is_likely_upscaled)
                self.assertEqual(result.estimated_scale_factor, factor)
                self.assertEqual(result.estimated_interpolation, "nearest")
                self.assertEqual(result.estimated_effective_size, (24, 24))

    def test_bilinear_and_bicubic_integer_factors_are_detected(self) -> None:
        for factor in (2, 3, 4, 5, 6, 8):
            for resampling in (Image.Resampling.BILINEAR, Image.Resampling.BICUBIC):
                with self.subTest(factor=factor, resampling=resampling):
                    image = self._upscaled_random_image(factor, resampling)
                    result = estimate_effective_resolution(image)
                    self.assertTrue(result.is_likely_upscaled)
                    self.assertEqual(result.estimated_scale_factor, factor)
                    self.assertEqual(result.estimated_effective_size, (24, 24))
                    self.assertGreaterEqual(result.confidence, 0.75)

    def test_noisy_natural_image_is_not_restored_by_default(self) -> None:
        image = self._natural_like_image()
        result = estimate_effective_resolution(image)
        self.assertFalse(result.is_likely_upscaled)
        self.assertEqual(result.estimated_effective_size, (128, 128))
        self.assertEqual(result.recommendation, "keep_original_size")

    def test_restore_writes_effective_size_when_confident(self) -> None:
        image = self._upscaled_random_image(4, Image.Resampling.NEAREST)
        output = self.root / "restored.png"
        result = restore_image(image, output, min_confidence=0.9)
        self.assertTrue(result.is_likely_upscaled)
        self.assertTrue(output.exists())
        with Image.open(output) as restored:
            self.assertEqual(restored.size, (24, 24))

    def test_cli_json_report_shape(self) -> None:
        image = self._upscaled_random_image(4, Image.Resampling.NEAREST)
        completed = self._run_cli("analyze", str(image), "--json")
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["physical_size"], {"width": 96, "height": 96})
        self.assertEqual(
            payload["estimated_effective_size"], {"width": 24, "height": 24}
        )
        self.assertTrue(payload["is_likely_upscaled"])
        self.assertEqual(payload["estimated_scale_factor"], 4)
        self.assertIn("scores", payload)
        self.assertIn("notes", payload)

    def test_batch_writes_json_and_csv_reports(self) -> None:
        self._upscaled_random_image(2, Image.Resampling.NEAREST, name="a.png")
        self._natural_like_image(name="b.png")

        json_report = self.root / "report.json"
        csv_report = self.root / "report.csv"
        restore_dir = self.root / "restored"
        self._run_cli("batch", str(self.root), "--output", str(json_report))
        self._run_cli(
            "batch",
            str(self.root),
            "--output",
            str(csv_report),
            "--restore-dir",
            str(restore_dir),
        )

        json_payload = json.loads(json_report.read_text(encoding="utf-8"))
        self.assertEqual(len(json_payload), 2)
        csv_text = csv_report.read_text(encoding="utf-8")
        self.assertTrue((restore_dir / "a.effective.png").exists())
        self.assertFalse((restore_dir / "b.effective.png").exists())
        self.assertIn("estimated_scale_factor", csv_text)
        self.assertIn("output", csv_text)
        self.assertIn("a.png", csv_text)

    def test_restore_dry_run_does_not_require_output(self) -> None:
        image = self._upscaled_random_image(4, Image.Resampling.NEAREST)
        completed = self._run_cli("restore", str(image), "--dry-run", "--json")
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["is_likely_upscaled"])
        self.assertIsNone(payload["output"])

    def _upscaled_random_image(
        self,
        factor: int,
        resampling: Image.Resampling,
        *,
        name: str | None = None,
    ) -> Path:
        base = self.rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)
        image = Image.fromarray(base, "RGB")
        path = self.root / (name or f"upscaled-{factor}-{resampling}.png")
        image.resize((24 * factor, 24 * factor), resampling).save(path)
        return path

    def _natural_like_image(self, *, name: str = "natural.png") -> Path:
        x = np.linspace(0, 1, 128)
        y = np.linspace(0, 1, 128)
        xx, yy = np.meshgrid(x, y)
        image = np.stack([xx, yy, (np.sin(xx * 20) + 1) / 2], axis=-1)
        image += self.rng.normal(0, 0.08, image.shape)
        image = np.clip(image * 255, 0, 255).astype("uint8")
        path = self.root / name
        Image.fromarray(image, "RGB").save(path)
        return path

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path.cwd() / "src")
        return subprocess.run(
            [sys.executable, "-m", "effective_res.cli", *args],
            cwd=Path.cwd(),
            env=env,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


if __name__ == "__main__":
    unittest.main()
