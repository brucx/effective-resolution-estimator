from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .estimator import AnalysisResult, estimate_effective_resolution, restore_image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "analyze":
            return _analyze(args)
        if args.command == "restore":
            return _restore(args)
        if args.command == "batch":
            return _batch(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="effective-res",
        description="Estimate effective image information resolution.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="analyze one image")
    analyze.add_argument("image", type=Path)
    analyze.add_argument("--json", action="store_true", help="emit JSON output")
    analyze.add_argument(
        "--min-confidence",
        type=float,
        default=0.75,
        help="minimum confidence for likely-upscaled classification",
    )

    restore = subparsers.add_parser("restore", help="restore one image to effective size")
    restore.add_argument("image", type=Path)
    restore.add_argument("--output", "-o", type=Path)
    restore.add_argument("--dry-run", action="store_true", help="analyze without writing")
    restore.add_argument(
        "--min-confidence",
        type=float,
        default=0.9,
        help="minimum confidence required before writing restored output",
    )
    restore.add_argument("--json", action="store_true", help="emit JSON output")

    batch = subparsers.add_parser("batch", help="analyze images under a directory")
    batch.add_argument("path", type=Path)
    batch.add_argument("--output", "-o", required=True, type=Path)
    batch.add_argument("--recursive", action="store_true")
    batch.add_argument(
        "--restore-dir",
        type=Path,
        help="write restored images for results above the confidence threshold",
    )
    batch.add_argument("--dry-run", action="store_true", help="do not write restored images")
    batch.add_argument(
        "--format",
        choices=("json", "csv"),
        default=None,
        help="report format; inferred from output extension when omitted",
    )
    batch.add_argument(
        "--min-confidence",
        type=float,
        default=0.75,
        help="minimum confidence for likely-upscaled classification",
    )
    return parser


def _analyze(args: argparse.Namespace) -> int:
    result = estimate_effective_resolution(args.image, min_confidence=args.min_confidence)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(_format_human(result))
    return 0


def _restore(args: argparse.Namespace) -> int:
    if args.dry_run:
        result = estimate_effective_resolution(
            args.image, min_confidence=args.min_confidence
        )
    else:
        if args.output is None:
            raise ValueError("restore requires --output unless --dry-run is used")
        result = restore_image(
            args.image,
            args.output,
            min_confidence=args.min_confidence,
        )
    if args.json:
        data = result.to_dict()
        data["output"] = (
            str(args.output)
            if result.is_likely_upscaled and not args.dry_run and args.output
            else None
        )
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(_format_human(result))
        if args.dry_run:
            print("dry-run：未写入还原文件")
        elif result.is_likely_upscaled:
            print(f"输出文件：{args.output}")
        else:
            print("未达到最小置信度，未写入还原文件")
    return 0


def _batch(args: argparse.Namespace) -> int:
    images = list(_iter_images(args.path, recursive=args.recursive))
    results = []
    restored_outputs: dict[str, str] = {}
    for image in images:
        result = estimate_effective_resolution(image, min_confidence=args.min_confidence)
        results.append(result)
        if args.restore_dir and not args.dry_run and result.is_likely_upscaled:
            output = args.restore_dir / f"{image.stem}.effective{image.suffix}"
            restore_image(image, output, min_confidence=args.min_confidence)
            restored_outputs[str(image)] = str(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report_format = args.format or ("csv" if args.output.suffix.lower() == ".csv" else "json")

    if report_format == "csv":
        _write_csv(args.output, results, restored_outputs)
    else:
        args.output.write_text(
            json.dumps(
                [_with_output(result, restored_outputs) for result in results],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"分析 {len(results)} 张图片，报告已写入：{args.output}")
    return 0


def _iter_images(path: Path, *, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_SUFFIXES else []
    pattern = "**/*" if recursive else "*"
    return sorted(
        candidate
        for candidate in path.glob(pattern)
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES
    )


def _write_csv(
    path: Path, results: list[AnalysisResult], restored_outputs: dict[str, str]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "input",
                "physical_width",
                "physical_height",
                "effective_width",
                "effective_height",
                "is_likely_upscaled",
                "estimated_scale_factor",
                "estimated_interpolation",
                "confidence",
                "recommendation",
                "output",
                "notes",
            ],
        )
        writer.writeheader()
        for result in results:
            data = result.to_dict()
            writer.writerow(
                {
                    "input": data["input"],
                    "physical_width": data["physical_size"]["width"],
                    "physical_height": data["physical_size"]["height"],
                    "effective_width": data["estimated_effective_size"]["width"],
                    "effective_height": data["estimated_effective_size"]["height"],
                    "is_likely_upscaled": data["is_likely_upscaled"],
                    "estimated_scale_factor": data["estimated_scale_factor"],
                    "estimated_interpolation": data["estimated_interpolation"],
                    "confidence": data["confidence"],
                    "recommendation": data["recommendation"],
                    "output": restored_outputs.get(data["input"]),
                    "notes": " | ".join(data["notes"]),
                }
            )


def _with_output(
    result: AnalysisResult, restored_outputs: dict[str, str]
) -> dict[str, object]:
    data = result.to_dict()
    data["output"] = restored_outputs.get(data["input"])
    return data


def _format_human(result: AnalysisResult) -> str:
    physical = f"{result.physical_size[0]}x{result.physical_size[1]}"
    effective = (
        f"{result.estimated_effective_size[0]}x{result.estimated_effective_size[1]}"
    )
    factor = (
        f"{result.estimated_scale_factor}x" if result.estimated_scale_factor else "未检测到"
    )
    interpolation = result.estimated_interpolation or "未检测到"
    confidence = f"{result.confidence * 100:.1f}%"
    suggestion = (
        f"可还原到 {effective}" if result.is_likely_upscaled else "建议保持当前尺寸"
    )
    notes = "\n".join(f"- {note}" for note in result.notes)
    return "\n".join(
        [
            f"当前尺寸：{physical}",
            f"估计信息分辨率：{effective}",
            f"疑似放大倍率：{factor}",
            f"疑似插值方式：{interpolation}",
            f"置信度：{confidence}",
            f"建议：{suggestion}",
            "诊断原因：",
            notes,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
