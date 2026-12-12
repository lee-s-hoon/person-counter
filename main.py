import argparse
from pathlib import Path

from src.detector import PersonDetector
from src.exporter import build_summary, save_summary
from src.visualizer import draw_detections


def main():
    parser = argparse.ArgumentParser(description="Detect and count persons in an image.")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--out-dir", default="outputs", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.7, help="Confidence threshold")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(args.image).stem
    out_img = str(out_dir / f"{stem}_detected.jpg")
    out_json = str(out_dir / f"{stem}_summary.json")
    out_txt = str(out_dir / f"{stem}_summary.txt")

    detector = PersonDetector(threshold=args.threshold)
    detections = detector.detect(args.image)

    draw_detections(args.image, detections, out_img)
    summary = build_summary(args.image, detections, args.threshold)
    save_summary(summary, out_json, out_txt)

    print(f"[완료] 탐지된 사람 수: {summary['total_persons']}명")
    print(f" - 결과 이미지: {out_img}")
    print(f" - JSON 요약: {out_json}")
    print(f" - TXT 요약: {out_txt}")


if __name__ == "__main__":
    main()
