import json
from typing import Optional


def build_summary(image_path: str, detections: list[dict], threshold: float) -> dict:
    scores = [d["confidence"] for d in detections]
    return {
        "source_image": image_path,
        "confidence_threshold": threshold,
        "total_persons": len(detections),
        "average_confidence": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "detections": detections,
    }


def save_summary(summary: dict, json_path: str, txt_path: Optional[str] = None) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if txt_path:
        lines = [
            f"원본 이미지: {summary['source_image']}",
            f"신뢰도 임계값: {summary['confidence_threshold']}",
            f"탐지된 총 인원 수: {summary['total_persons']}명",
            f"평균 신뢰도: {summary['average_confidence']}",
            "--- 상세 내역 ---",
        ]
        for det in summary["detections"]:
            lines.append(
                f"- Person #{det['id']}: confidence={det['confidence']}, bbox={det['bbox']}"
            )
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
