import cv2


def draw_detections(image_path: str, detections: list[dict], output_path: str) -> None:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 불러올 수 없습니다: {image_path}")

    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        conf = det["confidence"]
        label = f"Person #{det['id']} ({conf:.2f})"

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            img,
            label,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
        )

    summary_banner = f"Total Persons: {len(detections)}"
    cv2.rectangle(img, (10, 10), (300, 50), (0, 0, 0), -1)
    cv2.putText(
        img,
        summary_banner,
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.imwrite(output_path, img)
