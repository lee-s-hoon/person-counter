from PIL import Image
import torch
from transformers import DetrForObjectDetection, DetrImageProcessor


class PersonDetector:
    def __init__(self, model_name: str = "facebook/detr-resnet-50", threshold: float = 0.7):
        self.model_name = model_name
        self.threshold = threshold
        self.processor = DetrImageProcessor.from_pretrained(model_name)
        self.model = DetrForObjectDetection.from_pretrained(model_name)
        self.model.eval()

    def detect(self, image_path: str) -> list[dict]:
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])
        results = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=self.threshold
        )[0]

        persons = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            label_name = self.model.config.id2label[label.item()]
            if label_name == "person":
                persons.append({
                    "id": len(persons) + 1,
                    "confidence": round(score.item(), 4),
                    "bbox": [round(coord, 1) for coord in box.tolist()],
                })
        return persons
