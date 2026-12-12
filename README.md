# Person Counter

이미지에서 person 객체만 탐지해 총 인원수를 세고, 바운딩 박스가 그려진 결과 이미지와 탐지 요약(JSON/TXT)을 저장하는 오픈소스 CLI 도구입니다.

## 데모 예시
- 원본 이미지: samples/sample.jpg
- 결과 이미지 예시: outputs/sample_detected.jpg

## 사용한 패키지 및 버전
자세한 패키지 버전은 requirements.txt에서 확인할 수 있습니다.
- transformers
- torch / torchvision
- timm
- opencv-python
- Pillow

## 설치 및 실행 방법
1. 가상환경 생성 및 패키지 설치:
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt

2. 실행:
   python main.py --image samples/sample.jpg --threshold 0.7

## 참고 자료
- HuggingFace facebook/detr-resnet-50 모델 카드 및 Transformers 문서
- OpenCV Python 공식 문서
