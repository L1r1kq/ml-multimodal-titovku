import argparse
import os

import torch
from torchvision import models, transforms
from PIL import Image


IMAGENET_CLASSES_FILE = "imagenet_classes.txt"
RESNET50_WEIGHTS_PATH = os.path.join(
    os.path.dirname(__file__), "models", "resnet50-0676ba61.pth"
)


def ensure_imagenet_classes(path: str = IMAGENET_CLASSES_FILE) -> str:
    if os.path.exists(path):
        return path

    raise FileNotFoundError(
        "Файл с названиями классов ImageNet не найден.\n"
        f"Ожидаемый путь: {os.path.abspath(path)}\n"
        "Скачайте файл по ссылке:\n"
        "  https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt\n"
        "и сохраните его по указанному пути."
    )


def load_model():
    if not os.path.exists(RESNET50_WEIGHTS_PATH):
        raise FileNotFoundError(
            "Локальный файл весов ResNet50 не найден.\n"
            f"Ожидаемый путь: {RESNET50_WEIGHTS_PATH}\n"
            "Скачайте файл по ссылке:\n"
            "  https://download.pytorch.org/models/resnet50-0676ba61.pth\n"
            "и поместите его по указанному пути (создайте папку models, если её нет)."
        )

    model = models.resnet50(weights=None)
    state_dict = torch.load(RESNET50_WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_preprocess():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )


def classify_image(image_path: str) -> None:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Файл изображения не найден: {image_path}")

    model = load_model()
    preprocess = get_preprocess()

    img = Image.open(image_path).convert("RGB")
    img_t = preprocess(img).unsqueeze(0)

    with torch.no_grad():
        out = model(img_t)
        _, predicted = torch.max(out, 1)

    classes_path = ensure_imagenet_classes()
    with open(classes_path, encoding="utf-8") as f:
        classes = [line.strip() for line in f.readlines()]

    class_id = predicted.item()
    class_name = classes[class_id] if 0 <= class_id < len(classes) else "Unknown"

    print(f"Изображение: {image_path}")
    print(f"Предсказанный класс ID: {class_id}")
    print(f"Предсказанный класс: {class_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Классификация изображения с помощью предобученной ResNet50 (ImageNet)."
    )
    parser.add_argument(
        "image_path",
        help="Путь к файлу изображения (например, images.jpeg)",
    )

    args = parser.parse_args()
    classify_image(args.image_path)


if __name__ == "__main__":
    main()