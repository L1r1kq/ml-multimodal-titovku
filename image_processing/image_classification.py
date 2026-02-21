import torch
from torchvision import models, transforms
from PIL import Image
from google.colab import files

# Загружаем предобученную модель ResNet50
model = models.resnet50(pretrained=True)
model.eval()

# Настройка преобразований для изображения
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Загружаем изображение через интерфейс Colab
uploaded = files.upload()  # Выберите файл, например images.jpeg
image_path = list(uploaded.keys())[0]
print("Загружено изображение:", image_path)

img = Image.open(image_path)
img_t = preprocess(img).unsqueeze(0)

# Классификация
with torch.no_grad():
    out = model(img_t)
    _, predicted = torch.max(out, 1)

# Словарь классов ImageNet
!wget -q https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt -O imagenet_classes.txt
with open("imagenet_classes.txt") as f:
    classes = [line.strip() for line in f.readlines()]

print("Предсказанный класс ID:", predicted.item())
print("Предсказанный класс:", classes[predicted.item()])