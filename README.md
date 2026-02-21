# ML Project: ПрИнж 25/26, Семестр 1, Серия 1 (с1сз1)

## Цель
Изучить возможности готовых моделей ML/AI для обработки текста, аудио, изображений и видео, а также развернуть локально LLM.

## Структура репозитория
- `text_analysis/` – анализ тональности текста (Hugging Face)
- `audio_processing/` – преобразование речи в текст (Whisper/TensorFlow)
- `image_processing/` – классификация изображений (PyTorch)
- `video_processing/` – детекция объектов на видео (YOLOv5)
- `llm_local/` – локальная генерация текста (LLaMA 2)
- `requirements.txt` – зависимости Python

## Пример запуска
```bash
pip install -r requirements.txt
python text_analysis/sentiment_analysis.py
python audio_processing/speech_to_text.py
python image_processing/image_classification.py
python video_processing/object_detection_video.py
python llm_local/llama2_inference.py
