from ultralytics import YOLO

def main():
    model = YOLO('yolov5s.pt')  # Предобученная модель YOLOv5
    video_file = "example_video.mp4"  # Замените на своё видео
    results = model.predict(video_file, show=True)  # Показывает видео с детекцией

if __name__ == "__main__":
    main()