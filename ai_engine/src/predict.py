from ultralytics import YOLO

model = YOLO("runs/detect/egg_fertility/weights/best.pt")

model.predict(
    source="data/images/test",
    conf=0.25,
    save=True
)