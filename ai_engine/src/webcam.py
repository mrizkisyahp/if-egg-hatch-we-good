from ultralytics import YOLO

model = YOLO("runs/detect/egg_fertility/weights/best.pt")

model.predict(
    source=0,
    show=True,
    conf=0.25
)