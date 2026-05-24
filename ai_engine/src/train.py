from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="data/raw/data.yaml",  
    epochs=50,
    imgsz=640,
    batch=8,
    project="runs",
    name="egg_fertility"
)

