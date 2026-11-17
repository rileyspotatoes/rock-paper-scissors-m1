from ultralytics import YOLO

# Load pretrained model
model = YOLO("yolo26n.pt")

# Train on the dataset
results = model.train(
    data="training_data/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    patience=15
)

# Run the model over the validation dataset
metrics = model.val()

# Save the trained model
model.export(format="onnx") # onnx = Open Neural Network Exchange file type

print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall: {metrics.box.mr:.4f}")
print(f"mAP50: {metrics.box.map50:.4f}")