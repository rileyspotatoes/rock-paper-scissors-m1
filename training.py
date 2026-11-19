from ultralytics import YOLO
from multiprocessing import freeze_support  # Windows multiprocessing freeze support

def main():

    # Load pretrained model
    model = YOLO("yolo26n.pt")

    # Train on the dataset
    results = model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        patience=15,
        device=0,           # forces YOLO to train on Nvidia 4060 GPU
        workers=4           # Uses 4 data loading workers instead of default 8
    )

    # Run the model over the validation dataset
    metrics = model.val(device=0)

    # Save the trained model
    model.export(format="onnx") # onnx = Open Neural Network Exchange file type

    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")


if __name__ == "__main__":
    freeze_support()
    main()