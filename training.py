from multiprocessing import freeze_support  # Windows multiprocessing freeze support
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, img2label_paths
import yaml

PROJECT_DIR = Path(__file__).resolve().parent
GESTURES = ["Paper", "Rock", "Scissors"]
TRAIN_IMAGE_SIZE = 640


def copy_split(image_dirs, destination, class_ids):
    # Give each source directory its own folder so identical filenames can coexist.
    images = destination / "images"
    labels = destination / "labels"
    boxes = 0
    for index, image_dir in enumerate(image_dirs):
        image_dir = Path(image_dir)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Expected a YOLO image directory: {image_dir}")

        image_count = 0
        for image in image_dir.rglob("*"):
            if not image.is_file() or image.suffix[1:].lower() not in IMG_FORMATS:
                continue

            image_count += 1
            relative_path = Path(str(index)) / image.relative_to(image_dir)
            target_image = images / relative_path
            target_image.parent.mkdir(parents=True, exist_ok=True)
            copyfile(image, target_image)

            source_label = Path(img2label_paths([image])[0])
            if source_label.is_file():
                rows = []
                for line in source_label.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if not fields:
                        continue
                    try:
                        class_id = class_ids[int(fields[0])]
                    except (ValueError, KeyError) as error:
                        raise ValueError(f"Unknown YOLO class in {source_label}: {fields[0]}") from error
                    if len(fields) != 5:
                        raise ValueError(f"Expected a YOLO bounding box in {source_label}: {line}")
                    rows.append(" ".join([str(class_id), *fields[1:]]))

                boxes += len(rows)
                target_label = (labels / relative_path).with_suffix(".txt")
                target_label.parent.mkdir(parents=True, exist_ok=True)
                target_label.write_text("\n".join(rows), encoding="utf-8")

        if not image_count:
            raise ValueError(f"No images found in {image_dir}")

    return images, boxes


def prepare_datasets(project_dir, work_dir):
    # Use dataset1 if the original folder was renamed, and accept dataset2, dataset4, etc.
    folders = sorted(
        folder for folder in project_dir.glob("dataset*")
        if folder.is_dir() and folder.name.removeprefix("dataset").isdigit()
    )
    if project_dir / "dataset1" not in folders and (project_dir / "dataset").is_dir():
        folders.insert(0, project_dir / "dataset")

    gesture_ids = {gesture.lower(): index for index, gesture in enumerate(GESTURES)}
    gesture_ids["scissor"] = gesture_ids["scissors"]
    combined = {"train": [], "val": [], "test": []}

    for folder in folders:
        config_file = folder / "data.yaml"
        if not config_file.is_file():
            print(f"Skipping {folder.name}: missing data.yaml with YOLO bounding-box labels.")
            continue

        data = check_det_dataset(config_file, autodownload=False)
        try:
            class_ids = {
                index: gesture_ids[name.strip().lower()] for index, name in data["names"].items()
            }
        except KeyError as error:
            raise ValueError(f"{config_file} has an unsupported gesture: {error.args[0]}") from error

        for split, paths in combined.items():
            image_dirs = data.get(split)
            if not image_dirs:
                if split == "test":
                    continue
                raise ValueError(f"{config_file} needs a {split} image directory.")

            if isinstance(image_dirs, str):
                image_dirs = [image_dirs]
            images, boxes = copy_split(image_dirs, work_dir / folder.name / split, class_ids)
            if split == "train" and not boxes:
                print(
                    f"Using {folder.name} as a negative-only dataset."
                )
            
            paths.append(str(images))

        print(f"Using {folder.name} for training and validation.")

    print("Training datasets:", combined["train"])
    print("Validation datasets:", combined["val"])

    if not combined["train"]:
        raise FileNotFoundError("Add a YOLO dataset with data.yaml under dataset/ or dataset1/, dataset2/, etc.")
    if not combined["test"]:
        del combined["test"]

    config_file = work_dir / "data.yaml"
    config_file.write_text(yaml.safe_dump({"names": GESTURES, **combined}), encoding="utf-8")
    return config_file



def main():
    with TemporaryDirectory(prefix="rps-training-") as temp_dir:
        data_file = prepare_datasets(PROJECT_DIR, Path(temp_dir))

        # Load previously trained weights
        weights = PROJECT_DIR / "runs/detect/train/weights/best.pt"
        model = YOLO(str(weights))

        model.train(
            data=str(data_file),

            # General training parameters
            epochs=50,
            imgsz=TRAIN_IMAGE_SIZE,
            batch=8,
            patience=20,
            device=0,
            workers=4,
            amp=True,

            # Fine-tuning parameters
            optimizer="AdamW",
            lr0=0.0005,
            lrf=0.05,
            cos_lr=True,
            warmup_epochs=1.0,
            weight_decay=0.0005,
            cls=1.0,

            # Geometric augmentation
            degrees=20.0,
            translate=0.1,
            scale=0.4,
            fliplr=0.5,
            flipud=0.1,
            shear=0.0,
            perspective=0.0,

            # Colour and lighting augmentation
            hsv_h=0.015,
            hsv_s=0.4,
            hsv_v=0.4,

            # Image composition augmentation
            mosaic=0.3,
            close_mosaic=15,
            mixup=0.0,

            # Save training results
            freeze=0,
            save_period=5,
            resume=False,
            plots=True,
            project=str(PROJECT_DIR / "runs/detect"),
            name="rps_finetuned"
        )

        # Load the best checkpoint from fine-tuning
        best_weights = Path(model.trainer.save_dir) / "weights/best.pt"
        model = YOLO(str(best_weights))

        # Validate the model
        metrics = model.val(
            data=str(data_file),
            imgsz=TRAIN_IMAGE_SIZE,
            device=0
        )

        # Export the best trained model
        model.export(format="onnx")

    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    freeze_support()
    main()
