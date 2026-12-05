"""``animalpose-cli predict``: run a trained model over images and write COCO results.

This is the "does the model see what I think it sees" command: hand it images, get back the
drawings and a COCO document. It never touches the project's videos; pose2d owns those.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="animalpose-cli predict",
        description=(
            "Predict keypoints on images and write a COCO document plus one drawing per "
            "image. The project supplies the model, the class names and the skeleton."
        ),
    )
    parser.add_argument("--config", default="project.yaml",
                        help="project directory or its project.yaml")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source", help="image file, directory or glob")
    source_group.add_argument("--split", choices=("train", "val", "test"),
                              help="read one dataset split instead of loose images")
    parser.add_argument("--conf", type=float, help="score threshold (default: the project's)")
    parser.add_argument("--iou", type=float, help="NMS IoU threshold (default: the project's)")
    parser.add_argument("--device", help="inference device (default: the project's)")
    parser.add_argument("--image-size", type=int, help="square input size (default: the project's)")
    parser.add_argument("--batch", type=int, default=8,
                        help="images per forward pass (default 8; 1 disables batching)")
    return parser


def _collect_images(source, project, split):
    """Every image the run should see, sorted so the COCO ids are stable."""
    from animalposetracker.sources import IMAGE_SUFFIXES, collect_sources

    if source:
        return collect_sources(source, project, None, IMAGE_SUFFIXES)
    # Fall back to the dataset's split directory, mirroring the training layout.
    import yaml

    dataset_path = project / "configs" / "dataset.yaml"
    data = yaml.safe_load(dataset_path.read_text(encoding="utf-8")) or {}
    split_value = data.get(split) or data.get("val") or data.get("train")
    if not split_value:
        raise FileNotFoundError(f"{dataset_path} declares no {split} images")
    root = Path(split_value).expanduser()
    if not root.is_absolute():
        root = (dataset_path.parent / root).resolve()
    images = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(sorted(root.glob(pattern)))
    return images


def _to_coco(images, drawings, class_names, keypoint_names, conf):
    """A COCO keypoints document in the standard shape."""
    categories = [{
        "id": 1,
        "name": class_names[0] if class_names else "animal",
        "keypoints": list(keypoint_names or []),
        "skeleton": [],
    }]
    coco = {"images": [], "annotations": [], "categories": categories}
    annotation_id = 1
    for image_id, (image_path, detections) in enumerate(zip(images, drawings), start=1):
        import cv2

        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
        coco["images"].append({
            "id": image_id,
            "file_name": Path(image_path).name,
            "width": int(width),
            "height": int(height),
        })
        boxes, scores, classes, keypoints = detections
        for box, score, class_id, points in zip(boxes, scores, classes, keypoints):
            x1, y1, x2, y2 = [float(value) for value in list(box)]
            flat = []
            visible = 0
            for point in list(points):
                x, y = float(point[0]), float(point[1])
                confidence = float(point[2]) if len(point) > 2 else 1.0
                flag = 2 if confidence >= conf else 1
                visible += 1 if flag == 2 else 0
                flat.extend([x, y, flag])
            coco["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": int(class_id) + 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
                "score": float(score),
                "keypoints": flat,
                "num_keypoints": visible,
            })
            annotation_id += 1
    return coco


def run(argv=None) -> int:
    import cv2

    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    from animalposetracker.postprocessing.nms_params import PREDICT_NMS_CONF, PREDICT_NMS_IOU
    from animalposetracker.config.resolver import resolve_scopes
    from animalposetracker.engine.runner import detect_images, draw_detections
    from animalposetracker.project.model_context import load_project_runtime_model

    from animalposetracker.config.resolver import project_dir_from

    project = project_dir_from(args.config)
    resolved = resolve_scopes(project, ("common", "train", "pose2d", "metrics"))
    weights = project / "build" / "train" / "weights" / "best.pt"
    if not weights.is_file():
        print(f"no checkpoint at {weights}; train first")
        return 1

    settings = dict(resolved.nested_for("pose2d"))
    settings["confidence"] = args.conf if args.conf is not None else settings.get("confidence", PREDICT_NMS_CONF)
    settings["iou"] = args.iou if args.iou is not None else settings.get("iou", PREDICT_NMS_IOU)

    model, config, context = load_project_runtime_model(project, str(weights), resolved)
    if args.device:
        context["device"] = args.device
    if args.image_size:
        config.image_size = int(args.image_size)

    images = _collect_images(args.source, project, args.split or "test")
    if not images:
        print(f"no images to predict under {args.source or args.split}")
        return 1

    output_dir = project / "build" / "predict"
    (output_dir / "images").mkdir(parents=True, exist_ok=True)

    class_names = context["class_names"]
    skeleton = context.get("skeleton") or []
    drawings = []
    batch_size = max(1, int(args.batch or 8))
    done = 0
    for start in range(0, len(images), batch_size):
        frames, paths = [], []
        for image_path in images[start:start + batch_size]:
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"skip unreadable {image_path}")
                continue
            frames.append(image)
            paths.append(image_path)
        if not frames:
            continue
        # Letterboxing gives every frame the same canvas, so the chunk stacks into one
        # forward pass; each frame keeps its own scale and padding for the way back.
        detections_per_frame = detect_images(frames, model, config, context, settings)
        for image_path, image, detections in zip(paths, frames, detections_per_frame):
            done += 1
            rendered = draw_detections(
                image, detections, class_names, skeleton,
                show_boxes=True, show_labels=True, show_confidence=True,
                show_keypoints=True, show_skeletons=True,
                confidence_threshold=settings["confidence"],
                point_radius=4, line_width=2,
            )
            cv2.imwrite(str(output_dir / "images" / f"{Path(image_path).stem}.jpg"), rendered)
            drawings.append((image_path, detections))
            print(f"[{done}/{len(images)}] {Path(image_path).name}: {len(list(detections[0]))} instances")

    keypoint_names = context.get("keypoint_names") or []
    coco = _to_coco([path for path, _ in drawings], [detections for _, detections in drawings],
                    class_names, keypoint_names, settings["confidence"])
    coco_path = output_dir / "coco.json"
    coco_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {coco_path} ({len(coco['images'])} images, {len(coco['annotations'])} annotations)")
    print(f"wrote {output_dir / 'images'} ({len(drawings)} drawings)")
    return 0


__all__ = ["run"]
