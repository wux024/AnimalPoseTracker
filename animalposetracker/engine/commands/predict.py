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


def _split_document(project: Path, split: str):
    """``(image paths, COCO document or None, dataset root)`` for one split."""
    import json

    import yaml

    dataset_path = project / "configs" / "dataset.yaml"
    data = yaml.safe_load(dataset_path.read_text(encoding="utf-8")) or {}
    split_value = data.get(split) or data.get("val") or data.get("train")
    if not split_value:
        raise FileNotFoundError(f"{dataset_path} declares no {split} images")
    root = Path(split_value).expanduser()
    if not root.is_absolute():
        root = (dataset_path.parent / root).resolve()
    data_root = Path(data.get("path") or root.parent).expanduser()
    if not data_root.is_absolute():
        data_root = (root.parent / data_root).resolve()
    # Training resolves a bare split name to <dataset>/annotations/<split>.json, so a
    # split that points at a missing file follows the same route before giving up.
    if not root.is_file():
        fallback = data_root / "annotations" / f"{split}.json"
        if fallback.is_file():
            root = fallback
    # A COCO dataset names its split by the annotation file, not by a folder, so the
    # images come from the document's own file_name entries.
    if root.suffix.lower() == ".json" and root.is_file():
        document = json.loads(root.read_text(encoding="utf-8"))
        listed = [data_root / entry["file_name"] for entry in document.get("images", [])]
        return [path for path in listed if path.exists()], document, data_root
    images = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(sorted(root.glob(pattern)))
    return images, None, data_root


def _boxes_by_image(document, data_root) -> dict:
    """Image path -> instance boxes in xyxy, taken from the split's own annotations.

    A top-down head predicts inside a box, so predicting a dataset split needs the boxes
    the annotations already carry; nothing here guesses them.
    """
    if not document:
        return {}
    names = {entry.get("id"): entry.get("file_name") for entry in document.get("images", [])}
    grouped: dict = {}
    for annotation in document.get("annotations", []):
        x, y, width, height = annotation.get("bbox") or [0, 0, 0, 0]
        grouped.setdefault(annotation.get("image_id"), []).append(
            {"bbox_xyxy": [float(x), float(y), float(x) + float(width), float(y) + float(height)]}
        )
    return {str(data_root / names[key]): value
            for key, value in grouped.items() if names.get(key)}


def _collect_images(source, project, split):
    """Every image the run should see, sorted so the COCO ids are stable."""
    from animalposetracker.sources import IMAGE_SUFFIXES, collect_sources

    if source:
        return collect_sources(source, project, None, IMAGE_SUFFIXES)
    images, _document, _root = _split_document(project, split)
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
            # Folder-aware consumers (benchmark exports) need the path, not just the name.
            "source": str(image_path),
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
    from animalposetracker.engine.runner import detect_images, detect_topdown, draw_detections
    from animalposetracker.project.model_context import load_project_runtime_model

    from animalposetracker.config.resolver import project_dir_from

    project = project_dir_from(args.config)
    resolved = resolve_scopes(project, ("common", "train", "pose2d", "metrics"))
    weights = project / "engine" / "train" / "weights" / "best.pt"
    if not weights.is_file():
        print(f"no checkpoint at {weights}; train first")
        return 1

    settings = dict(resolved.nested_for("pose2d"))
    settings["confidence"] = args.conf if args.conf is not None else settings.get("confidence", PREDICT_NMS_CONF)
    settings["iou"] = args.iou if args.iou is not None else settings.get("iou", PREDICT_NMS_IOU)

    model, config, context = load_project_runtime_model(project, str(weights), resolved)
    # Fold Conv + BatchNorm for inference, and finish the context the same way pose2d
    # does: a SimCC head decodes against its own input size and split ratio.
    model.fuse()
    context["model_nc"] = int(model.nc)
    context["kpt_shape"] = tuple(model.kpt_shape)
    head_name = context.get("head_name")
    if head_name == "SimCCHead":
        head = model.model[-1]
        context["topdown_input_size"] = tuple(map(int, head.input_size))
        context["simcc_split_ratio"] = float(head.simcc_split_ratio)
        context["preprocessing"] = dict(context.get("model_spec", {}).get("preprocessing") or {})
    if args.device:
        context["device"] = args.device
    if args.image_size:
        if head_name == "SimCCHead" and tuple(context["topdown_input_size"]) != (
            int(args.image_size), int(args.image_size)
        ):
            raise ValueError(
                "--imgsz cannot change the fixed AnimalViTPose SimCC input size; "
                "change the model configuration instead"
            )
        config.image_size = int(args.image_size)

    images = _collect_images(args.source, project, args.split or "test")
    if not images:
        print(f"no images to predict under {args.source or args.split}")
        return 1

    output_dir = project / "engine" / "predict"
    (output_dir / "images").mkdir(parents=True, exist_ok=True)

    # A top-down head (SimCC) predicts inside a box, so a dataset split feeds it the
    # boxes its annotations already carry; a one-stage head needs none of this.
    head_name = context.get("head_name")
    split_boxes: dict = {}
    if head_name == "SimCCHead" and not args.source:
        _split_images, document, data_root = _split_document(project, args.split or "test")
        split_boxes = _boxes_by_image(document, data_root)

    class_names = context.get("class_names") or ["animal"]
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
        if head_name == "SimCCHead":
            detections_per_frame = [
                detect_topdown(frame, split_boxes.get(str(path), []), model, context)
                for frame, path in zip(frames, paths)
            ]
        else:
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
