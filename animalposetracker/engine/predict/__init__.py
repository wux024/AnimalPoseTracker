"""Image-level prediction: decoding, drawing, and the ``predict`` command.

``predict.detection`` owns the step from a BGR image to keypoints in source pixels;
``predict.cli`` walks a source and writes COCO. ``pose2d`` imports the former and builds
its video pipeline on it, which keeps the dependency pointing from the pipeline to the
primitive.
"""
