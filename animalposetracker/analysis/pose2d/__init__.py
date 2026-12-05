"""Offline 2D prediction over the project's videos.

The command reads a native ``.pt`` checkpoint and writes one table per clip. Exported
artifacts (ONNX and friends) are not accepted here: they belong to the inference runtime,
which is built to run without torch.
"""
