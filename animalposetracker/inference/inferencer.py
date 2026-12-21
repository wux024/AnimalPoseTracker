"""The inference facade: configuration, preprocessing, and one call into a backend.

Every deployment runtime lives in its own module under ``backends/`` and answers the same
two calls (``load`` and ``infer``). This class keeps what is common to all of them -- the
config surface, the device/bits bookkeeping, the preprocess contract, the output-name
resolution -- and owns the state a backend fills in, so the GUI, the stream pipeline and
the CLI keep talking to one object no matter which runtime is behind it.
"""

from typing import Dict, Optional, Sequence, Union
import numpy as np
import yaml
from pathlib import Path

from animalposetracker.inference.backends import backend_for
from animalposetracker.postprocessing.nms_params import DEPLOY_NMS_CONF, DEPLOY_NMS_IOU


class InferenceEngine:
    def __init__(self,
                 config: Union[str, Path, Dict] = None,
                 weights_path: Union[str, Path] = None,
                 input_width: int = 640,
                 input_height: int = 640,
                 engine: str = 'ONNX',
                 device: str = 'Intel CPU',
                 model_bits: str = 'FP32',
                 conf: float = DEPLOY_NMS_CONF,
                 iou: float = DEPLOY_NMS_IOU,
                 background: bool = 'Original',
                 show_classes: bool = False,
                 show_keypoints: bool = True,
                 show_skeletons: bool = False,
                 show_bbox: bool = False,
                 radius: int = 5,
                 skeleton_line_width: int = 2,
                 bbox_line_width: int = 2,
                 show_fps: bool = True,
                 show_preprocess_time: bool = True,
                 show_inference_time: bool = True,
                 show_postprocess_time: bool = True,
                 font_scale: float = 1.0,
                 output_names: Optional[Sequence[str]] = None,
                 input_size_explicit: Optional[bool] = None,
                 ):
        self.model = None
        self._weights_path = weights_path
        self._engine = engine
        self._device = device
        self._model_bits = model_bits
        self._coreml = False
        self._input_width = input_width
        self._input_height = input_height
        self._input_size_explicit = bool(input_size_explicit) if input_size_explicit is not None else False
        self._configured_output_names = tuple(output_names or ())
        self._runtime_output_names = ()
        self._runtime_output_shapes = {}
        self.visualize_config = {
            'conf': conf,
            'iou': iou,
           'show_classes': show_classes,
           'show_keypoints': show_keypoints,
           'show_skeletons': show_skeletons,
           'show_bbox': show_bbox,
            'radius': radius,
           'skeleton_line_width': skeleton_line_width,
            'bbox_line_width': bbox_line_width,
            'background': background,
            'show_fps': show_fps,
           'show_preprocess_time': show_preprocess_time,
           'show_inference_time': show_inference_time,
           'show_postprocess_time': show_postprocess_time,
            'font_scale': font_scale,
        }
        self._data_config = None
        self._load_config(config)

    @property
    def data_config(self):
        return self._data_config

    @data_config.setter
    def data_config(self, config: Union[str, Path, Dict]):
        self._data_config = config
        self._update_config_vars()

    @property
    def engine(self):
        return self._engine

    @engine.setter
    def engine(self, engine):
        self._engine = engine

    @property
    def device(self):
        return self._device

    @device.setter
    def device(self, device):
        self._device = device

    @property
    def model_bits(self):
        return self._model_bits

    @model_bits.setter
    def model_bits(self, model_bits):
        self._model_bits = model_bits

    @property
    def input_width(self):
        return self._input_width

    @input_width.setter
    def input_width(self, input_width):
        self._input_width = input_width
        self._input_size_explicit = True

    @property
    def input_height(self):
        return self._input_height

    @input_height.setter
    def input_height(self, input_height):
        self._input_height = input_height
        self._input_size_explicit = True

    @property
    def weights_path(self):
        return self._weights_path

    @weights_path.setter
    def weights_path(self, weights_path):
        self._weights_path = weights_path

    @property
    def output_names(self):
        """Names used to request model outputs, when the backend exposes them."""
        return self._configured_output_names or self._runtime_output_names

    def print_config(self):
        print(f"Engine: {self._engine}")
        print(f"Device: {self._device}")
        print(f"Model Bits: {self._model_bits}")
        print(f"Input Width: {self._input_width}")
        print(f"Input Height: {self._input_height}")
        for key, value in self.visualize_config.items():
            print(f"{key}: {value}")

    def _update_config_vars(self):
        if self._data_config is None:
            return

        if isinstance(self._data_config, (str, Path)):
            # Load the data config file
            with open(self._data_config, 'r') as f:
                config = yaml.load(f, Loader=yaml.FullLoader)
        elif isinstance(self._data_config, dict):
            config = self._data_config
        else:
            raise ValueError("Invalid data config type. Please provide either a path to a YAML file or a dictionary.")

        self.classes = config.get('classes_name', [])
        self.keypoints = config.get('keypoint_names', [])
        self.skeleton = config.get('skeleton', [])

        # Generate a color palette for the classes
        self.classes_color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))
        self.keypoints_color_palette = np.random.uniform(0, 255, size=(len(self.keypoints), 3))
        self.skeleton_color_palette = np.random.uniform(0, 255, size=(len(self.skeleton), 3))

    def update_config(self, config: Dict):
        for key, value in config.items():
            if key in self.visualize_config:
                self.visualize_config[key] = value
            else:
                raise ValueError(f"Invalid key {key} in config. Please choose from {self.visualize_config.keys()}")

    def _load_config(self, config: Union[str, Path, Dict] = None):
        self.data_config = config

    def model_init(self):
        """Hand the engine to its runtime module, which fills in model and output metadata."""
        self._runtime_output_names = ()
        self._runtime_output_shapes = {}
        self._coreml = self._engine == "CoreML"
        self._coreml_expects_image = False
        self.print_config()
        backend_for(self._engine).load(self)

    def preprocess(self, input_image):
        """
        Preprocess a frame using the established live-inference input contract.

        Returns the model-ready image and the inverse affine transform.
        """
        from animalposetracker.preprocessing.live import preprocess_live_frame

        # Only a CoreML model exported with an image input wants a PIL image; the
        # TensorType exports take the same NCHW float tensor as every other backend.
        return preprocess_live_frame(
            input_image,
            self._input_width,
            self._input_height,
            coreml=self._coreml and bool(getattr(self, "_coreml_expects_image", False)),
        )

    def inference_named_outputs(self, img, output_names=None):
        """Run the model and normalize its outputs to a name-to-array mapping.

        This is the single inference entry point. Stream pipelines and the GUI consume
        multi-output models through it.
        """
        from animalposetracker.postprocessing.output_decoders import normalize_output_tensors

        if self.model is None:
            raise RuntimeError("Model not loaded, call model_init() first.")

        requested_names = tuple(output_names or self.output_names or ())
        backend = backend_for(self._engine)
        raw_outputs, shapes = backend.infer(self, img, requested_names)
        names = requested_names or self._runtime_output_names
        normalized = normalize_output_tensors(raw_outputs, names)
        if shapes and not self._runtime_output_shapes:
            # A runtime that cannot read its shapes before the first forward pass reports
            # them now, so the mapping exists from the second frame on.
            self._runtime_output_shapes = dict(shapes)
        return normalized


__all__ = ["InferenceEngine"]
