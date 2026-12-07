# How to cite AnimalPoseTracker

Thank you for using AnimalPoseTracker. Here is what to cite, depending on which part of it
you use.

- **The toolbox as a whole** — [Wu et al. 2025](https://doi.org/10.1016/j.neunet.2025.107685)
  (AnimalRTPose) and [Wu et al. 2026](https://doi.org/10.1016/j.engappai.2025.112749)
  (AnimalViTPose), the two models it trains and exports.
- **The 3D stage** — [Wu et al. 2022](https://doi.org/10.1016/j.engappai.2022.104667) for the
  motion-parameter formulation, and
  [Wu et al. 2024](https://doi.org/10.1109/JSEN.2024.3374236) for the tracked-keypoint
  perception system it grew out of.
- **Pose without an image** — [Wu et al. 2025](https://doi.org/10.1016/j.optlaseng.2025.109198)
  and [Wu et al. 2025](https://doi.org/10.3788/COL202523.091101) for single-pixel input, and
  [Liu et al. 2026](https://doi.org/10.1016/j.optlaseng.2026.109715) for 3D human pose.

## DOIs

- Wu et al. 2022: [10.1016/j.engappai.2022.104667](https://doi.org/10.1016/j.engappai.2022.104667)
- Wu et al. 2024: [10.1109/JSEN.2024.3374236](https://doi.org/10.1109/JSEN.2024.3374236)
- Wu et al. 2025 (AnimalRTPose): [10.1016/j.neunet.2025.107685](https://doi.org/10.1016/j.neunet.2025.107685)
- Wu et al. 2025 (single-pixel): [10.1016/j.optlaseng.2025.109198](https://doi.org/10.1016/j.optlaseng.2025.109198)
- Wu et al. 2025 (image-free): [10.3788/COL202523.091101](https://doi.org/10.3788/COL202523.091101)
- Wu et al. 2026 (AnimalViTPose): [10.1016/j.engappai.2025.112749](https://doi.org/10.1016/j.engappai.2025.112749)
- Liu et al. 2026 (3D human): [10.1016/j.optlaseng.2026.109715](https://doi.org/10.1016/j.optlaseng.2026.109715)

## Formatted citations

```bibtex
@article{Wu2022Motion,
   title = {Motion parameters measurement of user-defined key points using 3D pose estimation},
   journal = {Engineering Applications of Artificial Intelligence},
   volume = {110},
   pages = {104667},
   year = {2022},
   doi = {https://doi.org/10.1016/j.engappai.2022.104667},
   author = {Xin Wu and Yonghui Wang and Lei Chen and Lin Zhang and Lianming Wang}
}

@article{Wu2024Fish,
   title = {Pose Estimation-Based Visual Perception System for Analyzing Fish Swimming},
   journal = {IEEE Sensors Journal},
   volume = {24},
   number = {8},
   pages = {13293--13303},
   year = {2024},
   doi = {https://doi.org/10.1109/JSEN.2024.3374236},
   author = {Xin Wu and Jipeng Huang and Lianming Wang}
}

@article{Wu2025AnimalRTPose,
   title = {AnimalRTPose: Faster cross-species real-time animal pose estimation},
   journal = {Neural Networks},
   volume = {190},
   pages = {107685},
   year = {2025},
   issn = {0893-6080},
   doi = {https://doi.org/10.1016/j.neunet.2025.107685},
   author = {Xin Wu and Lianming Wang and Jipeng Huang},
   keywords = {Animal pose estimation, Real-time, Cross-species, Lightweight network}
}

@article{Wu2025SinglePixel,
   title = {Cross-species pose estimation via ultra-low compression ratio array-light-based single-pixel imaging},
   journal = {Optics and Lasers in Engineering},
   volume = {194},
   pages = {109198},
   year = {2025},
   doi = {https://doi.org/10.1016/j.optlaseng.2025.109198},
   author = {Xin Wu and Cheng Zhou and Binyu Li and Yanli Meng and Jipeng Huang and Lijun Song}
}

@article{Wu2025ImageFree,
   title = {Image-free cross-species pose estimation via an ultra-low sampling rate single-pixel camera},
   journal = {Chinese Optics Letters},
   volume = {23},
   number = {9},
   pages = {091101},
   year = {2025},
   doi = {https://doi.org/10.3788/COL202523.091101},
   author = {Xin Wu and Cheng Zhou and Binyu Li and Jipeng Huang and Yanli Meng and Lijun Song and Shensheng Han}
}

@article{Wu2026AnimalViTPose,
   title = {Cross-species animal pose estimation via feature map orthogonal decomposition decoder},
   journal = {Engineering Applications of Artificial Intelligence},
   volume = {163},
   pages = {112749},
   year = {2026},
   doi = {https://doi.org/10.1016/j.engappai.2025.112749},
   author = {Xin Wu and Yanmei Wang and Lianming Wang and Jipeng Huang},
   keywords = {Animal pose estimation, Vision transformer, Feature map decomposition}
}

@article{Liu20263DHuman,
   title = {Image-free three-dimensional human pose estimation based on single-pixel imaging with extremely low sampling rate},
   journal = {Optics and Lasers in Engineering},
   volume = {201},
   pages = {109715},
   year = {2026},
   doi = {https://doi.org/10.1016/j.optlaseng.2026.109715},
   author = {Yusong Liu and Xin Wu and Cheng Zhou and Dianlei Yao and Qiyi Zhang and Jipeng Huang and Yanli Meng and Lijun Song}
}
```

More on [the author's homepage](https://wux024.github.io).

## Methods suggestion

A paragraph you can adapt for a Methods section:

> Pose estimation was performed with AnimalPoseTracker (Wu, 2026), a markerless toolbox that
> trains and serves two model families from one project format. The one-stage AnimalRTPose
> model (Wu et al., 2025) predicted boxes and keypoints in a single pass; the top-down
> AnimalViTPose model (Wu et al., 2026) cropped each instance from an annotated or detected box and decoded
> SimCC keypoints. Keypoints were annotated in <software> and split into train/validation/test
> sets of <n>/<n>/<n> frames. Models were trained for <epochs> epochs at <resolution> px and
> evaluated on the validation split with OKS-based average precision. (For 3D: Multiple
> synchronized cameras were calibrated from a ChArUco board, 2D predictions were associated
> across views by index or the epipolar constraint, and 3D keypoints were obtained by triangulation
> (Wu et al., 2022).)

Replace the angle-bracketed values with your own; the sentences that carry a citation should
stay as they are.

## Graphics

The logo (`docs/assets/logo.png`) and the demonstration clips in `docs/assets/demos/` may be
used in talks and papers that describe work done with this toolbox. Do not use them to imply
endorsement of a derived product.

