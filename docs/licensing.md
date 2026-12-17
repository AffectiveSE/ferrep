# License review

| Component | Included | License |
|---|---|---|
| FERrep core, examples, documentation, SVFAP adapter | yes | MIT, Copyright (c) 2026 Michał Wróbel |
| Face alignment and FAN, based on Emotion-FAN `874e871999a2002cd5dd9dffff2c4400c2e1805b` | yes | MIT, with the Emotion-FAN notices |
| SVFAP implementation used in our research and its source ZIP | no | unclear, see below |
| CEFLNet implementation | no | |
| Datasets, weights, face detectors | no | their own terms |

## SVFAP

The SVFAP source ZIP used in our research has SHA256
`565cfd27de087763c789353d90db632c75ee1ae4bd8742342f1b69ee223a2349` and contains SVFAP revision
`8e386b93af801da0113f54b4f8a30f2608f1d4e0` with changed imports in `video_transforms.py`.
The SVFAP repository is MIT licensed, but some of its files come from other projects:

- `rand_augment.py` and `random_erasing.py` come from timm by Ross Wightman, Apache 2.0
  ([license](https://raw.githubusercontent.com/huggingface/pytorch-image-models/v0.4.12/LICENSE)).
  Other comments mention CutMix, Perceiver and positional encoding code.
- `functional.py` is identical to the file in VideoMAE, SHA256
  `19c11a6295729f36f83cb5fd10b1d692c5c50643974fd6e70ebebb4b6f4ca4f7`, and `video_transforms.py`
  differs only in the imports. [VideoMAE](https://github.com/MCG-NJU/VideoMAE/blob/main/LICENSE) is
  licensed CC BY-NC 4.0.
- Our implementation of the adapter, SHA256
  `2e7cf8f9a3b292408c785a4ad736df38f3464c78e35997cda23f65e99c74226a`, contains the temporal sampling
  from `VideoClsDatasetFrame.load_video` in
  [SVFAP kinetics.py](https://github.com/sunlicai/SVFAP/blob/main/kinetics.py).

This does not prove that these files may not be redistributed, but it is not clear that they may. Therefore
neither the ZIP nor our implementation is included. [license-evidence.json](license-evidence.json) contains
the inspected URLs and hashes. Some URLs point to `main` or `master`, which can change.

`integrations/svfap/adapter.py` is new code. It checks the hashes of the three files supplied by the user,
loads our implementation and passes the API 3 calls to it. It contains no part of SVFAP. Its hash is part of
the method identity, so results of the implementation run directly are not results of this adapter. Without
the files, the SVFAP results cannot be reproduced, but the saved reports can still be audited and compared.

## Optional packages

The packages are not included. Their binary wheels may contain additional notices.

| Package | Version | License |
|---|---|---|
| NumPy | 1.26.4 | BSD-3-Clause; the binary wheels add BLAS and GCC libraries |
| Pillow | 11.1.0 | MIT-CMU |
| PyTorch / torchvision | 2.6.0+cu126 / 0.21.0+cu126 | BSD-style; CUDA has its own terms |
| timm / einops | 0.4.12 / 0.6.1 | Apache-2.0 / MIT |
| opencv-python-headless | 4.11.0.86 | Apache-2.0, see also LICENSE-3RD-PARTY.txt |
| dlib-bin | 19.24.6 | Boost Software License |
| setuptools / wheel | 75.8.0 / 0.45.1 | MIT, only for building |
| PyYAML / jsonschema | 6.0.2 / 4.23.0 | MIT, only for checking the citation |
| ffmpeg / ffprobe | given in the preparation plan | LGPL or GPL, depending on the build |

Sources: [NumPy](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt),
[Pillow](https://github.com/python-pillow/Pillow/blob/11.1.0/LICENSE),
[PyTorch](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE),
[torchvision](https://github.com/pytorch/vision/blob/v0.21.0/LICENSE),
[FFmpeg](https://ffmpeg.org/legal.html).
[dependency-evidence.json](dependency-evidence.json) contains the metadata of the inspected packages.
It is not a complete list of the dependencies of a CUDA environment. Distributing a whole environment, e.g.
as a container, needs a separate review.
