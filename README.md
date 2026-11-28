# Lung Segmentation & Cropping Tool

**AI-powered lung region-of-interest extraction for chest X-ray dataset preparation.**

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLabV3%2B-EE4C2C?logo=pytorch&logoColor=white)
![Version](https://img.shields.io/badge/Package-0.0.1-64748b)
[![License](https://img.shields.io/badge/License-MIT-64748b)](LICENSE)

Developed by Ukesh Thapa (2022), this Python package combines deep learning-based lung segmentation with classical image processing to automatically extract lung-focused chest radiographs and export their cropping coordinates.

<p align="center">
  <img src="docs/pipeline.svg" alt="Illustrated lung segmentation and cropping pipeline" width="100%"/>
</p>

## Example images

The following chest radiograph and lung mask are reference assets from the companion [lung segmentation research repository](https://github.com/UkeshThapa/segmantation). They illustrate the input and mask representation; they are not a verified before-and-after benchmark of this package.

| Chest X-ray | Lung mask |
| :---: | :---: |
| <img src="https://raw.githubusercontent.com/UkeshThapa/segmantation/master/doc/lung_image.jpg" alt="Reference chest radiograph" width="300"/> | <img src="https://raw.githubusercontent.com/UkeshThapa/segmantation/master/doc/lung_masks.jpg" alt="Reference lung segmentation mask" width="300"/> |

## Features

- Batch inference on a directory of chest radiographs.
- Binary lung segmentation using DeepLabV3+ with a ResNet backbone.
- Nearest-neighbor resizing of predicted masks to the original image dimensions.
- Connected-component filtering that attempts to retain the two largest foreground regions.
- ROI cropping based on component areas, centroids and bounding-box geometry.
- PNG masks, cropped radiographs and CSV coordinates for downstream dataset preparation.
- Python package configuration for installation and distribution.

## Methodology

| Stage | Implementation |
| :--- | :--- |
| Preprocessing | RGB conversion, resizing (default 513 pixels), normalization |
| Semantic segmentation | DeepLabV3+, ResNet backbone, output stride 16, two classes |
| Mask generation | Softmax, argmax and nearest-neighbor resizing |
| Post-processing | Connected components and largest-region filtering |
| Localization | Image-space component positions, areas, dimensions and centroids |
| Output | Lung-focused crop, binary mask and pixel coordinates |

The source documentation identifies the training collection as U5, a combination of Darwin, NIH, JSRT, Montgomery County and Shenzhen datasets. Consult the companion repository for the training implementation and research artifacts. Dataset access and redistribution permissions must be verified individually.

## Installation

This is a legacy research package (2022). The archived requirements reference Python 3.9-era dependencies and PyTorch 1.12.1 / torchvision 0.13.1 with CUDA 11.6. The current inference code requires an NVIDIA CUDA GPU and uses Windows-style file paths.

Create an isolated Python environment and install a compatible PyTorch/torchvision CUDA combination using the [official PyTorch previous versions guide](https://pytorch.org/get-started/previous-versions/). Then install from source:

```bash
git clone https://github.com/UkeshThapa/cropping-tool-segmentation.git
cd cropping-tool-segmentation
python -m pip install .
```

The distribution name in setup.py is `cropping_tool`. The original repository documents a TestPyPI publishing workflow; availability on public PyPI has not been verified. PyTorch and torchvision must be installed separately because they are not declared in install_requires.

## Usage

Provide a directory containing supported image files and a compatible trained DeepLab checkpoint containing a `state_dict`. Model weights are not included in this repository.

Create a script such as `run_crop.py`:

```python
from cropping_tool.crop_segment import Crop_Segment

if __name__ == "__main__":
    Crop_Segment(
        image_paths=r"C:\data\chest_xrays",
        model_paths=r"C:\models\checkpoint.pth",
    )
```

Run it from the intended output directory:

```bash
python run_crop.py
```

The constructor performs inference directly and parses command-line arguments. This example documents the source API; it has not been executed against a checkpoint in this documentation update.

## Outputs

```text
working-directory/
├── segment_mask/          # Predicted binary PNG masks
├── cropped_image/         # Lung-focused PNG crops
├── lungs_coordinate.csv   # Crop coordinates
├── one_component.txt      # Logged single-component cases, if encountered
└── zero_component.txt     # Logged component-filtering exceptions, if encountered
```

The CSV uses the original image pixel coordinate system:

```csv
Name,start_x_cordinate,start_y_cordinate,end_x_cordinate,end_y_cordinate
```

The names retain the original implementation's spelling. Coordinates are intended as NumPy-style crop boundaries, with x representing columns and y representing rows. Validate all boundaries and inspect the resulting masks before downstream use.

## Related research

The companion [lung segmentation repository](https://github.com/UkeshThapa/segmantation) contains DeepLabV3+ and FCN training/inference implementations, dataset loaders, Dice-score analysis and experiment figures.

<p align="center">
  <img src="https://raw.githubusercontent.com/UkeshThapa/segmantation/master/doc/image.png" alt="Companion lung segmentation research illustration" width="700"/>
</p>

## Limitations and future improvements

- The original implementation uses unconditional CUDA calls and Windows-style path separators; CPU, macOS and Linux portability require changes.
- Cropping assumes two foreground components. Cases with missing, merged or fragmented lungs may fail or produce an inaccurate crop.
- Robust boundary clipping, input validation and automated failure handling are needed.
- The package requires an external compatible checkpoint; no verified download is provided here.
- No independently reproduced accuracy, Dice score or clinical validation is claimed for this package.
- Modern dependency compatibility, unit tests and automated package publishing remain opportunities for improvement.

**Research use only.** This software is intended for dataset preprocessing and experimentation, not clinical diagnosis. Review images and ensure patient privacy before use.

## Reference

Chen et al., *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation*, ECCV 2018. [Paper](https://arxiv.org/abs/1802.02611).

## Development and license

The package uses setuptools. To build a distribution locally:

```bash
python -m pip install build
python -m build
```

Original publishing workflow: TestPyPI via Twine. See [Python packaging documentation](https://packaging.python.org/en/latest/tutorials/packaging-projects/) for current instructions.

Released under the [MIT License](LICENSE).
