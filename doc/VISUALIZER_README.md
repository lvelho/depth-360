# Omnidirectional Rig Projection Visualizer

A standalone tool for visualizing spherical projections from omnidirectional camera rigs. This script projects fisheye camera images to equirectangular coordinates and creates comprehensive visualizations.

## Overview

This tool is based on the OmniMVS codebase and extracts the key functionality for:
- Reading 4-camera fisheye rig data (images + calibration)
- Performing spherical sweep to create equirectangular projections for each camera
- Visualizing all input camera images alongside their corresponding projections

## Features

- **Camera Calibration**: Automatically loads omnidirectional camera parameters from YAML config
- **Spherical Projection**: Projects fisheye images to equirectangular using proper omnidirectional geometry
- **Batch Processing**: Process single frames or entire sequences
- **Comprehensive Output**:
  - Side-by-side visualization of all cameras and projections
  - Individual equirectangular projections for each camera
  - Configurable output resolution and FOV

## Requirements

```bash
pip install numpy scipy torch pyyaml easydict scikit-image tifffile matplotlib
```

## Usage

### Basic Usage

Process a single frame:
```bash
python visualize_rig_projections.py itbt_sample --frame 1
```

Process all frames in a dataset:
```bash
python visualize_rig_projections.py itbt_sample --start 1 --end 3
```

### Advanced Options

```bash
python visualize_rig_projections.py <dataset_name> [options]

Arguments:
  dataset               Dataset name (e.g., itbt_sample, sunny_single)

Options:
  --frame FRAME         Specific frame index to process
  --start START         Start frame index (default: 1)
  --end END             End frame index (default: auto-detect)
  --step STEP           Frame step size (default: 1)
  --equirect-height H   Equirectangular output height (default: 160)
  --equirect-width W    Equirectangular output width (default: 640)
  --phi-deg DEG         Vertical FOV in degrees (default: 45)
  --db-root PATH        Root directory containing datasets (default: ./data)
  --output-dir PATH     Output directory for results (default: ./results)
```

### Examples

High-resolution output:
```bash
python visualize_rig_projections.py itbt_sample \
    --equirect-height 320 \
    --equirect-width 1280 \
    --frame 1
```

Wider vertical FOV:
```bash
python visualize_rig_projections.py itbt_sample \
    --phi-deg 60 \
    --frame 1
```

Custom dataset location:
```bash
python visualize_rig_projections.py my_dataset \
    --db-root /path/to/datasets \
    --output-dir /path/to/output
```

## Dataset Structure

Your dataset should follow this structure:

```
data/
└── <dataset_name>/
    ├── cam1/
    │   ├── 00001.png
    │   ├── 00002.png
    │   └── ...
    ├── cam2/
    │   └── ...
    ├── cam3/
    │   └── ...
    ├── cam4/
    │   └── ...
    ├── config.yaml       # Camera calibration (required)
    └── mask*.png         # Optional invalid region masks
```

The `config.yaml` must contain:
- Camera intrinsics (polynomial distortion model)
- Camera extrinsics (6-DOF poses in the rig)
- Image dimensions
- Maximum FOV

See [data/itbt_sample/config.yaml](data/itbt_sample/config.yaml) for an example.

## Output

The script generates:

1. **Visualization Images** (`XXXXX_visualization.png`):
   - Left panel: 4 input fisheye images (2x2 grid)
   - Right panel: 4 equirectangular projections (2x2 grid)
   - Layout: Top row (cam1, cam2), Bottom row (cam4, cam3)

2. **Individual Projections** (`XXXXX_camN_equirect.png`):
   - Separate equirectangular projection for each camera
   - Useful for detailed inspection or further processing

All outputs are saved to: `<output_dir>/<dataset_name>/`

## How It Works

### 1. Spherical Ray Generation
For each pixel in the equirectangular output grid, the script computes a 3D ray direction in spherical coordinates:
- Horizontal angle (θ): 360° panoramic coverage
- Vertical angle (φ): Configurable FOV (default ±45° from equator)

### 2. Camera Projection
For each camera:
- Transform rays from world to camera coordinate system using rig calibration
- Project 3D rays to 2D fisheye pixels using omnidirectional camera model
- Sample the input image using bilinear interpolation

### 3. Visualization
- Resize input images to match output dimensions
- Arrange in a comprehensive side-by-side layout
- Mask out-of-FOV regions automatically

## Camera Model

The tool uses the **Omnidirectional Camera Model** (OcamCalib) by Davide Scaramuzza:
- Polynomial distortion model for ultra-wide FOV fisheye lenses
- Supports FOV up to 220°
- Handles lens center offset and affine sensor parameters
- Accurate ray-to-pixel and pixel-to-ray conversions

## Coordinate Systems

- **World Frame**: Common reference frame for the rig
- **Camera Frames**: Each camera has a 6-DOF pose relative to world
- **Spherical Coordinates**:
  - X-axis: Forward direction
  - Y-axis: Up direction
  - Z-axis: Right direction
- **Equirectangular**: Standard longitude-latitude projection

## Performance

Typical processing time per frame (on CPU):
- Image loading: ~50-100ms
- Projection (4 cameras): ~60-80ms
- Visualization generation: ~400-600ms
- **Total**: ~0.5-1 second per frame

GPU acceleration is used for image sampling (PyTorch grid_sample).

## Limitations

- Requires 4-camera rig configuration (can be adapted for other setups)
- Assumes omnidirectional camera model (not suitable for standard perspective cameras)
- Output is grayscale by default (RGB support available via --use-rgb flag)
- Vertical FOV is limited by camera placement and overlap

## Troubleshooting

**Issue**: `ModuleNotFoundError: No module named 'easydict'`
- **Solution**: Install dependencies: `pip install easydict pyyaml scikit-image tifffile scipy`

**Issue**: `AttributeError: module 'numpy' has no attribute 'bool'`
- **Solution**: This is already fixed in the code. Update numpy if needed: `pip install --upgrade numpy`

**Issue**: Images appear black or empty
- **Solution**: Check that camera poses in config.yaml are correct and images are in valid regions

**Issue**: `Image not found` error
- **Solution**: Verify image filename format matches `img_fmt` in config.yaml (default: `cam%d/%05d.png`)

## Related Files

- [visualize_rig_projections.py](visualize_rig_projections.py) - Main script
- [dataset.py](dataset.py) - Original OmniMVS dataset class (reference)
- [utils/ocam.py](utils/ocam.py) - Omnidirectional camera model
- [utils/geometry.py](utils/geometry.py) - 3D transformations
- [utils/image.py](utils/image.py) - Image I/O and processing

## Citation

If you use this tool in your research, please cite the original OmniMVS paper:

```bibtex
@article{won2020end,
    title={End-to-End Learning for Omnidirectional Stereo Matching with Uncertainty Prior},
    author={Won, Changhee and Ryu, Jongbin and Lim, Jongwoo},
    journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (PAMI)},
    year={2020}
}
```

## License

This tool is based on OmniMVS, which is licensed under GNU GPL v3.0.

## Contact

For issues or questions about this visualizer, please refer to the original OmniMVS repository or create an issue in your project repository.

---

**Enjoy visualizing your omnidirectional camera rig!** 🎥
