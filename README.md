# Omnidirectional Multi-View Stereo for Insta360 Pro 2

A comprehensive toolkit for omnidirectional camera rig visualization and depth estimation, built on the OmniMVS framework. This repository provides tools for processing Insta360 Pro 2 camera rigs (6 fisheye cameras) to create equirectangular projections and estimate depth using dual-block spherical cost volume aggregation.

## Features

### 1. Rig Projection Visualizer ([scripts/visualize_rig_projections.py](scripts/visualize_rig_projections.py))
- **Adaptive camera support**: Works with 4, 6, or any number of cameras
- **Spherical sweep projection**: Projects fisheye images to equirectangular coordinates
- **Combined mode**: Merges camera subsets into reference/target images
- **Comprehensive validity checking**: FOV, image bounds, and invalid mask constraints

### 2. Depth Estimation Pipeline ([scripts/omnistereo_depth.py](scripts/omnistereo_depth.py))
- **Dual-block architecture**: Separates even/odd cameras for robust stereo
- **Spherical cost volumes**: Full 360° × 180° coverage at multiple depth planes
- **Within-block median aggregation**: Robust to outliers and occlusions
- **Cross-block consistency fusion**: Three fusion strategies (min, consistency, probabilistic)
- **Multiple cost metrics**: Census transform, SAD, NCC

### 3. Depth Visualization Tools ([scripts/visualize_depth.py](scripts/visualize_depth.py))
- **2×2 grid layout**: Reference RGB, target RGB, depth map, confidence map
- **Depth overlay**: Colorized depth overlaid on RGB images
- **Statistical analysis**: Histograms, distributions, scatter plots
- **3D point cloud preview**: Convert spherical depth to 3D visualization

### 4. Point Cloud Export ([scripts/export_point_cloud.py](scripts/export_point_cloud.py))
- **Colored PLY export**: Convert depth maps to colored 3D point clouds
- **Spherical to Cartesian**: Accurate conversion from (r, θ, φ) to (x, y, z)
- **Confidence filtering**: Remove low-confidence points from reconstruction
- **Subsampling**: Generate smaller files for large-scale scenes
- **Multiple coordinate systems**: Standard (X=forward) or camera (Z=forward)
- **Surface normals**: Automatically computed from depth gradients

## Quick Start

### Installation

```bash
# Create conda environment
conda create -n insta360-depth python=3.9
conda activate insta360-depth

# Install dependencies
pip install numpy scipy torch pyyaml easydict scikit-image tifffile matplotlib
```

### Basic Usage

#### 1. Visualize Camera Rig Projections

```bash
# Project all cameras individually
python scripts/visualize_rig_projections.py insta_raoir --frame 1

# Combined mode: merge even/odd cameras into reference/target
python scripts/visualize_rig_projections.py insta_raoir --frame 1 --combine-cameras
```

#### 2. Estimate Depth

```bash
# Basic depth estimation (256×512 resolution, 64 depth planes)
python scripts/omnistereo_depth.py insta_raoir --frame 1

# High-resolution depth estimation
python scripts/omnistereo_depth.py insta_raoir --frame 1 \
    --equirect-height 512 --equirect-width 1024 \
    --num-depths 128 --depth-min 5 --depth-max 50
```

#### 3. Visualize Depth Results

```bash
# Generate all visualizations
python scripts/visualize_depth.py insta_raoir --frame 1 --all

# Specific visualization types
python scripts/visualize_depth.py insta_raoir --frame 1 --vis-type 2x2
python scripts/visualize_depth.py insta_raoir --frame 1 --vis-type overlay
python scripts/visualize_depth.py insta_raoir --frame 1 --vis-type stats
python scripts/visualize_depth.py insta_raoir --frame 1 --vis-type 3d
```

#### 4. Export Point Cloud

```bash
# Basic export (colored PLY file with normals)
python scripts/export_point_cloud.py insta_raoir --frame 1

# With confidence filtering
python scripts/export_point_cloud.py insta_raoir --frame 1 --confidence-threshold 0.5

# Subsampled for smaller file size
python scripts/export_point_cloud.py insta_raoir --frame 1 --subsample 2

# Camera coordinate system (Z=forward)
python scripts/export_point_cloud.py insta_raoir --frame 1 --coord-system camera
```

## Project Structure

```
omnimvs/
├── README.md                         # This file - main documentation
├── LICENSE                           # GNU GPL v3.0 license
│
├── scripts/                          # Main processing scripts
│   ├── visualize_rig_projections.py  # Rig projection visualizer (~720 lines)
│   ├── omnistereo_depth.py           # Depth estimation pipeline (~665 lines)
│   ├── visualize_depth.py            # Depth visualization tools (~470 lines)
│   └── export_point_cloud.py         # Point cloud export to PLY (~290 lines)
│
├── doc/                              # Detailed documentation
│   ├── VISUALIZER_README.md          # Visualizer documentation
│   └── DEPTH_ESTIMATION_README.md    # Depth estimation documentation
│
├── utils/                            # Core utilities (7 modules)
│   ├── dbhelper.py                   # Dataset loading with variable camera support
│   ├── geometry.py                   # 3D transformations with scipy compatibility
│   ├── ocam.py                       # Omnidirectional camera model
│   ├── image.py                      # Image I/O utilities
│   ├── common.py                     # Common utilities
│   ├── array_utils.py                # Array manipulation helpers
│   └── log.py                        # Logging utilities
│
├── data/                             # Dataset directory (gitignored)
│   └── <dataset_name>/               # Your datasets go here
│       ├── cam1/, cam2/, ..., camN/  # Camera images
│       └── config.yaml               # Camera calibration (required)
│
├── results/                          # Visualizer outputs (auto-generated, gitignored)
├── results_depth/                    # Depth estimation outputs (auto-generated, gitignored)
├── visualizations/                   # Depth visualizations (auto-generated, gitignored)
└── point_clouds/                     # Point cloud exports (auto-generated, gitignored)
```

## Dataset Format

Your dataset should follow this structure:

```
data/<dataset_name>/
├── cam1/00001.png, 00002.png, ...
├── cam2/00001.png, 00002.png, ...
├── cam3/00001.png, 00002.png, ...
├── cam4/00001.png, 00002.png, ...
├── cam5/00001.png, 00002.png, ...
├── cam6/00001.png, 00002.png, ...
├── config.yaml                       # Camera calibration (required)
└── mask*.png                         # Optional invalid region masks
```

The `config.yaml` must contain:
- **cameras**: Array of camera configurations
  - Omnidirectional camera model parameters (polynomial coefficients)
  - Rig-to-camera transformations (6-DOF poses)
  - Image dimensions and max FOV
- **config**: Processing parameters
  - `omnimvs_sweep_min_depth`: Reference depth for projection
- **dataset**: Dataset metadata
  - `img_fmt`: Image filename format (e.g., `cam%d/%05d.png`)

See [data/insta_raoir/config.yaml](data/insta_raoir/config.yaml) for an example.

## Key Technical Concepts

### Omnidirectional Camera Model
- Polynomial distortion model for ultra-wide FOV fisheye lenses (up to 220°)
- Accurate ray-to-pixel and pixel-to-ray conversions
- Handles lens center offset and affine sensor parameters

### Equirectangular Projection
- Standard longitude-latitude spherical projection
- 2:1 aspect ratio (360° × 180°)
- Full sphere coverage from multiple cameras

### Dual-Block Depth Estimation
1. **Even cameras** {0, 2, 4} → Cost volume CV_E
2. **Odd cameras** {1, 3, 5} → Cost volume CV_O
3. **Within-block**: Median of pairwise costs (robust to outliers)
4. **Cross-block**: Consistency fusion with confidence estimation

### Spherical Cost Volume
- 3D structure: (Height × Width × Depth_planes)
- Each pixel stores matching costs at multiple depth hypotheses
- Depth hypothesis: radial distance from rig center (meters)

## Performance

### Rig Projection Visualizer
- **Processing time**: ~0.5-1 second per frame (CPU)
- **Memory**: < 1 GB for standard resolution (256×512)

### Depth Estimation Pipeline
Typical processing time per frame (CPU):

| Resolution | Depth Planes | Time     |
|------------|--------------|----------|
| 128×256    | 16           | ~5s      |
| 256×512    | 64           | ~30s     |
| 512×1024   | 128          | ~2-3 min |

**Breakdown** (256×512, 64 depths):
- Even cost volume: ~16s (48%)
- Odd cost volume: ~16s (48%)
- Fusion: <1s (2%)

## Output Files

### Visualizer Outputs ([results/](results/))

**Standard mode:**
- `XXXXX_visualization.png` - Grid showing input images and projections
- `XXXXX_camN_equirect.png` - Individual equirectangular projections

**Combined mode:**
- `XXXXX_reference.png` - Combined even cameras
- `XXXXX_target.png` - Combined odd cameras
- `XXXXX_combined_visualization.png` - Side-by-side reference/target

### Depth Estimation Outputs ([results_depth/](results_depth/))

- `XXXXX_depth.npy` - Raw depth map (NumPy array, float32, meters)
- `XXXXX_confidence.npy` - Confidence map (NumPy array, float32)
- `XXXXX_depth_vis.png` - Depth visualization (jet colormap)
- `XXXXX_confidence_vis.png` - Confidence visualization

### Depth Visualization Outputs ([visualizations/](visualizations/))

- `XXXXX_vis_2x2.png` - 2×2 grid (RGB reference, RGB target, depth, confidence)
- `XXXXX_vis_overlay.png` - Depth overlaid on RGB
- `XXXXX_vis_stats.png` - Statistical analysis (histograms, scatter plots)
- `XXXXX_vis_3d.png` - 3D point cloud preview

### Point Cloud Exports ([point_clouds/](point_clouds/))

- `XXXXX_point_cloud.ply` - Colored 3D point cloud (ASCII PLY format)
  - XYZ coordinates in meters
  - RGB colors (0-255)
  - Surface normals (nx, ny, nz)
  - Compatible with MeshLab, CloudCompare, Blender

## Advanced Usage

### Custom Depth Range

```bash
# Close-range scene (1-20m)
python scripts/omnistereo_depth.py insta_raoir --frame 1 \
    --depth-min 1.0 --depth-max 20.0 --num-depths 96

# Far-range outdoor scene (10-100m)
python scripts/omnistereo_depth.py insta_raoir --frame 1 \
    --depth-min 10.0 --depth-max 100.0 --num-depths 64
```

### Different Fusion Strategies

```bash
# Pointwise minimum (robust to block occlusion)
python scripts/omnistereo_depth.py insta_raoir --frame 1 --fusion-method min

# Consistency check (default, most robust)
python scripts/omnistereo_depth.py insta_raoir --frame 1 --fusion-method consistency

# Probabilistic voting (smooth estimates)
python scripts/omnistereo_depth.py insta_raoir --frame 1 --fusion-method probabilistic
```

### Different Cost Metrics

```bash
# Census transform (default, robust to illumination)
python scripts/omnistereo_depth.py insta_raoir --frame 1 --cost-metric census

# SAD (fastest)
python scripts/omnistereo_depth.py insta_raoir --frame 1 --cost-metric sad

# NCC (handles brightness changes)
python scripts/omnistereo_depth.py insta_raoir --frame 1 --cost-metric ncc
```

### Custom Camera Combinations

```bash
# Custom reference and target camera sets
python scripts/visualize_rig_projections.py insta_raoir --frame 1 \
    --combine-cameras \
    --reference-cams "0,1,2" \
    --target-cams "3,4,5"
```

### Point Cloud Export Options

```bash
# High-quality point cloud with confidence filtering
python scripts/export_point_cloud.py insta_raoir --frame 1 \
    --confidence-threshold 0.7 \
    --subsample 1

# Fast preview with aggressive subsampling
python scripts/export_point_cloud.py insta_raoir --frame 1 \
    --subsample 4 \
    --confidence-threshold 0.3

# Use target RGB instead of reference
python scripts/export_point_cloud.py insta_raoir --frame 1 \
    --rgb-mode target

# Uncolored point cloud (geometry only)
python scripts/export_point_cloud.py insta_raoir --frame 1 \
    --rgb-mode none
```

## Troubleshooting

### Black Images in Projections
- **Cause**: Reference depth smaller than camera baseline
- **Solution**: Use `omnimvs_sweep_min_depth` from config.yaml (auto-detected)

### Noisy Depth Map
- Increase depth planes: `--num-depths 128`
- Use probabilistic fusion: `--fusion-method probabilistic`
- Try different cost metric: `--cost-metric ncc`

### Out of Memory
- Reduce resolution: `--equirect-height 128 --equirect-width 256`
- Fewer depth planes: `--num-depths 32`

### Slow Processing
- Use SAD metric: `--cost-metric sad` (faster than Census)
- Reduce resolution
- Consider GPU version (future work)

## Integration with NeRF/3D Reconstruction

The depth maps can be used for:

1. **Point Cloud Export**
   ```bash
   # Export colored PLY file with normals
   python scripts/export_point_cloud.py insta_raoir --frame 1 --confidence-threshold 0.5

   # Import in Python
   from plyfile import PlyData
   ply = PlyData.read('point_clouds/insta_raoir/00001_point_cloud.ply')
   ```

2. **NeRF Initialization**
   ```python
   depth = np.load('results_depth/insta_raoir/00001_depth.npy')
   confidence = np.load('results_depth/insta_raoir/00001_confidence.npy')
   # Use depth + confidence for ray sampling and initialization
   ```

3. **Manual Point Cloud Generation**
   ```python
   # Convert spherical depth to 3D points
   theta = np.linspace(-np.pi, np.pi, width)
   phi = np.linspace(-np.pi/2, np.pi/2, height)
   theta_grid, phi_grid = np.meshgrid(theta, phi)

   x = depth * np.cos(phi_grid) * np.cos(theta_grid)  # forward
   y = depth * np.cos(phi_grid) * np.sin(theta_grid)  # right
   z = depth * np.sin(phi_grid)                        # up
   ```

4. **Mesh Reconstruction**
   - Import PLY into MeshLab/CloudCompare
   - TSDF fusion from multiple views
   - Poisson surface reconstruction
   - Screened Poisson with confidence weights

## Future Improvements

- [ ] GPU acceleration (CUDA implementation)
- [ ] Coarse-to-fine depth refinement
- [ ] Temporal consistency for video sequences
- [ ] Semi-global matching (SGM) aggregation
- [ ] Learning-based cost volume filtering
- [ ] Multi-scale cost volume
- [ ] Adaptive depth sampling
- [ ] Explicit occlusion handling

## Citation

This work is based on OmniMVS:

```bibtex
@article{won2020end,
    title={End-to-End Learning for Omnidirectional Stereo Matching with Uncertainty Prior},
    author={Won, Changhee and Ryu, Jongbin and Lim, Jongwoo},
    journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (PAMI)},
    year={2020}
}
```

## License

Based on OmniMVS, licensed under GNU GPL v3.0.

## Contact

For questions or issues:
- Create an issue in the repository
- Refer to the original OmniMVS repository

---

**Happy depth estimation!** 📏🎥
