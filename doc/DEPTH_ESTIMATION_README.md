# Omnidirectional Multi-View Stereo Depth Estimation

A robust depth estimation pipeline for Insta360 Pro 2 camera rigs using dual-group spherical cost volume aggregation.

## Overview

This implementation follows the advanced multi-view stereo strategy described in the briefing document, which uses:

- **Dual-block architecture**: Even cameras {0, 2, 4} and odd cameras {1, 3, 5}
- **Spherical cost volumes**: Full 360° × 180° coverage
- **Robust aggregation**: Median fusion within blocks
- **Cross-block consistency**: Depth fusion with confidence estimation

## Key Features

### 1. Dual-Group Cost Volume Construction

The pipeline builds two independent spherical cost volumes:

- **Even block (CV_E)**: Cameras 0, 2, 4
- **Odd block (CV_O)**: Cameras 1, 3, 5

**Benefits:**
- Uniform baseline distribution (~120° apart)
- Consistent radiometry within blocks
- Reduced occlusion conflicts
- Better depth resolution through redundancy

### 2. Within-Block Aggregation

For each camera group, we compute all pairwise cost volumes:
- Even block: (C0↔C2), (C0↔C4), (C2↔C4)
- Odd block: (C1↔C3), (C1↔C5), (C3↔C5)

**Aggregation method:** Median fusion
```python
CV_group = median(cost_01, cost_02, cost_12)
```

**Why median?**
- Robust to outliers from occlusion
- Handles radiometric mismatches
- Ignores one bad camera view without degradation

### 3. Cross-Block Fusion Strategies

Three fusion methods are implemented:

#### A. Pointwise Minimum (`--fusion-method min`)
```python
depth = argmin(min(CV_E, CV_O))
```
- Takes best depth from either block
- Robust to block occlusion
- Good for complex geometry

#### B. Consistency Check (`--fusion-method consistency`, **default**)
```python
if |depth_E - depth_O| < threshold:
    depth = (depth_E + depth_O) / 2  # Consistent: average
else:
    depth = depth with lower cost      # Inconsistent: choose best
```
- Combines agreement and disagreement handling
- Provides confidence map
- Most robust in practice

#### C. Probabilistic (`--fusion-method probabilistic`)
```python
P(depth) = exp(-CV_E/T) + exp(-CV_O/T)
depth = softargmax(P)
```
- Joint voting across depth hypotheses
- Smooth depth estimates
- Principled probabilistic fusion

### 4. Matching Cost Metrics

Three cost metrics are supported:

#### Census Transform (`--cost-metric census`, **default**)
- Binary descriptor comparing patch neighbors
- Robust to illumination changes
- Best for outdoor scenes

#### SAD - Sum of Absolute Differences (`--cost-metric sad`)
- Simple intensity difference
- Fast computation
- Good for controlled lighting

#### NCC - Normalized Cross-Correlation (`--cost-metric ncc`)
- Correlation-based similarity
- Handles brightness changes
- More computational overhead

### 5. Confidence Estimation

Confidence is computed from:
- Minimum matching cost: `conf = 1 / (min_cost + ε)`
- Cross-block consistency: Higher for agreeing depths
- Cost curve sharpness: Peaked curves → high confidence

## Installation

### Requirements

```bash
pip install numpy scipy torch pyyaml easydict scikit-image tifffile matplotlib
```

### Verify Installation

```bash
python omnistereo_depth.py --help
```

## Usage

### Basic Usage

Estimate depth for a single frame:

```bash
python omnistereo_depth.py insta_raoir --frame 1
```

### Advanced Options

```bash
python omnistereo_depth.py <dataset> [options]

Required:
  dataset                Dataset name (e.g., insta_raoir)
  --frame FRAME          Frame index to process

Optional:
  --db-root PATH         Dataset root directory (default: ./data)
  --output-dir PATH      Output directory (default: ./results_depth)

Resolution:
  --equirect-height H    Equirectangular height (default: 256)
  --equirect-width W     Equirectangular width (default: 512)
  --phi-deg DEG          Vertical FOV in degrees (default: 90)

Depth Range:
  --depth-min MIN        Minimum depth in meters (default: 5.0)
  --depth-max MAX        Maximum depth in meters (default: 100.0)
  --num-depths N         Number of depth planes (default: 64)

Matching:
  --cost-metric METRIC   Cost metric: census, sad, ncc (default: census)
  --patch-size SIZE      Patch size for matching (default: 5)

Fusion:
  --fusion-method METHOD Fusion method: min, consistency, probabilistic
                        (default: consistency)
```

### Examples

**High-resolution depth estimation:**
```bash
python omnistereo_depth.py insta_raoir --frame 1 \
    --equirect-height 512 --equirect-width 1024 \
    --num-depths 128
```

**Close-range scene:**
```bash
python omnistereo_depth.py insta_raoir --frame 1 \
    --depth-min 1.0 --depth-max 20.0 \
    --num-depths 96
```

**Probabilistic fusion:**
```bash
python omnistereo_depth.py insta_raoir --frame 1 \
    --fusion-method probabilistic
```

**Different cost metric:**
```bash
python omnistereo_depth.py insta_raoir --frame 1 \
    --cost-metric ncc
```

## Output Files

For each processed frame `XXXXX`, the pipeline generates:

1. **`XXXXX_depth.npy`**
   - Raw depth map (NumPy array)
   - Shape: (H, W), dtype: float32
   - Values: Depth in meters from rig center

2. **`XXXXX_confidence.npy`**
   - Confidence map (NumPy array)
   - Shape: (H, W), dtype: float32
   - Higher values = more confident

3. **`XXXXX_depth_vis.png`**
   - Depth visualization (PNG image)
   - Normalized to [0, 255] for visualization
   - Closer = brighter

4. **`XXXXX_confidence_vis.png`**
   - Confidence visualization (PNG image)
   - High confidence regions appear brighter

## Algorithm Details

### Pipeline Steps

```
1. Load Images
   ├─ Load 6 fisheye images from Insta360 Pro 2
   └─ Apply camera calibration

2. Build Even-Camera Cost Volume (CV_E)
   ├─ For each depth plane:
   │  ├─ Project cameras {0,2,4} to equirectangular at depth d
   │  ├─ Compute pairwise costs: C₀₂, C₀₄, C₂₄
   │  └─ Aggregate: CV_E(d) = median(C₀₂, C₀₄, C₂₄)
   └─ Result: (H, W, D) cost volume

3. Build Odd-Camera Cost Volume (CV_O)
   ├─ Same process for cameras {1,3,5}
   └─ Result: (H, W, D) cost volume

4. Extract Depth Maps
   ├─ depth_E = argmin(CV_E)
   ├─ depth_O = argmin(CV_O)
   ├─ conf_E = 1 / min(CV_E)
   └─ conf_O = 1 / min(CV_O)

5. Fuse Dual Volumes
   ├─ Consistency check: |depth_E - depth_O| < threshold
   ├─ If consistent: depth = (depth_E + depth_O) / 2
   ├─ If inconsistent: depth = depth with lower cost
   └─ Confidence: combined from both blocks

6. Save Results
   ├─ depth.npy (raw depth)
   ├─ confidence.npy (confidence)
   ├─ depth_vis.png (visualization)
   └─ confidence_vis.png (visualization)
```

### Cost Volume Structure

```
Spherical Cost Volume: (H, W, D)
  H: Height of equirectangular grid (e.g., 256)
  W: Width of equirectangular grid (e.g., 512)
  D: Number of depth planes (e.g., 64)

For each pixel (θ, φ):
  - Stores matching cost at D different depths
  - Depth hypothesis: r ∈ [depth_min, depth_max]
  - Cost represents photometric consistency
```

### Coordinate Systems

- **World Frame**: Rig center origin, Y-up
- **Spherical**: (θ, φ) longitude-latitude
- **Equirectangular**: (x, y) pixel coordinates
- **Depth**: Radial distance from rig center (meters)

### Memory Requirements

For resolution 512×256 with 128 depth planes:

- Single cost volume: 512 × 256 × 128 × 4 bytes ≈ **64 MB**
- Dual cost volumes: ≈ **128 MB**
- Peak memory (with temporaries): ≈ **500 MB - 1 GB**

Adjust `--num-depths` or resolution if memory is limited.

## Performance

Typical processing time per frame (CPU):

| Component                  | Time     | Percentage |
|----------------------------|----------|------------|
| Image loading             | ~0.5s    | ~1%        |
| Even cost volume          | ~60-120s | ~45%       |
| Odd cost volume           | ~60-120s | ~45%       |
| Fusion                    | ~1-2s    | ~1%        |
| Visualization & saving    | ~2-3s    | ~2%        |
| **Total**                 | **~2-5 min** | **100%** |

**Factors affecting speed:**
- Resolution: Higher → slower (quadratic)
- Number of depth planes: More → slower (linear)
- Cost metric: Census > NCC > SAD
- Image resolution: 4000×3000 takes longer to sample

**Optimization opportunities:**
- GPU acceleration (PyTorch CUDA)
- Parallel depth plane processing
- Multi-frame batch processing
- Coarse-to-fine refinement

## Troubleshooting

### Issue: Noisy depth map

**Solutions:**
1. Increase number of depth planes: `--num-depths 128`
2. Use probabilistic fusion: `--fusion-method probabilistic`
3. Apply post-processing smoothing
4. Check camera calibration quality

### Issue: Missing depth in some regions

**Causes:**
- Regions outside all camera FOVs
- Low texture areas (uniform surfaces)
- Occlusions in both blocks

**Solutions:**
1. Check coverage with visualizer first
2. Adjust depth range to scene
3. Use confidence map to filter invalid regions

### Issue: Depth inversion (far appears close)

**Causes:**
- Incorrect camera rig calibration
- Wrong coordinate system convention

**Solutions:**
1. Verify camera poses in config.yaml
2. Check that rig center is at origin
3. Ensure depth_min < scene distance

### Issue: Out of memory

**Solutions:**
1. Reduce resolution: `--equirect-height 128 --equirect-width 256`
2. Fewer depth planes: `--num-depths 32`
3. Process frames one at a time (already default)

### Issue: Very slow processing

**Solutions:**
1. Use SAD metric: `--cost-metric sad` (faster than Census)
2. Reduce resolution
3. Consider GPU version (future work)

## Integration with NeRF/3D Reconstruction

The depth maps can be used for:

1. **NeRF Initialization**
   - Use depth + confidence for ray sampling
   - Initialize density field from depth

2. **Point Cloud Generation**
   ```python
   import numpy as np

   # Load depth and confidence
   depth = np.load('00001_depth.npy')
   conf = np.load('00001_confidence.npy')

   # Filter by confidence
   valid_mask = conf > threshold

   # Convert to 3D points (example)
   # (You'll need to implement proper equirectangular → 3D conversion)
   ```

3. **Mesh Reconstruction**
   - TSDF fusion from multiple views
   - Poisson surface reconstruction
   - Screened Poisson with confidence weights

## Future Improvements

- [ ] GPU acceleration
- [ ] Coarse-to-fine depth refinement
- [ ] Temporal consistency for video
- [ ] Semi-global matching (SGM) aggregation
- [ ] Learning-based cost volume filtering
- [ ] Multi-scale cost volume
- [ ] Adaptive depth sampling
- [ ] Explicit occlusion handling

## References

1. **OmniMVS Paper:**
   ```
   End-to-End Learning for Omnidirectional Stereo Matching with Uncertainty Prior
   Won et al., IEEE TPAMI 2020
   ```

2. **Multi-View Stereo:**
   - Hirschmuller, SGM (PAMI 2008)
   - Schonberger & Frahm, Structure-from-Motion (CVPR 2016)

3. **Omnidirectional Vision:**
   - Scaramuzza, OcamCalib (IROS 2006)

## License

Based on OmniMVS, licensed under GNU GPL v3.0.

## Contact

For questions or issues, please refer to the main OmniMVS repository or create an issue in your project repository.

---

**Happy depth estimation!** 📏🎥
