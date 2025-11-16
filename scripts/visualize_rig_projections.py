#!/usr/bin/env python3
"""
Visualize Omnidirectional Rig Projections

This script reads a 4-camera fisheye rig dataset and creates equirectangular
projections for each camera, then outputs a comprehensive visualization showing
all input images and their corresponding spherical projections.

Author: Based on OmniMVS codebase
Usage: python visualize_rig_projections.py <dataset_name> [options]
"""

import os
import os.path as osp
import sys
import argparse as argparse_lib
import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict as Edict

# Add parent directory to path for utils
sys.path.insert(0, osp.join(osp.dirname(__file__), '..'))

# Import utilities from omnimvs
from utils.common import *
from utils.array_utils import *
from utils.geometry import *
from utils.log import *
from utils.ocam import *
from utils.image import *
import utils.dbhelper


def makeSphericalRays(equirect_size: (int, int),
                      phi_deg: float, phi2_deg=-1.0) -> np.ndarray:
    """
    Create 3D ray directions for each pixel in an equirectangular image.

    Args:
        equirect_size: (height, width) of equirectangular output
        phi_deg: vertical field of view in degrees (±phi_deg from equator)
        phi2_deg: alternative vertical FOV specification (default: -1.0 to disable)

    Returns:
        rays: 3xN array of normalized 3D directions in world coordinates
    """
    h, w = equirect_size
    xs, ys = np.meshgrid(range(w), range(h))  # row major
    w_2, h_2 = w / 2.0, (h - 1) / 2.0

    # Map pixel coordinates to spherical angles
    xs = (xs - w_2) / w_2 * np.pi + (np.pi / 2.0)  # theta: horizontal angle

    if phi2_deg > 0.0:
        med = np.deg2rad(sum(phi2_deg - phi_deg) / 2.0)
        med2 = np.deg2rad((phi2_deg + phi_deg) / 2.0)
        ys = (ys - h_2) / h_2 * med2 - med
    else:
        ys = (ys - h_2) / h_2 * np.deg2rad(phi_deg)  # phi: vertical angle

    # Convert spherical to Cartesian coordinates
    X = -np.cos(ys) * np.cos(xs)
    Y = np.sin(ys)
    Z = np.cos(ys) * np.sin(xs)

    rays = np.concatenate((np.reshape(X, [1, -1]),
                          np.reshape(Y, [1, -1]),
                          np.reshape(Z, [1, -1]))).astype(np.float64)
    return rays


def projectFisheyeToEquirect(image: np.ndarray,
                             ocam_model: OcamModel,
                             equirect_size: (int, int),
                             phi_deg: float,
                             phi2_deg: float = -1.0,
                             reference_depth: float = 1.0) -> np.ndarray:
    """
    Project a single fisheye camera image to equirectangular coordinates.

    Args:
        image: Input fisheye image (H x W or H x W x C)
        ocam_model: Omnidirectional camera calibration model
        equirect_size: Target (height, width) for equirectangular output
        phi_deg: Vertical FOV in degrees
        phi2_deg: Alternative vertical FOV specification
        reference_depth: Reference depth for ray projection (meters)

    Returns:
        equirect_image: Projected equirectangular image
    """
    h, w = equirect_size

    # Generate spherical rays for equirectangular grid
    rays = makeSphericalRays(equirect_size, phi_deg, phi2_deg)

    # Scale rays by reference depth (critical for multi-camera rigs!)
    # Without this, rays don't properly intersect with off-center cameras
    pts = reference_depth * rays

    # Transform rays from world to camera coordinate system
    P = applyTransform(ocam_model.rig2cam, pts)

    # Project 3D rays to fisheye pixel coordinates
    p, theta = ocam_model.rayToPixel(P, out_theta=True)

    # Convert pixel coordinates to normalized grid [-1, 1] for sampling
    grid = pixelToGrid(p, equirect_size,
                      (ocam_model.height, ocam_model.width))

    # Sample the input image at the computed grid locations
    # Handle both grayscale and RGB images
    if len(image.shape) == 2:
        # Grayscale: add channel dimension
        image_tensor = torch.tensor(image).float().unsqueeze(0).unsqueeze(0)
    else:
        # RGB: transpose to CxHxW and add batch dimension
        image_tensor = torch.tensor(image).float().permute(2, 0, 1).unsqueeze(0)

    grid_tensor = torch.tensor(grid).float().unsqueeze(0)

    # Perform bilinear interpolation
    equirect_image = F.grid_sample(image_tensor, grid_tensor,
                                   mode='bilinear',
                                   align_corners=True,
                                   padding_mode='zeros')

    # Convert back to numpy and remove batch dimension
    equirect_image = equirect_image.squeeze(0).numpy()

    # Transpose back to HxWxC for RGB
    if len(image.shape) == 3:
        equirect_image = equirect_image.transpose(1, 2, 0)
    else:
        equirect_image = equirect_image.squeeze(0)

    # Mask out-of-FOV regions (where rays don't intersect camera FOV)
    valid_mask = (theta <= ocam_model.max_theta).reshape(equirect_size)
    valid_count = np.sum(valid_mask)
    total_pixels = equirect_size[0] * equirect_size[1]

    LOG_INFO(f'    Valid projection pixels: {valid_count}/{total_pixels} ({100*valid_count/total_pixels:.1f}%)')
    LOG_INFO(f'    Max theta: {np.rad2deg(ocam_model.max_theta):.1f}°, Actual max: {np.rad2deg(theta.max()):.1f}°')

    if valid_count == 0:
        LOG_WARNING(f'    WARNING: No valid pixels in projection! Check camera calibration.')

    if len(image.shape) == 3:
        valid_mask = valid_mask[..., np.newaxis]

    equirect_image = equirect_image * valid_mask

    return equirect_image.astype(image.dtype)


class RigVisualizer:
    """
    Visualizer for omnidirectional camera rig projections.
    """

    def __init__(self, dbname: str, db_root='./data', **kwargs):
        """
        Initialize the rig visualizer.

        Args:
            dbname: Name of the dataset
            db_root: Root directory containing datasets
            **kwargs: Optional parameters to override defaults
        """
        self.dbname = dbname.lower()
        self.db_path = osp.join(db_root, self.dbname)

        # Default options
        opts = Edict()
        opts.img_fmt = 'cam%d/%05d.png'  # [cam_idx, fidx]
        opts.equirect_size = [160, 640]  # Height x Width
        opts.phi_deg = 45.0  # Vertical FOV: ±45° from equator
        opts.phi2_deg = -1.0  # Disabled by default
        opts.max_fov = 220.0  # Maximum FOV of fisheye cameras
        opts.start = 1
        opts.step = 1
        opts.end = 1000
        opts.use_rgb = True  # Output RGB visualizations

        # Update with user-provided options
        for key, value in kwargs.items():
            if hasattr(opts, key):
                opts[key] = value

        # Load camera calibrations from config.yaml
        opts, self.ocams = utils.dbhelper.loadDBConfigs(
            self.dbname, self.db_path, opts)

        self.opts = opts
        self.num_cameras = len(self.ocams)
        self.equirect_size = tuple(opts.equirect_size)
        self.phi_deg = opts.phi_deg
        self.phi2_deg = opts.phi2_deg
        self.skip_mask = kwargs.get('skip_mask', False)

        # Auto-detect reference depth from config or use provided value
        # Priority: 1) explicit reference_depth kwarg, 2) config file, 3) default
        if hasattr(opts, 'omnimvs_sweep_min_depth'):
            self.reference_depth = opts.omnimvs_sweep_min_depth
            LOG_INFO(f'  Using omnimvs_sweep_min_depth from config: {self.reference_depth}m')
        else:
            self.reference_depth = 2.0  # Fallback default

        # Override with explicit command-line argument if provided
        if 'reference_depth' in kwargs and kwargs['reference_depth'] is not None:
            # Only override if it's different from default (user explicitly set it)
            provided_depth = kwargs['reference_depth']
            if provided_depth != 2.0 or not hasattr(opts, 'omnimvs_sweep_min_depth'):
                self.reference_depth = provided_depth
                LOG_INFO(f'  Overriding with command-line reference depth: {self.reference_depth}m')

        LOG_INFO(f'Initialized RigVisualizer for dataset: {dbname}')
        LOG_INFO(f'  Equirectangular size: {self.equirect_size}')
        LOG_INFO(f'  Vertical FOV: ±{self.phi_deg}°')
        LOG_INFO(f'  Number of cameras: {self.num_cameras}')
        LOG_INFO(f'  Reference depth: {self.reference_depth}m')
        if self.skip_mask:
            LOG_INFO(f'  Skip mask: ENABLED')

    def loadImages(self, frame_idx: int) -> list:
        """
        Load raw images from all cameras for a given frame.

        Args:
            frame_idx: Frame index to load

        Returns:
            List of N images (as numpy arrays), where N is the number of cameras
        """
        images = []
        for i in range(self.num_cameras):
            file_path = osp.join(self.db_path,
                               self.opts.img_fmt % (i + 1, frame_idx))

            if not osp.exists(file_path):
                LOG_ERROR(f'Image not found: {file_path}')
                sys.exit(1)

            img = readImage(file_path)
            LOG_INFO(f'  Loaded cam{i+1}: {img.shape}, dtype={img.dtype}, min={img.min()}, max={img.max()}')

            # Apply invalid mask (mask out regions outside camera FOV)
            if self.ocams[i].invalid_mask is not None and not self.skip_mask:
                mask_shape = self.ocams[i].invalid_mask.shape
                img_shape = img.shape[:2]
                LOG_INFO(f'    Mask shape: {mask_shape}, Image shape: {img_shape}')

                # Check if mask matches image dimensions
                if mask_shape != img_shape:
                    LOG_WARNING(f'    WARNING: Mask size mismatch! Skipping mask application.')
                    LOG_WARNING(f'    Expected: {img_shape}, Got: {mask_shape}')
                else:
                    invalid_count = np.sum(self.ocams[i].invalid_mask)
                    total_pixels = mask_shape[0] * mask_shape[1]
                    LOG_INFO(f'    Invalid pixels: {invalid_count}/{total_pixels} ({100*invalid_count/total_pixels:.1f}%)')

                    if len(img.shape) == 3:
                        mask_3d = self.ocams[i].invalid_mask[..., np.newaxis]
                        img[mask_3d.repeat(3, axis=2)] = 0
                    else:
                        img[self.ocams[i].invalid_mask] = 0
            elif self.skip_mask:
                LOG_INFO(f'    Skipping mask application (--skip-mask enabled)')

            images.append(img)

        return images

    def projectAllCameras(self, images: list) -> list:
        """
        Project all camera images to equirectangular coordinates.

        Args:
            images: List of N fisheye images

        Returns:
            List of N equirectangular projections
        """
        projections = []

        for i, img in enumerate(images):
            LOG_INFO(f'  Projecting camera {i+1}/{self.num_cameras}...')
            equirect = projectFisheyeToEquirect(
                img,
                self.ocams[i],
                self.equirect_size,
                self.phi_deg,
                self.phi2_deg,
                self.reference_depth
            )
            projections.append(equirect)

        return projections

    def combineCamerasToEquirect(self, images: list, camera_indices: list,
                                  blend_mode: str = 'paste') -> np.ndarray:
        """
        Combine multiple cameras into a single equirectangular image.

        Args:
            images: List of all camera images
            camera_indices: Indices of cameras to combine (0-based)
            blend_mode: 'paste' (last-write-wins, default) or 'average' (blend overlaps)

        Returns:
            Combined equirectangular image
        """
        h, w = self.equirect_size

        # Determine number of channels from first image
        first_img = images[camera_indices[0]]
        if len(first_img.shape) == 3:
            num_channels = first_img.shape[2]
            if blend_mode == 'average':
                equirect_sum = np.zeros((h, w, num_channels), dtype=np.float32)
            else:
                equirect_combined = np.zeros((h, w, num_channels), dtype=images[0].dtype)
        else:
            num_channels = 1
            if blend_mode == 'average':
                equirect_sum = np.zeros((h, w), dtype=np.float32)
            else:
                equirect_combined = np.zeros((h, w), dtype=images[0].dtype)

        valid_count = np.zeros((h, w), dtype=np.float32)

        LOG_INFO(f'  Combining {len(camera_indices)} cameras: {[i+1 for i in camera_indices]} (mode: {blend_mode})')

        for cam_idx in camera_indices:
            LOG_INFO(f'    Processing camera {cam_idx+1}...')

            # Generate spherical rays for equirectangular grid
            rays = makeSphericalRays(self.equirect_size, self.phi_deg, self.phi2_deg)

            # Scale rays by reference depth
            pts = self.reference_depth * rays

            # Transform rays from world to camera coordinate system
            P = applyTransform(self.ocams[cam_idx].rig2cam, pts)

            # Project 3D rays to fisheye pixel coordinates
            p, theta = self.ocams[cam_idx].rayToPixel(P, out_theta=True)

            # Convert pixel coordinates to normalized grid [-1, 1] for sampling
            grid = pixelToGrid(p, self.equirect_size,
                              (self.ocams[cam_idx].height, self.ocams[cam_idx].width))

            # Sample the input image
            img = images[cam_idx]
            if len(img.shape) == 2:
                img_tensor = torch.tensor(img).float().unsqueeze(0).unsqueeze(0)
            else:
                img_tensor = torch.tensor(img).float().permute(2, 0, 1).unsqueeze(0)

            grid_tensor = torch.tensor(grid).float().unsqueeze(0)

            equirect_cam = F.grid_sample(img_tensor, grid_tensor,
                                         mode='bilinear',
                                         align_corners=True,
                                         padding_mode='zeros')

            equirect_cam = equirect_cam.squeeze(0).numpy()

            if len(img.shape) == 3:
                equirect_cam = equirect_cam.transpose(1, 2, 0)
            else:
                equirect_cam = equirect_cam.squeeze(0)

            # Create comprehensive valid mask combining:
            # 1. FOV constraint (rays within camera's max_theta)
            # 2. Image bounds constraint (pixels within actual image dimensions)
            # 3. Invalid mask from camera calibration

            # FOV constraint
            fov_valid = (theta <= self.ocams[cam_idx].max_theta).reshape(self.equirect_size)

            # Image bounds constraint: check if pixel coordinates are within image bounds
            p_x = p[0, :].reshape(self.equirect_size)  # x coordinates
            p_y = p[1, :].reshape(self.equirect_size)  # y coordinates

            img_h, img_w = self.ocams[cam_idx].height, self.ocams[cam_idx].width
            bounds_valid = (p_x >= 0) & (p_x < img_w) & (p_y >= 0) & (p_y < img_h)

            # Invalid mask constraint: sample the camera's invalid mask at projected pixel locations
            # Use nearest neighbor sampling (round pixel coordinates)
            mask_valid = np.ones(self.equirect_size, dtype=bool)
            px_int = np.round(p_x).astype(int)
            py_int = np.round(p_y).astype(int)

            # Only sample where bounds are valid
            valid_indices = np.where(bounds_valid)
            for i, j in zip(valid_indices[0], valid_indices[1]):
                px = px_int[i, j]
                py = py_int[i, j]
                # Double-check bounds after rounding
                if 0 <= px < img_w and 0 <= py < img_h:
                    # invalid_mask is True for invalid pixels, so invert it
                    mask_valid[i, j] = not self.ocams[cam_idx].invalid_mask[py, px]
                else:
                    mask_valid[i, j] = False

            # Combine all validity constraints
            valid_mask = fov_valid & bounds_valid & mask_valid

            if blend_mode == 'paste':
                # Paste mode: last-write-wins (faster, no blending)
                if num_channels > 1:
                    valid_mask_3d = valid_mask[..., np.newaxis]
                    equirect_combined[valid_mask_3d.repeat(num_channels, axis=2)] = \
                        equirect_cam[valid_mask_3d.repeat(num_channels, axis=2)]
                else:
                    equirect_combined[valid_mask] = equirect_cam[valid_mask]
            else:
                # Average mode: accumulate for blending
                if num_channels > 1:
                    valid_mask_3d = valid_mask[..., np.newaxis]
                    equirect_sum += equirect_cam * valid_mask_3d
                else:
                    equirect_sum += equirect_cam * valid_mask

            valid_count += valid_mask.astype(np.float32)

        # Finalize based on blend mode
        if blend_mode == 'paste':
            combined = equirect_combined
        else:
            # Average overlapping regions
            if num_channels > 1:
                valid_count_3d = valid_count[..., np.newaxis]
                valid_count_3d[valid_count_3d == 0] = 1  # Avoid division by zero
                combined = equirect_sum / valid_count_3d
            else:
                valid_count[valid_count == 0] = 1  # Avoid division by zero
                combined = equirect_sum / valid_count
            # Convert back to original dtype
            combined = combined.astype(images[0].dtype)

        valid_pixels = valid_count > 0
        coverage = np.sum(valid_pixels) / (h * w) * 100
        LOG_INFO(f'    Combined coverage: {coverage:.1f}%')

        return combined

    def createVisualization(self, images: list, projections: list) -> np.ndarray:
        """
        Create a comprehensive visualization showing input images and projections.

        Layout adapts to number of cameras:
        - 2 cameras: Single row layout
        - 3-4 cameras: 2x2 grid layout
        - 5-6 cameras: 2x3 grid layout
        - 7-8 cameras: 2x4 grid layout
        - etc.

        Args:
            images: List of N input fisheye images
            projections: List of N equirectangular projections

        Returns:
            Composite visualization image (inputs | projections)
        """
        # Convert all images to RGB if needed
        images_rgb = []
        for img in images:
            if len(img.shape) == 2:
                img_rgb = np.stack([img, img, img], axis=2)
            else:
                img_rgb = img
            images_rgb.append(img_rgb)

        projections_rgb = []
        for proj in projections:
            if len(proj.shape) == 2:
                proj_rgb = np.stack([proj, proj, proj], axis=2)
            else:
                proj_rgb = proj
            projections_rgb.append(proj_rgb)

        # Determine grid layout: aim for 2 rows, adjust columns as needed
        num_rows = 2
        num_cols = int(np.ceil(self.num_cameras / num_rows))

        # Resize input images to match projection height
        h_proj, w_proj = self.equirect_size

        # Calculate scaling to fit cameras in grid at projection height
        cam_h, cam_w = images_rgb[0].shape[:2]
        scale = h_proj / cam_h
        new_cam_h = h_proj
        new_cam_w = int(cam_w * scale)

        images_resized = []
        for img in images_rgb:
            img_resized = imresize(img, (new_cam_h, new_cam_w),
                                  preserve_range=True)
            images_resized.append(img_resized.astype(np.uint8))

        # Arrange inputs in grid
        input_rows = []
        for row in range(num_rows):
            row_images = []
            for col in range(num_cols):
                cam_idx = row * num_cols + col
                if cam_idx < self.num_cameras:
                    row_images.append(images_resized[cam_idx])
                else:
                    # Pad with black image if we don't have enough cameras
                    blank = np.zeros_like(images_resized[0])
                    row_images.append(blank)
            input_rows.append(np.concatenate(row_images, axis=1))
        input_panel = np.concatenate(input_rows, axis=0)

        # Arrange projections in same grid layout
        proj_rows = []
        for row in range(num_rows):
            row_projs = []
            for col in range(num_cols):
                cam_idx = row * num_cols + col
                if cam_idx < self.num_cameras:
                    row_projs.append(projections_rgb[cam_idx])
                else:
                    # Pad with black image if we don't have enough cameras
                    blank = np.zeros((h_proj, w_proj, 3), dtype=np.uint8)
                    row_projs.append(blank)
            proj_rows.append(np.concatenate(row_projs, axis=1))
        proj_panel = np.concatenate(proj_rows, axis=0)

        # Add vertical separator
        separator = np.ones((proj_panel.shape[0], 20, 3), dtype=np.uint8) * 128

        # Combine horizontally: inputs | separator | projections
        visualization = np.concatenate([input_panel, separator, proj_panel], axis=1)

        return visualization

    def processFrame(self, frame_idx: int, output_dir: str = './results',
                     combine_cameras: bool = False,
                     reference_indices: list = None,
                     target_indices: list = None,
                     blend_mode: str = 'paste'):
        """
        Process a single frame: load images, project, and save visualization.

        Args:
            frame_idx: Frame index to process
            output_dir: Directory to save results
            combine_cameras: If True, combine camera subsets into reference/target
            reference_indices: Camera indices for reference (0-based)
            target_indices: Camera indices for target (0-based)
            blend_mode: 'paste' (last-write-wins) or 'average' (blend overlaps)
        """
        LOG_INFO(f'\n=== Processing frame {frame_idx:05d} ===')

        # Create output directory
        out_path = osp.join(output_dir, self.dbname)
        os.makedirs(out_path, exist_ok=True)

        # Load input images
        LOG_INFO('Loading images...')
        images = self.loadImages(frame_idx)

        if combine_cameras:
            # Combined mode: create reference and target equirectangular images
            LOG_INFO('Creating combined reference equirectangular...')
            reference_equirect = self.combineCamerasToEquirect(images, reference_indices, blend_mode)

            LOG_INFO('Creating combined target equirectangular...')
            target_equirect = self.combineCamerasToEquirect(images, target_indices, blend_mode)

            # Save combined outputs
            ref_path = osp.join(out_path, f'{frame_idx:05d}_reference.png')
            writeImage(reference_equirect, ref_path)
            LOG_INFO(f'  Saved reference: {ref_path}')

            tgt_path = osp.join(out_path, f'{frame_idx:05d}_target.png')
            writeImage(target_equirect, tgt_path)
            LOG_INFO(f'  Saved target: {tgt_path}')

            # Create side-by-side visualization
            LOG_INFO('Creating side-by-side visualization...')
            if len(reference_equirect.shape) == 2:
                ref_rgb = np.stack([reference_equirect] * 3, axis=2)
                tgt_rgb = np.stack([target_equirect] * 3, axis=2)
            else:
                ref_rgb = reference_equirect
                tgt_rgb = target_equirect

            separator = np.ones((ref_rgb.shape[0], 20, 3), dtype=np.uint8) * 128
            vis = np.concatenate([ref_rgb, separator, tgt_rgb], axis=1)

            vis_path = osp.join(out_path, f'{frame_idx:05d}_combined_visualization.png')
            writeImage(vis, vis_path)
            LOG_INFO(f'  Saved combined visualization: {vis_path}')

        else:
            # Standard mode: project all cameras individually
            LOG_INFO('Projecting to equirectangular...')
            projections = self.projectAllCameras(images)

            # Create visualization
            LOG_INFO('Creating visualization...')
            vis = self.createVisualization(images, projections)

            # Save outputs
            vis_path = osp.join(out_path, f'{frame_idx:05d}_visualization.png')
            writeImage(vis, vis_path)
            LOG_INFO(f'  Saved visualization: {vis_path}')

            # Optionally save individual projections
            for i, proj in enumerate(projections):
                proj_path = osp.join(out_path, f'{frame_idx:05d}_cam{i+1}_equirect.png')
                writeImage(proj, proj_path)
                LOG_INFO(f'  Saved projection cam{i+1}: {proj_path}')

        LOG_INFO(f'✓ Frame {frame_idx:05d} complete!\n')


def main():
    """
    Main entry point for the rig projection visualizer.
    """
    parser = argparse_lib.ArgumentParser(
        description='Visualize omnidirectional camera rig projections',
        formatter_class=argparse_lib.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard mode - project all cameras individually
  python visualize_rig_projections.py itbt_sample
  python visualize_rig_projections.py sunny_single --frame 1
  python visualize_rig_projections.py itbt_sample --equirect-height 320 --equirect-width 1280

  # Combined mode - merge camera subsets into reference/target (default: paste mode)
  python visualize_rig_projections.py itbt_sample --combine-cameras --frame 1
  python visualize_rig_projections.py insta_raoir --combine-cameras --reference-cams "0,2,4" --target-cams "1,3,5"

  # Combined mode with averaging (blends overlapping regions)
  python visualize_rig_projections.py itbt_sample --combine-cameras --blend-mode average --frame 1
        """
    )

    parser.add_argument('dataset', type=str,
                       help='Dataset name (e.g., itbt_sample, sunny_single)')
    parser.add_argument('--frame', type=int, default=None,
                       help='Specific frame index to process (default: process all)')
    parser.add_argument('--start', type=int, default=1,
                       help='Start frame index (default: 1)')
    parser.add_argument('--end', type=int, default=None,
                       help='End frame index (default: auto-detect)')
    parser.add_argument('--step', type=int, default=1,
                       help='Frame step size (default: 1)')
    parser.add_argument('--equirect-height', type=int, default=256,
                       help='Equirectangular output height (default: 256)')
    parser.add_argument('--equirect-width', type=int, default=512,
                       help='Equirectangular output width (default: 512, maintains 2:1 aspect ratio)')
    parser.add_argument('--phi-deg', type=float, default=90.0,
                       help='Vertical FOV in degrees from equator (default: 90, for full ±90° = 180° total)')
    parser.add_argument('--db-root', type=str, default='./data',
                       help='Root directory containing datasets (default: ./data)')
    parser.add_argument('--output-dir', type=str, default='./results',
                       help='Output directory for results (default: ./results)')
    parser.add_argument('--skip-mask', action='store_true',
                       help='Skip applying invalid mask (useful for debugging)')
    parser.add_argument('--reference-depth', type=float, default=2.0,
                       help='Reference depth for projection in meters (default: 2.0)')
    parser.add_argument('--combine-cameras', action='store_true',
                       help='Combine camera subsets into reference/target equirectangular images')
    parser.add_argument('--reference-cams', type=str, default=None,
                       help='Comma-separated camera indices for reference (e.g., "0,2,4"). Default: even indices')
    parser.add_argument('--target-cams', type=str, default=None,
                       help='Comma-separated camera indices for target (e.g., "1,3,5"). Default: odd indices')
    parser.add_argument('--blend-mode', type=str, default='paste', choices=['paste', 'average'],
                       help='Blending mode for combined cameras: paste (default, last-write-wins) or average (blend overlaps)')

    args = parser.parse_args()

    # Validate equirectangular aspect ratio (should be 2:1 for proper lat/lon representation)
    aspect_ratio = args.equirect_width / args.equirect_height
    if abs(aspect_ratio - 2.0) > 0.01:  # Allow small floating point tolerance
        LOG_WARNING(f'WARNING: Equirectangular aspect ratio is {aspect_ratio:.2f}:1 (not 2:1)')
        LOG_WARNING(f'  For proper spherical representation, width should be 2× height')
        LOG_WARNING(f'  Current: {args.equirect_width}×{args.equirect_height}')
        LOG_WARNING(f'  Suggested: {args.equirect_height*2}×{args.equirect_height} or {args.equirect_width//2}×{args.equirect_width}')

    # Initialize visualizer
    visualizer = RigVisualizer(
        args.dataset,
        db_root=args.db_root,
        equirect_size=[args.equirect_height, args.equirect_width],
        phi_deg=args.phi_deg,
        skip_mask=args.skip_mask,
        reference_depth=args.reference_depth
    )

    # Determine frames to process
    if args.frame is not None:
        frames = [args.frame]
    else:
        start = args.start
        end = args.end if args.end is not None else visualizer.opts.end
        step = args.step
        frames = list(range(start, end + 1, step))

    # Parse camera indices for combined mode
    reference_indices = None
    target_indices = None

    if args.combine_cameras:
        # Parse reference camera indices
        if args.reference_cams:
            reference_indices = [int(x) for x in args.reference_cams.split(',')]
        else:
            # Default: even indices (0, 2, 4, ...)
            reference_indices = list(range(0, visualizer.num_cameras, 2))

        # Parse target camera indices
        if args.target_cams:
            target_indices = [int(x) for x in args.target_cams.split(',')]
        else:
            # Default: odd indices (1, 3, 5, ...)
            target_indices = list(range(1, visualizer.num_cameras, 2))

        # Validate indices
        all_indices = set(reference_indices + target_indices)
        if max(all_indices) >= visualizer.num_cameras:
            LOG_ERROR(f'Camera index out of range. Max index: {visualizer.num_cameras - 1}')
            sys.exit(1)

        LOG_INFO(f'Combined mode enabled:')
        LOG_INFO(f'  Reference cameras: {[i+1 for i in reference_indices]} (indices: {reference_indices})')
        LOG_INFO(f'  Target cameras: {[i+1 for i in target_indices]} (indices: {target_indices})')

    # Process frames
    LOG_INFO(f'\nProcessing {len(frames)} frame(s)...\n')
    for frame_idx in frames:
        try:
            visualizer.processFrame(
                frame_idx,
                args.output_dir,
                combine_cameras=args.combine_cameras,
                reference_indices=reference_indices,
                target_indices=target_indices,
                blend_mode=args.blend_mode
            )
        except Exception as e:
            LOG_ERROR(f'Failed to process frame {frame_idx}: {e}')
            import traceback
            traceback.print_exc()
            continue

    LOG_INFO('=== All frames processed successfully! ===')


if __name__ == '__main__':
    main()
