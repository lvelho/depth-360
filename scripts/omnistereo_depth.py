#!/usr/bin/env python3
"""
Omnidirectional Multi-View Stereo Depth Estimation for Insta360 Pro 2

Implements dual-group spherical cost volume aggregation with:
- Even-camera block (C0, C2, C4)
- Odd-camera block (C1, C3, C5)
- Cross-block consistency checking
- Robust depth fusion with confidence estimation

Author: Based on OmniMVS codebase
"""

import os
import os.path as osp
import sys
import argparse as argparse_lib
import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict as Edict
from typing import Tuple, List, Optional
import time

# Add parent directory to path for utils
sys.path.insert(0, osp.join(osp.dirname(__file__), '..'))

# Import utilities from omnimvs
from utils.common import *
from utils.array_utils import *
from utils.log import *
from utils.image import *
from utils.ocam import *
from utils.geometry import *
import utils.dbhelper

# Import helper functions from visualize_rig_projections
from scripts.visualize_rig_projections import makeSphericalRays


class SphericalCostVolume:
    """
    Spherical cost volume for omnidirectional multi-view stereo.

    Represents matching costs over the full sphere at multiple depth hypotheses.
    """

    def __init__(self, equirect_size: Tuple[int, int], depth_range: np.ndarray):
        """
        Initialize spherical cost volume.

        Args:
            equirect_size: (height, width) of equirectangular representation
            depth_range: Array of depth hypotheses (radii from rig center)
        """
        self.h, self.w = equirect_size
        self.depth_range = depth_range
        self.num_depths = len(depth_range)

        # Cost volume: (H, W, D) where D is number of depth planes
        self.costs = np.full((self.h, self.w, self.num_depths), np.inf, dtype=np.float32)

    def update_cost(self, cost: np.ndarray, depth_idx: int):
        """Update cost at specific depth plane."""
        self.costs[:, :, depth_idx] = cost

    def get_depth_map(self, method: str = 'argmin') -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract depth map from cost volume.

        Args:
            method: 'argmin' or 'softargmin'

        Returns:
            depth_map: (H, W) depth values
            confidence: (H, W) confidence scores
        """
        if method == 'argmin':
            # Winner-take-all
            depth_indices = np.argmin(self.costs, axis=2)
            depth_map = self.depth_range[depth_indices]

            # Confidence: inverse of minimum cost
            min_costs = np.min(self.costs, axis=2)
            confidence = 1.0 / (min_costs + 1e-6)

        elif method == 'softargmin':
            # Soft argmin with temperature
            temperature = 1.0
            probs = np.exp(-self.costs / temperature)
            probs = probs / (np.sum(probs, axis=2, keepdims=True) + 1e-8)

            # Weighted average of depths
            depth_map = np.sum(probs * self.depth_range[None, None, :], axis=2)

            # Confidence: entropy-based
            entropy = -np.sum(probs * np.log(probs + 1e-8), axis=2)
            confidence = 1.0 / (entropy + 1.0)
        else:
            raise ValueError(f"Unknown method: {method}")

        return depth_map, confidence


class OmniStereoDepth:
    """
    Omnidirectional stereo depth estimation for Insta360 Pro 2 rig.

    Implements dual-block cost volume aggregation:
    - Even cameras: {0, 2, 4}
    - Odd cameras: {1, 3, 5}
    """

    def __init__(self, dbname: str, db_root: str = './data', **kwargs):
        """
        Initialize depth estimator.

        Args:
            dbname: Dataset name
            db_root: Root directory containing datasets
            **kwargs: Additional options
        """
        self.dbname = dbname
        self.db_path = osp.join(db_root, dbname)

        if not osp.exists(self.db_path):
            LOG_ERROR(f'Dataset not found: {self.db_path}')
            sys.exit(1)

        # Default parameters
        opts = Edict()
        opts.equirect_size = kwargs.get('equirect_size', [256, 512])
        opts.phi_deg = kwargs.get('phi_deg', 90.0)
        opts.phi2_deg = kwargs.get('phi2_deg', -1.0)

        # Override with config values
        for key, value in kwargs.items():
            if hasattr(opts, key):
                opts[key] = value

        # Load camera calibrations
        opts, self.ocams = utils.dbhelper.loadDBConfigs(dbname, self.db_path, opts)

        self.opts = opts
        self.num_cameras = len(self.ocams)
        self.equirect_size = tuple(opts.equirect_size)
        self.phi_deg = opts.phi_deg
        self.phi2_deg = opts.phi2_deg

        # Define camera groups
        self.even_cameras = [0, 2, 4]  # Even block
        self.odd_cameras = [1, 3, 5]   # Odd block

        # Depth range
        self.depth_min = kwargs.get('depth_min', opts.omnimvs_sweep_min_depth if hasattr(opts, 'omnimvs_sweep_min_depth') else 5.0)
        self.depth_max = kwargs.get('depth_max', 100.0)
        self.num_depths = kwargs.get('num_depths', 64)
        self.depth_range = np.linspace(self.depth_min, self.depth_max, self.num_depths)

        # Matching parameters
        self.patch_size = kwargs.get('patch_size', 5)
        self.cost_metric = kwargs.get('cost_metric', 'census')  # 'census', 'sad', 'ncc'

        LOG_INFO(f'Initialized OmniStereoDepth for dataset: {dbname}')
        LOG_INFO(f'  Equirectangular size: {self.equirect_size}')
        LOG_INFO(f'  Vertical FOV: ±{self.phi_deg}°')
        LOG_INFO(f'  Number of cameras: {self.num_cameras}')
        LOG_INFO(f'  Depth range: [{self.depth_min:.1f}, {self.depth_max:.1f}] with {self.num_depths} planes')
        LOG_INFO(f'  Even cameras: {[i+1 for i in self.even_cameras]}')
        LOG_INFO(f'  Odd cameras: {[i+1 for i in self.odd_cameras]}')

    def load_images(self, frame_idx: int) -> List[np.ndarray]:
        """Load all camera images for a frame."""
        images = []
        for i in range(self.num_cameras):
            file_path = osp.join(self.db_path, self.opts.img_fmt % (i + 1, frame_idx))

            if not osp.exists(file_path):
                LOG_ERROR(f'Image not found: {file_path}')
                sys.exit(1)

            img = readImage(file_path)
            LOG_INFO(f'  Loaded cam{i+1}: {img.shape}, dtype={img.dtype}')
            images.append(img)

        return images

    def compute_census_transform(self, img: np.ndarray, patch_size: int = 5) -> np.ndarray:
        """
        Compute Census transform for robust matching.

        Args:
            img: Input image (H, W) or (H, W, 3)
            patch_size: Census patch size (must be odd)

        Returns:
            census: Census binary descriptor
        """
        if len(img.shape) == 3:
            img = np.mean(img, axis=2).astype(np.float32)
        else:
            img = img.astype(np.float32)

        h, w = img.shape
        pad = patch_size // 2
        img_padded = np.pad(img, pad, mode='reflect')

        # Census transform: compare each pixel with patch neighbors
        census = np.zeros((h, w), dtype=np.uint64)

        bit_idx = 0
        for dy in range(-pad, pad + 1):
            for dx in range(-pad, pad + 1):
                if dy == 0 and dx == 0:
                    continue

                shifted = img_padded[pad+dy:pad+dy+h, pad+dx:pad+dx+w]
                census |= ((img < shifted).astype(np.uint64) << bit_idx)
                bit_idx += 1

        return census

    def compute_matching_cost(self, img_ref: np.ndarray, img_tgt: np.ndarray,
                             metric: str = 'census') -> np.ndarray:
        """
        Compute pixel-wise matching cost between two images.

        Args:
            img_ref: Reference image
            img_tgt: Target image
            metric: Cost metric ('census', 'sad', 'ncc')

        Returns:
            cost: Matching cost (H, W)
        """
        h, w = img_ref.shape[:2]

        if metric == 'census':
            # Census transform + Hamming distance
            census_ref = self.compute_census_transform(img_ref, self.patch_size)
            census_tgt = self.compute_census_transform(img_tgt, self.patch_size)

            # Hamming distance (count different bits)
            xor = census_ref ^ census_tgt
            cost = np.zeros((h, w), dtype=np.float32)

            # Count bits
            while xor.any():
                cost += (xor & 1).astype(np.float32)
                xor >>= 1

        elif metric == 'sad':
            # Sum of Absolute Differences
            if len(img_ref.shape) == 3:
                cost = np.mean(np.abs(img_ref.astype(np.float32) - img_tgt.astype(np.float32)), axis=2)
            else:
                cost = np.abs(img_ref.astype(np.float32) - img_tgt.astype(np.float32))

        elif metric == 'ncc':
            # Normalized Cross-Correlation (inverted to cost)
            if len(img_ref.shape) == 3:
                img_ref_gray = np.mean(img_ref, axis=2).astype(np.float32)
                img_tgt_gray = np.mean(img_tgt, axis=2).astype(np.float32)
            else:
                img_ref_gray = img_ref.astype(np.float32)
                img_tgt_gray = img_tgt.astype(np.float32)

            # Normalize
            ref_norm = (img_ref_gray - np.mean(img_ref_gray)) / (np.std(img_ref_gray) + 1e-8)
            tgt_norm = (img_tgt_gray - np.mean(img_tgt_gray)) / (np.std(img_tgt_gray) + 1e-8)

            # NCC as cost (1 - correlation)
            ncc = ref_norm * tgt_norm
            cost = 1.0 - ncc
        else:
            raise ValueError(f"Unknown metric: {metric}")

        return cost

    def project_to_equirect(self, img: np.ndarray, ocam: OcamModel, depth: float) -> np.ndarray:
        """
        Project fisheye image to equirectangular at given depth.

        Args:
            img: Fisheye image
            ocam: Camera model
            depth: Depth (radius from rig center)

        Returns:
            equirect: Projected equirectangular image
        """
        # Generate spherical rays
        rays = makeSphericalRays(self.equirect_size, self.phi_deg, self.phi2_deg)

        # Scale rays by depth
        pts = depth * rays

        # Transform to camera coordinates
        P = applyTransform(ocam.rig2cam, pts)

        # Project to pixel coordinates
        p, theta = ocam.rayToPixel(P, out_theta=True)

        # Convert to normalized grid
        grid = pixelToGrid(p, self.equirect_size, (ocam.height, ocam.width))

        # Sample using PyTorch grid_sample
        if len(img.shape) == 2:
            img_tensor = torch.tensor(img).float().unsqueeze(0).unsqueeze(0)
        else:
            img_tensor = torch.tensor(img).float().permute(2, 0, 1).unsqueeze(0)

        grid_tensor = torch.tensor(grid).float().unsqueeze(0)

        equirect = F.grid_sample(img_tensor, grid_tensor,
                                 mode='bilinear',
                                 align_corners=True,
                                 padding_mode='zeros')

        equirect = equirect.squeeze(0).numpy()

        if len(img.shape) == 3:
            equirect = equirect.transpose(1, 2, 0)
        else:
            equirect = equirect.squeeze(0)

        # Create validity mask
        valid_mask = (theta <= ocam.max_theta).reshape(self.equirect_size)

        # Apply mask
        if len(img.shape) == 3:
            valid_mask = valid_mask[..., np.newaxis]

        equirect = equirect * valid_mask

        return equirect.astype(img.dtype)

    def compute_pairwise_cost_volume(self, img1: np.ndarray, img2: np.ndarray,
                                    ocam1: OcamModel, ocam2: OcamModel) -> np.ndarray:
        """
        Compute pairwise cost volume between two cameras.

        Args:
            img1, img2: Input images
            ocam1, ocam2: Camera models

        Returns:
            cost_volume: (H, W, D) cost volume
        """
        h, w = self.equirect_size
        cost_volume = np.zeros((h, w, self.num_depths), dtype=np.float32)

        LOG_INFO(f'    Computing pairwise cost volume ({ocam1.id} <-> {ocam2.id})...')

        for d_idx, depth in enumerate(self.depth_range):
            # Project both images to equirectangular at this depth
            equirect1 = self.project_to_equirect(img1, ocam1, depth)
            equirect2 = self.project_to_equirect(img2, ocam2, depth)

            # Compute matching cost
            cost = self.compute_matching_cost(equirect1, equirect2, self.cost_metric)
            cost_volume[:, :, d_idx] = cost

            if (d_idx + 1) % 10 == 0:
                LOG_INFO(f'      Processed {d_idx+1}/{self.num_depths} depth planes')

        return cost_volume

    def aggregate_group_costs(self, cost_volumes: List[np.ndarray],
                             method: str = 'median') -> np.ndarray:
        """
        Aggregate multiple pairwise cost volumes within a group.

        Args:
            cost_volumes: List of pairwise cost volumes
            method: 'median', 'mean', or 'min'

        Returns:
            aggregated: Aggregated cost volume
        """
        costs_stack = np.stack(cost_volumes, axis=0)  # (N, H, W, D)

        if method == 'median':
            # Robust to outliers
            aggregated = np.median(costs_stack, axis=0)
        elif method == 'mean':
            aggregated = np.mean(costs_stack, axis=0)
        elif method == 'min':
            # Best-of-N
            aggregated = np.min(costs_stack, axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

        return aggregated

    def build_cost_volume_for_group(self, images: List[np.ndarray],
                                   camera_indices: List[int]) -> SphericalCostVolume:
        """
        Build spherical cost volume for a camera group.

        Args:
            images: All camera images
            camera_indices: Indices of cameras in this group

        Returns:
            cost_volume: Aggregated spherical cost volume
        """
        LOG_INFO(f'  Building cost volume for cameras: {[i+1 for i in camera_indices]}')

        # Compute all pairwise cost volumes
        pairwise_costs = []

        for i in range(len(camera_indices)):
            for j in range(i + 1, len(camera_indices)):
                idx1, idx2 = camera_indices[i], camera_indices[j]

                cost_vol = self.compute_pairwise_cost_volume(
                    images[idx1], images[idx2],
                    self.ocams[idx1], self.ocams[idx2]
                )
                pairwise_costs.append(cost_vol)

        # Aggregate using median (robust to outliers)
        LOG_INFO(f'  Aggregating {len(pairwise_costs)} pairwise cost volumes...')
        aggregated_costs = self.aggregate_group_costs(pairwise_costs, method='median')

        # Create cost volume object
        cost_volume = SphericalCostVolume(self.equirect_size, self.depth_range)

        for d_idx in range(self.num_depths):
            cost_volume.update_cost(aggregated_costs[:, :, d_idx], d_idx)

        return cost_volume

    def fuse_dual_volumes(self, cv_even: SphericalCostVolume, cv_odd: SphericalCostVolume,
                         method: str = 'consistency') -> Tuple[np.ndarray, np.ndarray]:
        """
        Fuse even and odd cost volumes using cross-block consistency.

        Args:
            cv_even: Even-camera cost volume
            cv_odd: Odd-camera cost volume
            method: 'min', 'consistency', or 'probabilistic'

        Returns:
            depth_map: Fused depth map
            confidence: Confidence map
        """
        LOG_INFO(f'  Fusing dual cost volumes (method: {method})...')

        # Extract depth maps from each volume
        depth_even, conf_even = cv_even.get_depth_map('argmin')
        depth_odd, conf_odd = cv_odd.get_depth_map('argmin')

        if method == 'min':
            # Strategy A: Pointwise minimum cost
            min_cost_even = np.min(cv_even.costs, axis=2)
            min_cost_odd = np.min(cv_odd.costs, axis=2)

            # Choose depth with lower cost
            use_even = min_cost_even < min_cost_odd
            depth_map = np.where(use_even, depth_even, depth_odd)
            confidence = np.where(use_even, conf_even, conf_odd)

        elif method == 'consistency':
            # Strategy C: Cross-check consistency
            consistency_threshold = (self.depth_max - self.depth_min) / self.num_depths * 2

            depth_diff = np.abs(depth_even - depth_odd)
            consistent = depth_diff < consistency_threshold

            LOG_INFO(f'    Consistency: {np.sum(consistent)}/{consistent.size} pixels ({100*np.mean(consistent):.1f}%)')

            # For consistent pixels: average depth
            depth_map = np.where(consistent,
                                (depth_even + depth_odd) / 2,
                                np.where(conf_even > conf_odd, depth_even, depth_odd))

            # Confidence: higher for consistent regions
            min_cost_even = np.min(cv_even.costs, axis=2)
            min_cost_odd = np.min(cv_odd.costs, axis=2)

            confidence = np.where(consistent,
                                 (conf_even + conf_odd) / 2,
                                 np.maximum(conf_even, conf_odd))

        elif method == 'probabilistic':
            # Strategy D: Joint voting
            temperature = 1.0
            prob_even = np.exp(-cv_even.costs / temperature)
            prob_odd = np.exp(-cv_odd.costs / temperature)

            # Joint probability
            prob_joint = prob_even + prob_odd
            prob_joint = prob_joint / (np.sum(prob_joint, axis=2, keepdims=True) + 1e-8)

            # Soft argmin
            depth_map = np.sum(prob_joint * self.depth_range[None, None, :], axis=2)

            # Confidence from entropy
            entropy = -np.sum(prob_joint * np.log(prob_joint + 1e-8), axis=2)
            confidence = 1.0 / (entropy + 1.0)
        else:
            raise ValueError(f"Unknown fusion method: {method}")

        return depth_map, confidence

    def estimate_depth(self, frame_idx: int, fusion_method: str = 'consistency') -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate depth for a single frame.

        Args:
            frame_idx: Frame index
            fusion_method: Method for fusing dual volumes

        Returns:
            depth_map: (H, W) depth map
            confidence: (H, W) confidence map
        """
        LOG_INFO(f'\n=== Estimating depth for frame {frame_idx:05d} ===')

        # Load images
        LOG_INFO('Loading images...')
        images = self.load_images(frame_idx)

        # Build even-camera cost volume
        LOG_INFO('\n[1/3] Building EVEN-camera cost volume...')
        t_start = time.time()
        cv_even = self.build_cost_volume_for_group(images, self.even_cameras)
        t_even = time.time() - t_start
        LOG_INFO(f'  Even cost volume completed in {t_even:.1f}s')

        # Build odd-camera cost volume
        LOG_INFO('\n[2/3] Building ODD-camera cost volume...')
        t_start = time.time()
        cv_odd = self.build_cost_volume_for_group(images, self.odd_cameras)
        t_odd = time.time() - t_start
        LOG_INFO(f'  Odd cost volume completed in {t_odd:.1f}s')

        # Fuse dual volumes
        LOG_INFO('\n[3/3] Fusing dual cost volumes...')
        t_start = time.time()
        depth_map, confidence = self.fuse_dual_volumes(cv_even, cv_odd, fusion_method)
        t_fuse = time.time() - t_start
        LOG_INFO(f'  Fusion completed in {t_fuse:.1f}s')

        # Statistics
        valid_mask = confidence > 0
        LOG_INFO(f'\nDepth Statistics:')
        LOG_INFO(f'  Valid pixels: {np.sum(valid_mask)}/{valid_mask.size} ({100*np.mean(valid_mask):.1f}%)')
        LOG_INFO(f'  Depth range: [{np.min(depth_map[valid_mask]):.2f}, {np.max(depth_map[valid_mask]):.2f}]')
        LOG_INFO(f'  Mean depth: {np.mean(depth_map[valid_mask]):.2f}')
        LOG_INFO(f'  Median depth: {np.median(depth_map[valid_mask]):.2f}')

        total_time = t_even + t_odd + t_fuse
        LOG_INFO(f'\nTotal time: {total_time:.1f}s')

        return depth_map, confidence


def main():
    """Main entry point for omnidirectional stereo depth estimation."""
    parser = argparse_lib.ArgumentParser(
        description='Omnidirectional Multi-View Stereo Depth Estimation',
        formatter_class=argparse_lib.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Estimate depth for a single frame
  python omnistereo_depth.py insta_raoir --frame 1

  # Custom depth range
  python omnistereo_depth.py insta_raoir --frame 1 --depth-min 5 --depth-max 50 --num-depths 128

  # Different fusion method
  python omnistereo_depth.py insta_raoir --frame 1 --fusion-method probabilistic
        """
    )

    parser.add_argument('dataset', type=str,
                       help='Dataset name (e.g., insta_raoir)')
    parser.add_argument('--frame', type=int, required=True,
                       help='Frame index to process')
    parser.add_argument('--db-root', type=str, default='./data',
                       help='Root directory containing datasets (default: ./data)')
    parser.add_argument('--output-dir', type=str, default='./results_depth',
                       help='Output directory for results (default: ./results_depth)')

    # Resolution parameters
    parser.add_argument('--equirect-height', type=int, default=256,
                       help='Equirectangular height (default: 256)')
    parser.add_argument('--equirect-width', type=int, default=512,
                       help='Equirectangular width (default: 512)')
    parser.add_argument('--phi-deg', type=float, default=90.0,
                       help='Vertical FOV in degrees (default: 90)')

    # Depth parameters
    parser.add_argument('--depth-min', type=float, default=5.0,
                       help='Minimum depth in meters (default: 5.0)')
    parser.add_argument('--depth-max', type=float, default=100.0,
                       help='Maximum depth in meters (default: 100.0)')
    parser.add_argument('--num-depths', type=int, default=64,
                       help='Number of depth planes (default: 64)')

    # Matching parameters
    parser.add_argument('--cost-metric', type=str, default='census',
                       choices=['census', 'sad', 'ncc'],
                       help='Cost metric (default: census)')
    parser.add_argument('--patch-size', type=int, default=5,
                       help='Patch size for matching (default: 5)')

    # Fusion parameters
    parser.add_argument('--fusion-method', type=str, default='consistency',
                       choices=['min', 'consistency', 'probabilistic'],
                       help='Dual-volume fusion method (default: consistency)')

    args = parser.parse_args()

    # Initialize depth estimator
    depth_estimator = OmniStereoDepth(
        args.dataset,
        db_root=args.db_root,
        equirect_size=[args.equirect_height, args.equirect_width],
        phi_deg=args.phi_deg,
        depth_min=args.depth_min,
        depth_max=args.depth_max,
        num_depths=args.num_depths,
        cost_metric=args.cost_metric,
        patch_size=args.patch_size
    )

    # Estimate depth
    depth_map, confidence = depth_estimator.estimate_depth(args.frame, args.fusion_method)

    # Save results
    output_dir = osp.join(args.output_dir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)

    # Save depth map
    depth_path = osp.join(output_dir, f'{args.frame:05d}_depth.npy')
    np.save(depth_path, depth_map)
    LOG_INFO(f'\nSaved depth map: {depth_path}')

    # Save confidence map
    conf_path = osp.join(output_dir, f'{args.frame:05d}_confidence.npy')
    np.save(conf_path, confidence)
    LOG_INFO(f'Saved confidence map: {conf_path}')

    # Save visualization (normalized depth as image)
    depth_vis = depth_map.copy()
    valid_mask = confidence > 0
    if np.sum(valid_mask) > 0:
        depth_vis[~valid_mask] = 0
        depth_vis = (depth_vis - depth_vis[valid_mask].min()) / (depth_vis[valid_mask].max() - depth_vis[valid_mask].min() + 1e-8)
        depth_vis = (depth_vis * 255).astype(np.uint8)
    else:
        depth_vis = np.zeros_like(depth_map, dtype=np.uint8)

    depth_vis_path = osp.join(output_dir, f'{args.frame:05d}_depth_vis.png')
    writeImage(depth_vis, depth_vis_path)
    LOG_INFO(f'Saved depth visualization: {depth_vis_path}')

    # Save confidence visualization
    conf_vis = (confidence / (confidence.max() + 1e-8) * 255).astype(np.uint8)
    conf_vis_path = osp.join(output_dir, f'{args.frame:05d}_confidence_vis.png')
    writeImage(conf_vis, conf_vis_path)
    LOG_INFO(f'Saved confidence visualization: {conf_vis_path}')

    LOG_INFO('\n=== Depth estimation complete! ===')


if __name__ == '__main__':
    main()
