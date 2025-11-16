#!/usr/bin/env python3
"""
Export depth maps to colored PLY point clouds.

Author: Based on OmniMVS depth estimation
Usage: python export_point_cloud.py <dataset> --frame <frame_idx> [options]
"""

import os
import os.path as osp
import sys
import argparse as argparse_lib
import numpy as np

# Add parent directory to path for utils
sys.path.insert(0, osp.join(osp.dirname(__file__), '..'))

from utils.log import *
from utils.image import *


def depth_to_point_cloud(depth, rgb=None, confidence=None,
                         confidence_threshold=None, subsample=1, compute_normals=True):
    """
    Convert spherical depth map to 3D point cloud.

    Args:
        depth: Depth map (H x W) in meters
        rgb: RGB image (H x W x 3), optional
        confidence: Confidence map (H x W), optional
        confidence_threshold: Minimum confidence to include point
        subsample: Subsampling factor (1 = no subsampling)
        compute_normals: Whether to compute surface normals

    Returns:
        points: Nx3 array of XYZ coordinates
        colors: Nx3 array of RGB colors (0-255), or None
        normals: Nx3 array of normals, or None
    """
    h, w = depth.shape

    # Apply subsampling
    if subsample > 1:
        depth = depth[::subsample, ::subsample]
        if rgb is not None:
            rgb = rgb[::subsample, ::subsample]
        if confidence is not None:
            confidence = confidence[::subsample, ::subsample]
        h, w = depth.shape

    # Create spherical coordinate grid
    # Longitude: -180° to +180° (left to right)
    # Latitude: -90° to +90° (bottom to top)
    theta = np.linspace(-np.pi, np.pi, w)  # Longitude (azimuth)
    phi = np.linspace(-np.pi/2, np.pi/2, h)  # Latitude (elevation)
    theta_grid, phi_grid = np.meshgrid(theta, phi)

    # Convert spherical (r, theta, phi) to Cartesian (x, y, z)
    # Using standard spherical coordinate convention:
    # x = r * cos(phi) * cos(theta)  (forward)
    # y = r * cos(phi) * sin(theta)  (right)
    # z = r * sin(phi)               (up)
    x = depth * np.cos(phi_grid) * np.cos(theta_grid)
    y = depth * np.cos(phi_grid) * np.sin(theta_grid)
    z = depth * np.sin(phi_grid)

    # Flatten to point arrays
    points = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)

    # Compute normals if requested
    normals = None
    if compute_normals:
        # Compute gradients in spherical coordinates
        # Use central differences for interior points
        grad_theta = np.zeros_like(depth)
        grad_phi = np.zeros_like(depth)

        # Theta gradient (horizontal)
        grad_theta[:, 1:-1] = (depth[:, 2:] - depth[:, :-2]) / (2 * (theta[1] - theta[0]))
        grad_theta[:, 0] = (depth[:, 1] - depth[:, -1]) / (2 * (theta[1] - theta[0]))  # Wrap around
        grad_theta[:, -1] = (depth[:, 0] - depth[:, -2]) / (2 * (theta[1] - theta[0]))  # Wrap around

        # Phi gradient (vertical)
        grad_phi[1:-1, :] = (depth[2:, :] - depth[:-2, :]) / (2 * (phi[1] - phi[0]))
        grad_phi[0, :] = (depth[1, :] - depth[0, :]) / (phi[1] - phi[0])  # Forward diff at pole
        grad_phi[-1, :] = (depth[-1, :] - depth[-2, :]) / (phi[1] - phi[0])  # Backward diff at pole

        # Compute tangent vectors in 3D
        # Tangent in theta direction (∂p/∂θ)
        dx_dtheta = -depth * np.cos(phi_grid) * np.sin(theta_grid) + grad_theta * np.cos(phi_grid) * np.cos(theta_grid)
        dy_dtheta = depth * np.cos(phi_grid) * np.cos(theta_grid) + grad_theta * np.cos(phi_grid) * np.sin(theta_grid)
        dz_dtheta = grad_theta * np.sin(phi_grid)

        # Tangent in phi direction (∂p/∂φ)
        dx_dphi = -depth * np.sin(phi_grid) * np.cos(theta_grid) + grad_phi * np.cos(phi_grid) * np.cos(theta_grid)
        dy_dphi = -depth * np.sin(phi_grid) * np.sin(theta_grid) + grad_phi * np.cos(phi_grid) * np.sin(theta_grid)
        dz_dphi = depth * np.cos(phi_grid) + grad_phi * np.sin(phi_grid)

        # Cross product gives normal (pointing outward from surface)
        nx = dy_dtheta * dz_dphi - dz_dtheta * dy_dphi
        ny = dz_dtheta * dx_dphi - dx_dtheta * dz_dphi
        nz = dx_dtheta * dy_dphi - dy_dtheta * dx_dphi

        # Normalize
        norm_magnitude = np.sqrt(nx**2 + ny**2 + nz**2) + 1e-10
        nx /= norm_magnitude
        ny /= norm_magnitude
        nz /= norm_magnitude

        # Flatten normals
        normals = np.stack([nx.flatten(), ny.flatten(), nz.flatten()], axis=1)

    # Apply confidence threshold if provided
    if confidence is not None and confidence_threshold is not None:
        valid_mask = confidence.flatten() > confidence_threshold
        points = points[valid_mask]

        if rgb is not None:
            rgb_flat = rgb.reshape(-1, 3)
            colors = rgb_flat[valid_mask]
        else:
            colors = None

        if normals is not None:
            normals = normals[valid_mask]
    else:
        if rgb is not None:
            colors = rgb.reshape(-1, 3)
        else:
            colors = None

    # Remove invalid points (depth = 0 or NaN)
    valid_mask = (np.isfinite(points).all(axis=1)) & (np.linalg.norm(points, axis=1) > 0)
    points = points[valid_mask]
    if colors is not None:
        colors = colors[valid_mask]
    if normals is not None:
        normals = normals[valid_mask]

    return points, colors, normals


def write_ply(filename, points, colors=None, normals=None):
    """
    Write point cloud to PLY file.

    Args:
        filename: Output PLY file path
        points: Nx3 array of XYZ coordinates
        colors: Nx3 array of RGB colors (0-255), optional
        normals: Nx3 array of normals, optional
    """
    n_points = points.shape[0]

    # Build header
    header = [
        'ply',
        'format ascii 1.0',
        f'element vertex {n_points}',
        'property float x',
        'property float y',
        'property float z',
    ]

    if colors is not None:
        header.extend([
            'property uchar red',
            'property uchar green',
            'property uchar blue',
        ])

    if normals is not None:
        header.extend([
            'property float nx',
            'property float ny',
            'property float nz',
        ])

    header.append('end_header')

    # Write to file
    with open(filename, 'w') as f:
        # Write header
        for line in header:
            f.write(line + '\n')

        # Write points
        for i in range(n_points):
            line = f'{points[i, 0]:.6f} {points[i, 1]:.6f} {points[i, 2]:.6f}'

            if colors is not None:
                line += f' {int(colors[i, 0])} {int(colors[i, 1])} {int(colors[i, 2])}'

            if normals is not None:
                line += f' {normals[i, 0]:.6f} {normals[i, 1]:.6f} {normals[i, 2]:.6f}'

            f.write(line + '\n')

    LOG_INFO(f'Wrote {n_points} points to {filename}')


def main():
    parser = argparse_lib.ArgumentParser(
        description='Export depth maps to colored PLY point clouds',
        formatter_class=argparse_lib.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic export
  python export_point_cloud.py insta_raoir --frame 1

  # With confidence filtering
  python export_point_cloud.py insta_raoir --frame 1 --confidence-threshold 0.5

  # Subsampled (faster, smaller file)
  python export_point_cloud.py insta_raoir --frame 1 --subsample 4

  # Use reference RGB only
  python export_point_cloud.py insta_raoir --frame 1 --rgb-mode reference
        """
    )

    parser.add_argument('dataset', type=str,
                       help='Dataset name (e.g., insta_raoir)')
    parser.add_argument('--frame', type=int, required=True,
                       help='Frame index to process')
    parser.add_argument('--depth-dir', type=str, default='./results_depth',
                       help='Directory containing depth results (default: ./results_depth)')
    parser.add_argument('--rgb-dir', type=str, default='./results',
                       help='Directory containing RGB images (default: ./results)')
    parser.add_argument('--output-dir', type=str, default='./point_clouds',
                       help='Output directory for PLY files (default: ./point_clouds)')
    parser.add_argument('--confidence-threshold', type=float, default=None,
                       help='Minimum confidence threshold to include points (e.g., 0.5)')
    parser.add_argument('--subsample', type=int, default=1,
                       help='Subsampling factor (1=no subsample, 2=half resolution, etc.)')
    parser.add_argument('--rgb-mode', type=str, default='reference',
                       choices=['reference', 'target', 'none'],
                       help='Which RGB image to use (default: reference)')
    parser.add_argument('--coord-system', type=str, default='standard',
                       choices=['standard', 'camera'],
                       help='Coordinate system: standard (X=forward, Y=right, Z=up) or camera (Z=forward)')

    args = parser.parse_args()

    # Setup paths
    dataset_depth_dir = osp.join(args.depth_dir, args.dataset)
    dataset_rgb_dir = osp.join(args.rgb_dir, args.dataset)
    output_dir = osp.join(args.output_dir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)

    frame_str = f'{args.frame:05d}'

    # Load depth map
    depth_file = osp.join(dataset_depth_dir, f'{frame_str}_depth.npy')
    if not osp.exists(depth_file):
        LOG_ERROR(f'Depth file not found: {depth_file}')
        sys.exit(1)

    depth = np.load(depth_file)
    LOG_INFO(f'Loaded depth: {depth.shape}, range: [{depth.min():.2f}, {depth.max():.2f}]')

    # Load confidence map (optional)
    confidence = None
    confidence_file = osp.join(dataset_depth_dir, f'{frame_str}_confidence.npy')
    if osp.exists(confidence_file):
        confidence = np.load(confidence_file)
        LOG_INFO(f'Loaded confidence: {confidence.shape}')
        if args.confidence_threshold is not None:
            LOG_INFO(f'Will filter points with confidence < {args.confidence_threshold}')

    # Load RGB image (optional)
    rgb = None
    if args.rgb_mode != 'none':
        rgb_file = osp.join(dataset_rgb_dir, f'{frame_str}_{args.rgb_mode}.png')
        if osp.exists(rgb_file):
            rgb = readImage(rgb_file)
            LOG_INFO(f'Loaded RGB ({args.rgb_mode}): {rgb.shape}')

            # Resize RGB to match depth if needed
            if rgb.shape[0] != depth.shape[0] or rgb.shape[1] != depth.shape[1]:
                from skimage.transform import resize as sk_resize
                LOG_INFO(f'Resizing RGB from {rgb.shape[:2]} to {depth.shape}')
                rgb = (sk_resize(rgb, depth.shape, preserve_range=True, anti_aliasing=True)).astype(np.uint8)
        else:
            LOG_WARNING(f'RGB file not found: {rgb_file}')
            LOG_WARNING('Point cloud will be exported without colors')

    # Convert to point cloud
    LOG_INFO('Converting depth to point cloud...')
    points, colors, normals = depth_to_point_cloud(
        depth,
        rgb=rgb,
        confidence=confidence,
        confidence_threshold=args.confidence_threshold,
        subsample=args.subsample,
        compute_normals=True
    )

    LOG_INFO(f'Generated {points.shape[0]:,} points')
    if normals is not None:
        LOG_INFO(f'Computed surface normals')

    # Apply coordinate system transformation if needed
    if args.coord_system == 'camera':
        # Transform from standard (X=forward, Y=right, Z=up)
        # to camera coordinate system (Z=forward, X=right, Y=down)
        points_camera = np.zeros_like(points)
        points_camera[:, 0] = points[:, 1]   # X_cam = Y_std (right)
        points_camera[:, 1] = -points[:, 2]  # Y_cam = -Z_std (down)
        points_camera[:, 2] = points[:, 0]   # Z_cam = X_std (forward)
        points = points_camera

        # Transform normals too
        if normals is not None:
            normals_camera = np.zeros_like(normals)
            normals_camera[:, 0] = normals[:, 1]   # X_cam = Y_std (right)
            normals_camera[:, 1] = -normals[:, 2]  # Y_cam = -Z_std (down)
            normals_camera[:, 2] = normals[:, 0]   # Z_cam = X_std (forward)
            normals = normals_camera

        LOG_INFO('Transformed to camera coordinate system (Z=forward)')

    # Print statistics
    LOG_INFO(f'Point cloud bounds:')
    LOG_INFO(f'  X: [{points[:, 0].min():.2f}, {points[:, 0].max():.2f}]')
    LOG_INFO(f'  Y: [{points[:, 1].min():.2f}, {points[:, 1].max():.2f}]')
    LOG_INFO(f'  Z: [{points[:, 2].min():.2f}, {points[:, 2].max():.2f}]')

    # Write PLY file
    output_file = osp.join(output_dir, f'{frame_str}_point_cloud.ply')
    write_ply(output_file, points, colors, normals)

    # Print file size
    file_size = osp.getsize(output_file) / (1024 * 1024)  # MB
    LOG_INFO(f'Output file size: {file_size:.2f} MB')
    LOG_INFO(f'✓ Point cloud exported successfully!')


if __name__ == '__main__':
    main()
