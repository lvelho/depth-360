#!/usr/bin/env python3
"""
Depth Map Visualization Tool

Visualizes depth maps with RGB equirectangular images from Insta360 Pro 2 rig.
Creates comprehensive views including:
- RGB equirectangular (reference/target)
- Depth map with colormap
- Confidence map
- 3D point cloud preview

Author: Based on OmniMVS codebase
"""

import os
import os.path as osp
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from PIL import Image

# Add parent directory to path for utils
sys.path.insert(0, osp.join(osp.dirname(__file__), '..'))

# Import utilities from omnimvs
from utils.log import *


def load_depth_data(depth_dir, frame_idx):
    """
    Load depth map, confidence map, and RGB images.

    Args:
        depth_dir: Directory containing depth results
        frame_idx: Frame index

    Returns:
        depth, confidence, rgb_ref, rgb_tgt (or None if not available)
    """
    depth_path = osp.join(depth_dir, f'{frame_idx:05d}_depth.npy')
    conf_path = osp.join(depth_dir, f'{frame_idx:05d}_confidence.npy')

    if not osp.exists(depth_path):
        LOG_ERROR(f'Depth file not found: {depth_path}')
        return None, None, None, None

    # Load depth and confidence
    depth = np.load(depth_path)
    confidence = np.load(conf_path) if osp.exists(conf_path) else None

    # Try to load RGB images (from visualizer output)
    rgb_ref_path = osp.join(depth_dir.replace('results_depth', 'results'), f'{frame_idx:05d}_reference.png')
    rgb_tgt_path = osp.join(depth_dir.replace('results_depth', 'results'), f'{frame_idx:05d}_target.png')

    rgb_ref = np.array(Image.open(rgb_ref_path)) if osp.exists(rgb_ref_path) else None
    rgb_tgt = np.array(Image.open(rgb_tgt_path)) if osp.exists(rgb_tgt_path) else None

    LOG_INFO(f'Loaded depth: {depth.shape}, range: [{depth.min():.2f}, {depth.max():.2f}]')
    if confidence is not None:
        LOG_INFO(f'Loaded confidence: {confidence.shape}')
    if rgb_ref is not None:
        LOG_INFO(f'Loaded reference RGB: {rgb_ref.shape}')
    if rgb_tgt is not None:
        LOG_INFO(f'Loaded target RGB: {rgb_tgt.shape}')

    return depth, confidence, rgb_ref, rgb_tgt


def create_depth_colormap(depth, vmin=None, vmax=None, colormap='jet'):
    """
    Create color-mapped depth visualization.

    Args:
        depth: Depth map (H, W)
        vmin, vmax: Depth range for colormap
        colormap: Matplotlib colormap name

    Returns:
        depth_colored: RGB image (H, W, 3)
    """
    if vmin is None:
        vmin = depth.min()
    if vmax is None:
        vmax = depth.max()

    # Normalize depth
    norm = Normalize(vmin=vmin, vmax=vmax)
    try:
        cmap = cm.get_cmap(colormap)
    except AttributeError:
        # Matplotlib 3.7+ compatibility
        from matplotlib import colormaps
        cmap = colormaps[colormap]

    # Apply colormap
    depth_colored = cmap(norm(depth))
    depth_colored = (depth_colored[:, :, :3] * 255).astype(np.uint8)

    return depth_colored


def visualize_depth_2x2(depth, confidence, rgb_ref, rgb_tgt,
                       depth_range=None, output_path=None, show=True):
    """
    Create 2x2 visualization: RGB images + depth + confidence.

    Args:
        depth: Depth map
        confidence: Confidence map
        rgb_ref: Reference RGB image
        rgb_tgt: Target RGB image
        depth_range: (min, max) for depth colormap
        output_path: Path to save visualization
        show: Whether to display with plt.show()
    """
    # Resize RGB images to match depth resolution if needed
    from skimage.transform import resize as sk_resize
    h, w = depth.shape

    if rgb_ref is not None:
        if rgb_ref.shape[0] != h or rgb_ref.shape[1] != w:
            rgb_ref = (sk_resize(rgb_ref, (h, w), preserve_range=True, anti_aliasing=True)).astype(np.uint8)

    if rgb_tgt is not None:
        if rgb_tgt.shape[0] != h or rgb_tgt.shape[1] != w:
            rgb_tgt = (sk_resize(rgb_tgt, (h, w), preserve_range=True, anti_aliasing=True)).astype(np.uint8)

    fig, axes = plt.subplots(2, 2, figsize=(16, 8))

    # Top-left: Reference RGB
    if rgb_ref is not None:
        axes[0, 0].imshow(rgb_ref)
        axes[0, 0].set_title('Reference RGB (Even Cameras)', fontsize=12, fontweight='bold')
    else:
        axes[0, 0].text(0.5, 0.5, 'Reference RGB\nNot Available',
                       ha='center', va='center', fontsize=14)
        axes[0, 0].set_title('Reference RGB', fontsize=12)
    axes[0, 0].axis('off')

    # Top-right: Target RGB
    if rgb_tgt is not None:
        axes[0, 1].imshow(rgb_tgt)
        axes[0, 1].set_title('Target RGB (Odd Cameras)', fontsize=12, fontweight='bold')
    else:
        axes[0, 1].text(0.5, 0.5, 'Target RGB\nNot Available',
                       ha='center', va='center', fontsize=14)
        axes[0, 1].set_title('Target RGB', fontsize=12)
    axes[0, 1].axis('off')

    # Bottom-left: Depth map
    if depth_range is None:
        vmin, vmax = depth.min(), depth.max()
    else:
        vmin, vmax = depth_range

    depth_colored = create_depth_colormap(depth, vmin, vmax, colormap='jet')
    im_depth = axes[1, 0].imshow(depth_colored)
    axes[1, 0].set_title(f'Depth Map [{vmin:.1f}, {vmax:.1f}]m', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')

    # Add colorbar
    cbar_depth = plt.colorbar(cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax),
                                                cmap='jet'),
                             ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar_depth.set_label('Depth (meters)', rotation=270, labelpad=15)

    # Bottom-right: Confidence map
    if confidence is not None:
        # Use log scale for better visualization
        conf_vis = np.log10(confidence + 1e-6)
        im_conf = axes[1, 1].imshow(conf_vis, cmap='hot')
        axes[1, 1].set_title('Confidence Map (log scale)', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')

        cbar_conf = plt.colorbar(im_conf, ax=axes[1, 1], fraction=0.046, pad=0.04)
        cbar_conf.set_label('log₁₀(Confidence)', rotation=270, labelpad=15)
    else:
        axes[1, 1].text(0.5, 0.5, 'Confidence Map\nNot Available',
                       ha='center', va='center', fontsize=14)
        axes[1, 1].set_title('Confidence Map', fontsize=12)
        axes[1, 1].axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        LOG_INFO(f'Saved 2x2 visualization: {output_path}')

    if show:
        plt.show()
    else:
        plt.close()


def visualize_depth_overlay(depth, rgb, depth_range=None, alpha=0.5,
                           output_path=None, show=True):
    """
    Create depth overlay on RGB image.

    Args:
        depth: Depth map
        rgb: RGB image
        depth_range: (min, max) for depth colormap
        alpha: Transparency of depth overlay
        output_path: Path to save visualization
        show: Whether to display
    """
    if rgb is None:
        LOG_WARNING('RGB image not provided, showing depth only')
        rgb = np.ones((*depth.shape, 3), dtype=np.uint8) * 128
    else:
        # Resize RGB to match depth resolution if needed
        from skimage.transform import resize as sk_resize
        h, w = depth.shape
        if rgb.shape[0] != h or rgb.shape[1] != w:
            rgb = (sk_resize(rgb, (h, w), preserve_range=True, anti_aliasing=True)).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # RGB only
    axes[0].imshow(rgb)
    axes[0].set_title('RGB Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # Depth only
    if depth_range is None:
        vmin, vmax = depth.min(), depth.max()
    else:
        vmin, vmax = depth_range

    depth_colored = create_depth_colormap(depth, vmin, vmax, colormap='jet')
    axes[1].imshow(depth_colored)
    axes[1].set_title(f'Depth Map [{vmin:.1f}, {vmax:.1f}]m', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    # Overlay
    axes[2].imshow(rgb)
    axes[2].imshow(depth_colored, alpha=alpha)
    axes[2].set_title(f'RGB + Depth Overlay (α={alpha})', fontsize=12, fontweight='bold')
    axes[2].axis('off')

    # Add colorbar
    cbar = plt.colorbar(cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax),
                                         cmap='jet'),
                       ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label('Depth (meters)', rotation=270, labelpad=15)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        LOG_INFO(f'Saved overlay visualization: {output_path}')

    if show:
        plt.show()
    else:
        plt.close()


def visualize_depth_statistics(depth, confidence, output_path=None, show=True):
    """
    Create statistical visualizations: histograms and 2D distributions.

    Args:
        depth: Depth map
        confidence: Confidence map
        output_path: Path to save visualization
        show: Whether to display
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Depth histogram
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.hist(depth.flatten(), bins=100, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.axvline(depth.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {depth.mean():.2f}m')
    ax1.axvline(np.median(depth), color='orange', linestyle='--', linewidth=2, label=f'Median: {np.median(depth):.2f}m')
    ax1.set_xlabel('Depth (meters)', fontsize=11)
    ax1.set_ylabel('Frequency', fontsize=11)
    ax1.set_title('Depth Distribution', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Depth statistics text
    ax2 = fig.add_subplot(gs[0, 2])
    stats_text = f"""
Depth Statistics
━━━━━━━━━━━━━━
Min:    {depth.min():.2f} m
Max:    {depth.max():.2f} m
Mean:   {depth.mean():.2f} m
Median: {np.median(depth):.2f} m
Std:    {depth.std():.2f} m

Percentiles:
  5%:   {np.percentile(depth, 5):.2f} m
 25%:   {np.percentile(depth, 25):.2f} m
 75%:   {np.percentile(depth, 75):.2f} m
 95%:   {np.percentile(depth, 95):.2f} m
"""
    ax2.text(0.1, 0.5, stats_text, fontsize=10, family='monospace', va='center')
    ax2.axis('off')

    # Confidence histogram (if available)
    if confidence is not None:
        ax3 = fig.add_subplot(gs[1, :2])
        conf_log = np.log10(confidence.flatten() + 1e-6)
        ax3.hist(conf_log, bins=100, color='darkred', alpha=0.7, edgecolor='black')
        ax3.set_xlabel('log₁₀(Confidence)', fontsize=11)
        ax3.set_ylabel('Frequency', fontsize=11)
        ax3.set_title('Confidence Distribution', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)

        # Confidence statistics
        ax4 = fig.add_subplot(gs[1, 2])
        conf_stats = f"""
Confidence Stats
━━━━━━━━━━━━━━
Min:    {confidence.min():.2e}
Max:    {confidence.max():.2e}
Mean:   {confidence.mean():.2e}
Median: {np.median(confidence):.2e}

High conf pixels:
(conf > mean)
  Count: {np.sum(confidence > confidence.mean())}
  Ratio: {np.mean(confidence > confidence.mean())*100:.1f}%
"""
        ax4.text(0.1, 0.5, conf_stats, fontsize=10, family='monospace', va='center')
        ax4.axis('off')

        # 2D scatter: depth vs confidence
        ax5 = fig.add_subplot(gs[2, :])
        # Downsample for visualization
        step = max(1, depth.size // 10000)
        depth_sample = depth.flatten()[::step]
        conf_sample = confidence.flatten()[::step]

        scatter = ax5.scatter(depth_sample, np.log10(conf_sample + 1e-6),
                            c=depth_sample, cmap='viridis', alpha=0.5, s=1)
        ax5.set_xlabel('Depth (meters)', fontsize=11)
        ax5.set_ylabel('log₁₀(Confidence)', fontsize=11)
        ax5.set_title('Depth vs Confidence', fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax5, label='Depth (m)')
    else:
        ax3 = fig.add_subplot(gs[1:, :])
        ax3.text(0.5, 0.5, 'Confidence data not available',
                ha='center', va='center', fontsize=14)
        ax3.axis('off')

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        LOG_INFO(f'Saved statistics visualization: {output_path}')

    if show:
        plt.show()
    else:
        plt.close()


def create_3d_preview(depth, rgb=None, subsample=4, output_path=None, show=True):
    """
    Create 3D point cloud preview from depth map.

    Args:
        depth: Depth map
        rgb: RGB image (optional)
        subsample: Subsampling factor for points
        output_path: Path to save visualization
        show: Whether to display
    """
    try:
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        LOG_WARNING('3D plotting not available, skipping')
        return

    h, w = depth.shape

    # Resize RGB to match depth resolution if needed
    if rgb is not None:
        from skimage.transform import resize as sk_resize
        if rgb.shape[0] != h or rgb.shape[1] != w:
            rgb = (sk_resize(rgb, (h, w), preserve_range=True, anti_aliasing=True)).astype(np.uint8)

    # Create spherical coordinate grid
    theta = np.linspace(-np.pi, np.pi, w)  # Longitude
    phi = np.linspace(-np.pi/2, np.pi/2, h)  # Latitude
    theta_grid, phi_grid = np.meshgrid(theta, phi)

    # Convert to 3D Cartesian coordinates
    x = depth * np.cos(phi_grid) * np.cos(theta_grid)
    y = depth * np.cos(phi_grid) * np.sin(theta_grid)
    z = depth * np.sin(phi_grid)

    # Subsample for visualization
    x_sub = x[::subsample, ::subsample]
    y_sub = y[::subsample, ::subsample]
    z_sub = z[::subsample, ::subsample]

    # Get colors
    if rgb is not None:
        colors = rgb[::subsample, ::subsample].reshape(-1, 3) / 255.0
    else:
        colors = cm.viridis(Normalize()(z_sub.flatten()))[:, :3]

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(x_sub.flatten(), y_sub.flatten(), z_sub.flatten(),
              c=colors, s=0.5, alpha=0.6)

    ax.set_xlabel('X (meters)', fontsize=10)
    ax.set_ylabel('Y (meters)', fontsize=10)
    ax.set_zlabel('Z (meters)', fontsize=10)
    ax.set_title('3D Point Cloud Preview', fontsize=12, fontweight='bold')

    # Equal aspect ratio
    max_range = np.max([x_sub.max() - x_sub.min(),
                       y_sub.max() - y_sub.min(),
                       z_sub.max() - z_sub.min()]) / 2

    mid_x = (x_sub.max() + x_sub.min()) / 2
    mid_y = (y_sub.max() + y_sub.min()) / 2
    mid_z = (z_sub.max() + z_sub.min()) / 2

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        LOG_INFO(f'Saved 3D preview: {output_path}')

    if show:
        plt.show()
    else:
        plt.close()


def main():
    """Main entry point for depth visualization."""
    parser = argparse.ArgumentParser(
        description='Visualize omnidirectional depth maps',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic 2x2 visualization
  python visualize_depth.py insta_raoir --frame 1

  # With custom depth range
  python visualize_depth.py insta_raoir --frame 1 --depth-min 5 --depth-max 30

  # Generate all visualizations
  python visualize_depth.py insta_raoir --frame 1 --all

  # Save without displaying
  python visualize_depth.py insta_raoir --frame 1 --no-show --output-dir ./vis
        """
    )

    parser.add_argument('dataset', type=str,
                       help='Dataset name (e.g., insta_raoir)')
    parser.add_argument('--frame', type=int, required=True,
                       help='Frame index to visualize')
    parser.add_argument('--depth-dir', type=str, default='./results_depth',
                       help='Directory containing depth results (default: ./results_depth)')
    parser.add_argument('--depth-min', type=float, default=None,
                       help='Minimum depth for colormap (auto if not specified)')
    parser.add_argument('--depth-max', type=float, default=None,
                       help='Maximum depth for colormap (auto if not specified)')
    parser.add_argument('--output-dir', type=str, default='./visualizations',
                       help='Output directory for visualizations (default: ./visualizations)')
    parser.add_argument('--no-show', action='store_true',
                       help='Save without displaying')
    parser.add_argument('--all', action='store_true',
                       help='Generate all visualization types')
    parser.add_argument('--overlay', action='store_true',
                       help='Generate depth overlay visualization')
    parser.add_argument('--stats', action='store_true',
                       help='Generate statistics visualization')
    parser.add_argument('--3d', dest='show_3d', action='store_true',
                       help='Generate 3D point cloud preview')
    parser.add_argument('--colormap', type=str, default='jet',
                       help='Matplotlib colormap name (default: jet)')

    args = parser.parse_args()

    # Load data
    depth_path = osp.join(args.depth_dir, args.dataset)
    depth, confidence, rgb_ref, rgb_tgt = load_depth_data(depth_path, args.frame)

    if depth is None:
        LOG_ERROR('Failed to load depth data')
        sys.exit(1)

    # Create output directory
    output_dir = osp.join(args.output_dir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)

    # Determine depth range
    depth_range = None
    if args.depth_min is not None and args.depth_max is not None:
        depth_range = (args.depth_min, args.depth_max)

    show = not args.no_show

    # Generate visualizations
    LOG_INFO('\nGenerating visualizations...\n')

    # Always generate 2x2 layout
    output_2x2 = osp.join(output_dir, f'{args.frame:05d}_vis_2x2.png')
    visualize_depth_2x2(depth, confidence, rgb_ref, rgb_tgt,
                       depth_range=depth_range,
                       output_path=output_2x2,
                       show=show and not args.all)

    # Optional visualizations
    if args.overlay or args.all:
        output_overlay = osp.join(output_dir, f'{args.frame:05d}_vis_overlay.png')
        rgb_for_overlay = rgb_ref if rgb_ref is not None else rgb_tgt
        visualize_depth_overlay(depth, rgb_for_overlay,
                               depth_range=depth_range,
                               output_path=output_overlay,
                               show=show and not args.all)

    if args.stats or args.all:
        output_stats = osp.join(output_dir, f'{args.frame:05d}_vis_stats.png')
        visualize_depth_statistics(depth, confidence,
                                  output_path=output_stats,
                                  show=show and not args.all)

    if args.show_3d or args.all:
        output_3d = osp.join(output_dir, f'{args.frame:05d}_vis_3d.png')
        rgb_for_3d = rgb_ref if rgb_ref is not None else rgb_tgt
        create_3d_preview(depth, rgb_for_3d,
                        subsample=4,
                        output_path=output_3d,
                        show=show and not args.all)

    LOG_INFO(f'\n✓ Visualizations saved to: {output_dir}')


if __name__ == '__main__':
    main()
