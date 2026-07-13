import os
from pathlib import Path

import numpy as np

from transform import ECEF_to_WGS84, WGS84_to_ECEF, get_matrix


# ======================== 只需修改这里 ========================
DEPTH_NPY_PATH = Path(
    "/media/amax/PS2000/Test/depth/switzerland_seq4@8@sunny@200/0_0.npy"
)
POSE_TXT_PATH = Path(
    "/media/amax/PS2000/Test/poses/switzerland_seq4@8@sunny@200.txt"
)
IMAGE_NAME = "0_0.png"
OUTPUT_DEPTH_NPY_PATH = Path(
    "/media/amax/PS2000/Test/depth_noisy/"
    "switzerland_seq4@8@sunny@200/0_0.npy"
)

# [width, height, fx, fy, cx, cy]
CAMERA_PARAMS = [1920, 1080, 2317.6, 2317.6, 960.0, 540.0]

# 每个点的 WGS84 高度噪声独立采样自
# [-HEIGHT_NOISE_LIMIT_M, +HEIGHT_NOISE_LIMIT_M]。
HEIGHT_NOISE_LIMIT_M = 5.0
RANDOM_SEED = 20260713

# 打开后保存点云、逐像素深度误差和可视化结果。
DEBUG_ENABLED = True
DEBUG_OUTPUT_DIR = OUTPUT_DEPTH_NPY_PATH.parent / f"{OUTPUT_DEPTH_NPY_PATH.stem}_debug"
DEBUG_VIS_MAX_POINTS = 50_000
# =============================================================

CHUNK_SIZE = 250_000


def load_pose(pose_path, image_name):
    with pose_path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if not parts or parts[0] != image_name:
                continue
            if len(parts) != 7:
                raise ValueError(
                    "Each pose line must be: image_name lon lat alt roll pitch yaw"
                )
            return np.asarray(parts[1:], dtype=np.float64)

    raise ValueError(f"Image {image_name!r} was not found in {pose_path}")


def add_wgs84_height_noise(points_ecef, height_noise_m):
    points_wgs84 = np.asarray(ECEF_to_WGS84(points_ecef), dtype=np.float64)
    noisy_points_wgs84 = points_wgs84.copy()
    noisy_points_wgs84[:, 2] += height_noise_m
    noisy_points_ecef = np.asarray(
        WGS84_to_ECEF(noisy_points_wgs84.T), dtype=np.float64
    ).T
    return noisy_points_ecef, points_wgs84, noisy_points_wgs84


def rasterize_points_with_z_buffer(
    z_buffer,
    pixel_u,
    pixel_v,
    depth,
    width,
    height,
):
    center_u = np.rint(pixel_u).astype(np.int64)
    center_v = np.rint(pixel_v).astype(np.int64)

    valid = (
        (center_u >= 0)
        & (center_u < width)
        & (center_v >= 0)
        & (center_v < height)
    )
    flat_output_index = center_v[valid] * width + center_u[valid]
    np.minimum.at(z_buffer, flat_output_index, depth[valid])
    return int(np.count_nonzero(valid))


def ecef_to_local_enu(points_ecef, origin_ecef, lon_deg, lat_deg):
    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)
    rotation_ecef_to_enu = np.array([
        [-np.sin(lon), np.cos(lon), 0.0],
        [
            -np.sin(lat) * np.cos(lon),
            -np.sin(lat) * np.sin(lon),
            np.cos(lat),
        ],
        [
            np.cos(lat) * np.cos(lon),
            np.cos(lat) * np.sin(lon),
            np.sin(lat),
        ],
    ], dtype=np.float64)
    return (points_ecef - origin_ecef) @ rotation_ecef_to_enu.T


def import_debug_pyplot(debug_output_dir):
    os.environ.setdefault("MPLCONFIGDIR", str(debug_output_dir / ".mplconfig"))
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_depth_debug_outputs(original_depth, output_depth, debug_output_dir):
    signed_error = (
        output_depth.astype(np.float64) - original_depth.astype(np.float64)
    ).astype(np.float32)
    absolute_error = np.abs(signed_error)
    np.save(debug_output_dir / "depth_signed_error.npy", signed_error)
    np.save(debug_output_dir / "depth_absolute_error.npy", absolute_error)

    plt = import_debug_pyplot(debug_output_dir)
    valid_original = original_depth > 0.0
    valid_output = output_depth > 0.0
    original_display = np.where(valid_original, original_depth, np.nan)
    output_display = np.where(valid_output, output_depth, np.nan)
    valid_depth_values = original_depth[valid_original]
    depth_min, depth_max = np.percentile(valid_depth_values, [1.0, 99.0])
    error_display_max = max(float(np.percentile(absolute_error, 99.0)), 1e-6)
    depth_cmap = plt.get_cmap("viridis").copy()
    depth_cmap.set_bad(color="black")

    figure, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    original_image = axes[0].imshow(
        original_display,
        cmap=depth_cmap,
        vmin=depth_min,
        vmax=depth_max,
        interpolation="nearest",
    )
    axes[0].set_title("Original depth (m)")
    output_image = axes[1].imshow(
        output_display,
        cmap=depth_cmap,
        vmin=depth_min,
        vmax=depth_max,
        interpolation="nearest",
    )
    axes[1].set_title("Noisy-point depth (m)")
    error_image = axes[2].imshow(
        absolute_error,
        cmap="magma",
        vmin=0.0,
        vmax=error_display_max,
        interpolation="nearest",
    )
    axes[2].set_title("Per-pixel absolute error (m)")
    for axis in axes:
        axis.set_axis_off()
    figure.colorbar(original_image, ax=axes[:2], shrink=0.85)
    figure.colorbar(error_image, ax=axes[2], shrink=0.85)
    figure.savefig(debug_output_dir / "depth_comparison.png", dpi=180)
    plt.close(figure)

    overlap = valid_original & valid_output
    overlap_error = absolute_error[overlap]
    print("debug depth signed error:       ", debug_output_dir / "depth_signed_error.npy")
    print("debug depth absolute error:     ", debug_output_dir / "depth_absolute_error.npy")
    print("debug depth comparison:         ", debug_output_dir / "depth_comparison.png")
    print("all-pixel depth MAE/RMSE/max:   ", [
        float(np.mean(absolute_error)),
        float(np.sqrt(np.mean(signed_error.astype(np.float64) ** 2))),
        float(np.max(absolute_error)),
    ])
    print("overlap depth MAE/RMSE/max:     ", [
        float(np.mean(overlap_error)),
        float(np.sqrt(np.mean(overlap_error.astype(np.float64) ** 2))),
        float(np.max(overlap_error)),
    ])


def save_point_cloud_visualization(
    gt_point_cloud_path,
    noisy_point_cloud_path,
    camera_center_ecef,
    lon_deg,
    lat_deg,
    debug_output_dir,
):
    gt_wgs84 = np.load(gt_point_cloud_path, mmap_mode="r")
    noisy_wgs84 = np.load(noisy_point_cloud_path, mmap_mode="r")
    point_count = gt_wgs84.shape[0]
    if point_count > DEBUG_VIS_MAX_POINTS:
        rng = np.random.default_rng(RANDOM_SEED + 1)
        indices = np.sort(
            rng.choice(point_count, size=DEBUG_VIS_MAX_POINTS, replace=False)
        )
    else:
        indices = np.arange(point_count)

    gt_sample_wgs84 = np.asarray(gt_wgs84[indices], dtype=np.float64)
    noisy_sample_wgs84 = np.asarray(noisy_wgs84[indices], dtype=np.float64)
    gt_sample_ecef = np.asarray(
        WGS84_to_ECEF(gt_sample_wgs84.T), dtype=np.float64
    ).T
    noisy_sample_ecef = np.asarray(
        WGS84_to_ECEF(noisy_sample_wgs84.T), dtype=np.float64
    ).T
    gt_enu = ecef_to_local_enu(
        gt_sample_ecef, camera_center_ecef, lon_deg, lat_deg
    )
    noisy_enu = ecef_to_local_enu(
        noisy_sample_ecef, camera_center_ecef, lon_deg, lat_deg
    )

    plt = import_debug_pyplot(debug_output_dir)
    figure = plt.figure(figsize=(11, 8), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    noisy_artist = axis.scatter(
        noisy_enu[:, 0], noisy_enu[:, 1], noisy_enu[:, 2],
        s=0.5, alpha=0.18, color="#d32f2f", label="Noisy point cloud",
    )
    gt_artist = axis.scatter(
        gt_enu[:, 0], gt_enu[:, 1], gt_enu[:, 2],
        s=0.5, alpha=0.55, color="#1565c0", label="GT point cloud",
    )
    axis.set_xlabel("East (m)")
    axis.set_ylabel("North (m)")
    axis.set_zlabel("Up (m)")
    axis.set_title(f"GT and noisy point clouds ({indices.size} paired samples)")
    axis.legend(
        [gt_artist, noisy_artist],
        ["GT point cloud", "Noisy point cloud"],
        markerscale=8,
    )
    axis.view_init(elev=24, azim=-58)
    combined_range = np.ptp(np.vstack((gt_enu, noisy_enu)), axis=0)
    axis.set_box_aspect(np.maximum(combined_range, 1e-6))
    figure.savefig(debug_output_dir / "gt_vs_noisy_point_cloud_enu.png", dpi=180)
    plt.close(figure)
    print("debug point-cloud visualization:",
          debug_output_dir / "gt_vs_noisy_point_cloud_enu.png")


def main():
    width, height, fx, fy, cx, cy = CAMERA_PARAMS
    if HEIGHT_NOISE_LIMIT_M < 0.0:
        raise ValueError("HEIGHT_NOISE_LIMIT_M must be non-negative")

    depth_map = np.squeeze(np.load(DEPTH_NPY_PATH))
    if depth_map.ndim != 2:
        raise ValueError(f"Depth must have shape [H, W], got {depth_map.shape}")
    if depth_map.shape != (height, width):
        raise ValueError(
            "Depth shape does not match CAMERA_PARAMS: "
            f"depth={depth_map.shape}, expected={(height, width)}"
        )

    pose = load_pose(POSE_TXT_PATH, IMAGE_NAME)
    lon, lat, alt, roll, pitch, yaw = pose

    # Match PiLoT preprocessing: external pose is roll/pitch/yaw, while
    # get_matrix receives [pitch, roll, yaw] and returns ECEF camera-to-world.
    camera_to_world = get_matrix(
        [lon, lat, alt],
        [pitch, roll, yaw],
        origin=[0.0, 0.0, 0.0],
        mode="c2w",
    )
    rotation_c2w = camera_to_world[:3, :3]
    camera_center_ecef = camera_to_world[:3, 3]

    rng = np.random.default_rng(RANDOM_SEED)
    flat_depth = depth_map.reshape(-1)
    z_buffer = np.full(flat_depth.size, np.inf, dtype=np.float64)
    valid_input_total = int(np.count_nonzero(
        np.isfinite(flat_depth) & (flat_depth > 0.0)
    ))
    if valid_input_total == 0:
        raise ValueError(f"No finite positive depth was found in {DEPTH_NPY_PATH}")

    gt_point_cloud_path = None
    noisy_point_cloud_path = None
    gt_point_cloud_store = None
    noisy_point_cloud_store = None
    debug_point_cursor = 0
    if DEBUG_ENABLED:
        DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        gt_point_cloud_path = DEBUG_OUTPUT_DIR / "gt_point_cloud_wgs84.npy"
        noisy_point_cloud_path = DEBUG_OUTPUT_DIR / "noisy_point_cloud_wgs84.npy"
        gt_point_cloud_store = np.lib.format.open_memmap(
            gt_point_cloud_path,
            mode="w+",
            dtype=np.float64,
            shape=(valid_input_total, 3),
        )
        noisy_point_cloud_store = np.lib.format.open_memmap(
            noisy_point_cloud_path,
            mode="w+",
            dtype=np.float64,
            shape=(valid_input_total, 3),
        )

    input_valid_count = 0
    projected_inside_count = 0
    noise_count = 0
    noise_sum = 0.0
    noise_square_sum = 0.0
    noise_min = np.inf
    noise_max = -np.inf
    max_height_check_error = 0.0
    max_projection_closure_error = 0.0

    for start in range(0, flat_depth.size, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, flat_depth.size)
        depth_chunk = flat_depth[start:end]
        valid = np.isfinite(depth_chunk) & (depth_chunk > 0.0)
        if not np.any(valid):
            continue

        flat_indices = np.arange(start, end, dtype=np.int64)[valid]
        source_depth = depth_chunk[valid].astype(np.float64, copy=False)
        source_v = flat_indices // width
        source_u = flat_indices - source_v * width

        points_camera = np.column_stack((
            source_depth * (source_u - cx) / fx,
            source_depth * (source_v - cy) / fy,
            source_depth,
        ))
        points_ecef = points_camera @ rotation_c2w.T + camera_center_ecef

        height_noise_m = rng.uniform(
            -HEIGHT_NOISE_LIMIT_M,
            HEIGHT_NOISE_LIMIT_M,
            size=source_depth.size,
        )
        (
            noisy_points_ecef,
            clean_points_wgs84,
            noisy_points_wgs84,
        ) = add_wgs84_height_noise(
            points_ecef, height_noise_m
        )
        if DEBUG_ENABLED:
            next_debug_cursor = debug_point_cursor + source_depth.size
            gt_point_cloud_store[
                debug_point_cursor:next_debug_cursor
            ] = clean_points_wgs84
            noisy_point_cloud_store[
                debug_point_cursor:next_debug_cursor
            ] = noisy_points_wgs84
            debug_point_cursor = next_debug_cursor

        noisy_points_camera = (
            noisy_points_ecef - camera_center_ecef
        ) @ rotation_c2w
        noisy_depth = noisy_points_camera[:, 2]
        projectable = np.isfinite(noisy_depth) & (noisy_depth > 0.0)
        if np.any(projectable):
            projected_camera = noisy_points_camera[projectable]
            projected_depth = noisy_depth[projectable]
            projected_u = fx * projected_camera[:, 0] / projected_depth + cx
            projected_v = fy * projected_camera[:, 1] / projected_depth + cy

            projected_inside_count += rasterize_points_with_z_buffer(
                z_buffer,
                projected_u,
                projected_v,
                projected_depth,
                width,
                height,
            )

            check_count = min(256, projected_depth.size)
            check_camera = np.column_stack((
                projected_depth[:check_count]
                * (projected_u[:check_count] - cx)
                / fx,
                projected_depth[:check_count]
                * (projected_v[:check_count] - cy)
                / fy,
                projected_depth[:check_count],
            ))
            check_ecef = check_camera @ rotation_c2w.T + camera_center_ecef
            expected_ecef = noisy_points_ecef[projectable][:check_count]
            projection_error = np.linalg.norm(
                check_ecef - expected_ecef, axis=1
            )
            max_projection_closure_error = max(
                max_projection_closure_error,
                float(np.max(projection_error)),
            )

        check_count = min(256, noisy_points_ecef.shape[0])
        noisy_points_wgs84 = np.asarray(
            ECEF_to_WGS84(noisy_points_ecef[:check_count]), dtype=np.float64
        )
        height_check_error = np.abs(
            noisy_points_wgs84[:, 2]
            - clean_points_wgs84[:check_count, 2]
            - height_noise_m[:check_count]
        )
        max_height_check_error = max(
            max_height_check_error,
            float(np.max(height_check_error)),
        )

        chunk_count = height_noise_m.size
        input_valid_count += chunk_count
        noise_count += chunk_count
        noise_sum += float(np.sum(height_noise_m))
        noise_square_sum += float(np.sum(height_noise_m * height_noise_m))
        noise_min = min(noise_min, float(np.min(height_noise_m)))
        noise_max = max(noise_max, float(np.max(height_noise_m)))

    if DEBUG_ENABLED:
        if debug_point_cursor != valid_input_total:
            raise AssertionError(
                "Debug point-cloud count mismatch: "
                f"saved={debug_point_cursor}, expected={valid_input_total}"
            )
        gt_point_cloud_store.flush()
        noisy_point_cloud_store.flush()

    noisy_depth_map = np.zeros(flat_depth.size, dtype=depth_map.dtype)
    output_valid = np.isfinite(z_buffer)
    noisy_depth_map[output_valid] = z_buffer[output_valid].astype(depth_map.dtype)
    noisy_depth_map = np.ascontiguousarray(
        noisy_depth_map.reshape(height, width)
    )

    OUTPUT_DEPTH_NPY_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DEPTH_NPY_PATH, noisy_depth_map)

    saved_depth = np.load(OUTPUT_DEPTH_NPY_PATH)
    if saved_depth.shape != depth_map.shape or saved_depth.dtype != depth_map.dtype:
        raise AssertionError(
            f"Unexpected saved depth format: {saved_depth.shape}, {saved_depth.dtype}"
        )
    if saved_depth.ndim != 2 or not saved_depth.flags.c_contiguous:
        raise AssertionError("Saved depth must be a C-contiguous 2D NumPy array")
    if not np.all(np.isfinite(saved_depth)) or np.any(saved_depth < 0.0):
        raise AssertionError("Saved depth must contain only finite non-negative values")
    if HEIGHT_NOISE_LIMIT_M == 0.0 and not np.array_equal(saved_depth, depth_map):
        absolute_error = np.abs(
            saved_depth.astype(np.float64) - depth_map.astype(np.float64)
        )
        raise AssertionError(
            "Zero-noise round trip changed the input depth: "
            f"max_abs_error={float(np.max(absolute_error))} m"
        )
    if max_height_check_error > 1e-5:
        raise AssertionError(
            f"WGS84 height-noise error is too large: {max_height_check_error} m"
        )
    if max_projection_closure_error > 1e-5:
        raise AssertionError(
            "Projection/back-projection closure error is too large: "
            f"{max_projection_closure_error} m"
        )

    output_valid_count = int(np.count_nonzero(output_valid))
    noise_mean = noise_sum / noise_count
    noise_variance = max(
        noise_square_sum / noise_count - noise_mean * noise_mean,
        0.0,
    )

    if DEBUG_ENABLED:
        print("debug GT point cloud WGS84:     ", gt_point_cloud_path)
        print("debug noisy point cloud WGS84:  ", noisy_point_cloud_path)
        print("point-cloud format:              ",
              f"({valid_input_total}, 3) float64 [lon_deg, lat_deg, alt_m]")
        save_depth_debug_outputs(
            depth_map, saved_depth, DEBUG_OUTPUT_DIR
        )
        save_point_cloud_visualization(
            gt_point_cloud_path,
            noisy_point_cloud_path,
            camera_center_ecef,
            lon,
            lat,
            DEBUG_OUTPUT_DIR,
        )

    print("input depth:                    ", DEPTH_NPY_PATH)
    print("pose:                           ", POSE_TXT_PATH)
    print("pose image name:                ", IMAGE_NAME)
    print("output depth:                   ", OUTPUT_DEPTH_NPY_PATH)
    print("output format:                  ", saved_depth.shape, saved_depth.dtype)
    print("output C-contiguous:            ", saved_depth.flags.c_contiguous)
    print("matches renderer depth format: ", (
        saved_depth.shape == depth_map.shape
        and saved_depth.dtype == depth_map.dtype
        and saved_depth.ndim == depth_map.ndim
    ))
    print("random seed:                    ", RANDOM_SEED)
    print("height noise range (m):         ", [-HEIGHT_NOISE_LIMIT_M, HEIGHT_NOISE_LIMIT_M])
    print("actual noise min/max (m):       ", [noise_min, noise_max])
    print("actual noise mean/std (m):      ", [noise_mean, np.sqrt(noise_variance)])
    print("valid input points:             ", input_valid_count)
    print("projected centers inside image: ", projected_inside_count)
    print("valid output pixels:            ", output_valid_count)
    print("output coverage:                ", output_valid_count / flat_depth.size)
    print("output valid depth min/max:     ", [
        float(saved_depth[saved_depth > 0.0].min()),
        float(saved_depth.max()),
    ])
    print("max WGS84 height error (m):     ", max_height_check_error)
    print("max projection closure error:   ", max_projection_closure_error)
    if HEIGHT_NOISE_LIMIT_M == 0.0:
        print("zero-noise array exactly equal: ", np.array_equal(saved_depth, depth_map))
    print("PASS: noisy point cloud was rasterized to a PiLoT depth map.")


if __name__ == "__main__":
    main()
