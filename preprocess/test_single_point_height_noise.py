from pathlib import Path

import numpy as np

from get_depth import get_depth_from_points3D
from transform import ECEF_to_WGS84, WGS84_to_ECEF, get_matrix


# 只需修改这里的输入参数。
DEPTH_NPY_PATH = Path(
    "/media/amax/PS2000/Test/depth/switzerland_seq4@8@sunny@200/0_0.npy"
)
POSE_TXT_PATH = Path(
    "/media/amax/PS2000/Test/poses/switzerland_seq4@8@sunny@200.txt"
)
IMAGE_NAME = "0_0.png"
CAMERA_PARAMS = [1920, 1080, 2317.6, 2317.6, 960.0, 540.0]
HEIGHT_NOISE_LIMIT_M = 5.0
RANDOM_SEED = 20260713


class PinholeCamera:
    def __init__(self, fx, fy, cx, cy):
        self.f = (fx, fy)
        self.c = (cx, cy)


def load_pose(pose_path, image_name=None):
    with pose_path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 7:
                raise ValueError(
                    "Each pose line must be: image_name lon lat alt roll pitch yaw"
                )
            if image_name is not None and parts[0] != image_name:
                continue

            lon, lat, alt, roll, pitch, yaw = map(float, parts[1:])
            return parts[0], np.array(
                [lon, lat, alt, roll, pitch, yaw], dtype=np.float64
            )

    if image_name is None:
        raise ValueError(f"No pose found in {pose_path}")
    raise ValueError(f"Image {image_name!r} was not found in {pose_path}")


def make_intrinsic_matrix(fx, fy, cx, cy):
    return np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def backproject_pixel(pixel_uv, depth, K, T_c2w):
    pixel_h = np.array([pixel_uv[0], pixel_uv[1], 1.0], dtype=np.float64)
    ray_camera = np.linalg.inv(K) @ pixel_h
    return T_c2w[:3, 3] + depth * (T_c2w[:3, :3] @ ray_camera)


def project_point(point_ecef, K, T_c2w):
    point_camera = T_c2w[:3, :3].T @ (point_ecef - T_c2w[:3, 3])
    depth = float(point_camera[2])
    if depth <= 0.0:
        raise ValueError(f"Noisy point is behind the camera: depth={depth}")

    pixel_h = K @ point_camera
    pixel_uv = pixel_h[:2] / pixel_h[2]
    return pixel_uv, depth, point_camera


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    camera_width, camera_height, fx, fy, cx, cy = CAMERA_PARAMS

    depth_map = np.squeeze(np.load(DEPTH_NPY_PATH))
    if depth_map.ndim != 2:
        raise ValueError(f"Depth must have shape [H, W], got {depth_map.shape}")
    if depth_map.shape != (camera_height, camera_width):
        raise ValueError(
            "Depth shape does not match CAMERA_PARAMS: "
            f"depth={depth_map.shape}, expected={(camera_height, camera_width)}"
        )

    valid_mask = np.isfinite(depth_map) & (depth_map > 0.0)
    valid_indices = np.flatnonzero(valid_mask)
    if valid_indices.size == 0:
        raise ValueError(f"No finite positive depth was found in {DEPTH_NPY_PATH}")

    flat_index = int(rng.choice(valid_indices))
    v, u = np.unravel_index(flat_index, depth_map.shape)
    height_offset_m = float(
        rng.uniform(-HEIGHT_NOISE_LIMIT_M, HEIGHT_NOISE_LIMIT_M)
    )

    source_depth = float(depth_map[v, u])

    pose_name, pose = load_pose(POSE_TXT_PATH, IMAGE_NAME)
    lon, lat, alt, roll, pitch, yaw = pose

    # Match PiLoT preprocessing: external order is roll/pitch/yaw, while
    # get_matrix receives [pitch, roll, yaw] and returns ECEF camera-to-world.
    T_c2w = get_matrix(
        [lon, lat, alt],
        [pitch, roll, yaw],
        origin=[0.0, 0.0, 0.0],
        mode="c2w",
    )

    K = make_intrinsic_matrix(fx, fy, cx, cy)
    camera = PinholeCamera(fx, fy, cx, cy)
    source_pixel = np.array([u, v], dtype=np.float64)

    clean_point_ecef = backproject_pixel(
        source_pixel, source_depth, K, T_c2w
    )
    clean_point_wgs84 = np.asarray(
        ECEF_to_WGS84(clean_point_ecef), dtype=np.float64
    )

    noisy_point_wgs84 = clean_point_wgs84.copy()
    noisy_point_wgs84[2] += height_offset_m
    noisy_point_ecef = np.asarray(
        WGS84_to_ECEF(noisy_point_wgs84), dtype=np.float64
    )
    noisy_point_wgs84_roundtrip = np.asarray(
        ECEF_to_WGS84(noisy_point_ecef), dtype=np.float64
    )

    noisy_pixel, noisy_depth, noisy_point_camera = project_point(
        noisy_point_ecef, K, T_c2w
    )
    recovered_noisy_point_ecef = backproject_pixel(
        noisy_pixel, noisy_depth, K, T_c2w
    )

    helper_depth = get_depth_from_points3D(
        noisy_point_ecef,
        noisy_pixel,
        T_c2w,
        camera,
    )[0]

    old_pixel_depth = get_depth_from_points3D(
        noisy_point_ecef,
        source_pixel,
        T_c2w,
        camera,
    )[0]
    wrong_point_from_old_pixel = backproject_pixel(
        source_pixel, old_pixel_depth, K, T_c2w
    )

    height_change = noisy_point_wgs84_roundtrip[2] - clean_point_wgs84[2]
    closure_error = np.linalg.norm(
        recovered_noisy_point_ecef - noisy_point_ecef
    )
    old_pixel_error = np.linalg.norm(
        wrong_point_from_old_pixel - noisy_point_ecef
    )
    noisy_pixel_inside = (
        0.0 <= noisy_pixel[0] < camera_width
        and 0.0 <= noisy_pixel[1] < camera_height
    )

    np.set_printoptions(precision=12, suppress=True)
    print("random seed:                 ", RANDOM_SEED)
    print("height noise range (m):      ", [-HEIGHT_NOISE_LIMIT_M, HEIGHT_NOISE_LIMIT_M])
    print("pose name:                    ", pose_name)
    print("depth image shape [H, W]:     ", depth_map.shape)
    print("source pixel [u, v]:          ", source_pixel)
    print("source depth:                 ", source_depth)
    print("clean point WGS84:            ", clean_point_wgs84)
    print("clean point ECEF:             ", clean_point_ecef)
    print("sampled height offset (m):    ", height_offset_m)
    print("actual height change (m):     ", height_change)
    print("noisy point WGS84:            ", noisy_point_wgs84)
    print("noisy WGS84 after round-trip:  ", noisy_point_wgs84_roundtrip)
    print("noisy point ECEF:             ", noisy_point_ecef)
    print("new projected pixel [u, v]:   ", noisy_pixel)
    print("new pixel inside image:        ", noisy_pixel_inside)
    print("pixel displacement [du, dv]:  ", noisy_pixel - source_pixel)
    print("new depth:                    ", noisy_depth)
    print("new camera point [X, Y, Z]:   ", noisy_point_camera)
    print("helper depth:                 ", helper_depth)
    print("new-pixel closure error (m):  ", closure_error)
    print("old-pixel reconstruction err: ", old_pixel_error)

    np.testing.assert_allclose(
        height_change, height_offset_m, rtol=0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        noisy_point_wgs84_roundtrip[:2],
        clean_point_wgs84[:2],
        rtol=0.0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        helper_depth, noisy_depth, rtol=0.0, atol=1e-8
    )
    if closure_error > 1e-5:
        raise AssertionError(
            f"Noisy point round-trip error is too large: {closure_error} m"
        )

    print("PASS: single-point WGS84 height-noise pipeline is consistent.")


if __name__ == "__main__":
    main()
