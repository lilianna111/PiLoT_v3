import numpy as np

from get_depth import get_depth_from_points3D


class TestCamera:
    def __init__(self, fx, fy, cx, cy):
        self.f = (fx, fy)
        self.c = (cx, cy)


def make_rotation_c2w():
    angle_y = np.deg2rad(18.0)
    angle_z = np.deg2rad(-27.0)

    rotation_y = np.array([
        [np.cos(angle_y), 0.0, np.sin(angle_y)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle_y), 0.0, np.cos(angle_y)],
    ])
    rotation_z = np.array([
        [np.cos(angle_z), -np.sin(angle_z), 0.0],
        [np.sin(angle_z), np.cos(angle_z), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return rotation_z @ rotation_y


def main():
    camera = TestCamera(fx=800.0, fy=820.0, cx=640.0, cy=360.0)

    render_T_c2w = np.eye(4, dtype=np.float64)
    render_T_c2w[:3, :3] = make_rotation_c2w()
    render_T_c2w[:3, 3] = np.array(
        [1_200_000.0, -4_700_000.0, 4_000_000.0], dtype=np.float64
    )

    points_2D = np.array([
        [640.0, 360.0],
        [800.0, 400.0],
        [120.0, 700.0],
    ], dtype=np.float64)
    expected_depth = np.array([10.0, 25.0, 60.0], dtype=np.float64)

    fx, fy = camera.f
    cx, cy = camera.c
    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    pixels_h = np.concatenate(
        [points_2D, np.ones((points_2D.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    rays_camera = (np.linalg.inv(K) @ pixels_h.T).T

    R_c2w = render_T_c2w[:3, :3]
    t_c2w = render_T_c2w[:3, 3]
    rays_world = (R_c2w @ rays_camera.T).T

    # Same back-projection equation as preprocess/get_depth.py::get_3D_samples.
    points_3D = t_c2w + expected_depth[:, None] * rays_world

    recovered_depth = get_depth_from_points3D(
        points_3D,
        points_2D,
        render_T_c2w,
        camera,
    )

    reconstructed_points_3D = (
        t_c2w + recovered_depth[:, None] * rays_world
    )
    camera_points = (R_c2w.T @ (points_3D - t_c2w).T).T
    euclidean_range = np.linalg.norm(points_3D - t_c2w, axis=1)
    world_z_difference = points_3D[:, 2] - t_c2w[2]

    np.set_printoptions(precision=12, suppress=True)
    print("expected depth:       ", expected_depth)
    print("recovered depth:      ", recovered_depth)
    print("camera-frame Z:       ", camera_points[:, 2])
    print("Euclidean ray range:  ", euclidean_range)
    print("world Z difference:   ", world_z_difference)
    print(
        "max depth error:      ",
        np.max(np.abs(recovered_depth - expected_depth)),
    )
    print(
        "max 3D closure error: ",
        np.max(np.abs(reconstructed_points_3D - points_3D)),
    )

    np.testing.assert_allclose(
        recovered_depth, expected_depth, rtol=0.0, atol=1e-8
    )
    np.testing.assert_allclose(
        recovered_depth, camera_points[:, 2], rtol=0.0, atol=1e-8
    )
    np.testing.assert_allclose(
        reconstructed_points_3D, points_3D, rtol=0.0, atol=1e-8
    )

    print("PASS: depth and 3D back-projection are mutually consistent.")


if __name__ == "__main__":
    main()
