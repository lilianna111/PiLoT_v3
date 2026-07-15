import sys
sys.path.insert(0, "/home/amax/Documents/code/pilot_ral/PiLoT_origin")
from main import run_joint_experiment

run_joint_experiment(
    config_file        = "configs/feicuiwan_m4t.yaml",
    query_image_path   = "/media/amax/AE0E2AFD0E2ABE69/datasets/images/DJI_20250612182732_0001_V/2_0.png",
    reference_pose_txt = "/media/amax/AE0E2AFD0E2ABE69/datasets/poses/ref.txt",
    noisy_depth_path   = "/media/amax/PS2000/Test/depth_noisy/ref/0_0.npy",
    output_dir         = "/media/amax/PS2000/Test/out",
)