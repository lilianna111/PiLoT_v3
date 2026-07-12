


from pixloc.utils.eval import evaluate_xyz, evaluate_XYZ_EULER, evaluate
import os

target_names = [
    "DJI_20250612174308_0001_V",
    "DJI_20250612182017_0001_V",
    "DJI_20250612182732_0001_V",
    "DJI_20250612183852_0005_V",
    "DJI_20250612193930_0012_V",
    "DJI_20250612194150_0014_V",
    "DJI_20250612194903_0021_V",

]
print(f"--------------angle------------------")
for target_name in target_names:
    if os.path.exists(f"/media/amax/AE0E2AFD0E2ABE69/datasets/outputs_render/FPVLoc_dsm/{target_name}.txt"):
        print(f"--------------{target_name}------------------")
        evaluate(f"/media/amax/AE0E2AFD0E2ABE69/datasets/outputs_render/FPVLoc_dsm/{target_name}.txt", f"/media/amax/AE0E2AFD0E2ABE69/datasets/poses/{target_name}.txt")
    else:
        print(f"--------------{target_name} not found------------------")
