#!/usr/bin/env bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

target_names=(
  "DJI_20250612182732_0001_V"
  "DJI_20250612183852_0005_V"
)

CONFIG="/home/amax/Documents/code/pilot_ral/PiLoT_origin/configs/feicuiwan_m4t.yaml"
MAIN="/home/amax/Documents/code/pilot_ral/PiLoT_origin/main.py"

for name in "${target_names[@]}"; do
  echo "==== Joint BA: $name ===="
  python "$MAIN" --config "$CONFIG" --name "$name" --joint
  echo "==== 完成: $name ===="
done
