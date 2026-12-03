#!/bin/bash
set -euo pipefail

if [ -n "${SEG_DEBUG:-}" ]; then
  set -x
fi

cd "$WEST_SIM_ROOT"
mkdir -p "$WEST_CURRENT_SEG_DATA_REF"
cd "$WEST_CURRENT_SEG_DATA_REF"

ln -sf "$WEST_SIM_ROOT/common_files/seg_config.json" .
ln -sf "$WEST_SIM_ROOT/common_files/build_system.py" .
ln -sf "$WEST_SIM_ROOT/common_files/cv_families.py" .
sed "s/RAND/$WEST_RAND16/g" "$WEST_SIM_ROOT/common_files/production.py" > production.py

: "${WM_PROCESS_INDEX:=0}"
NGPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 0)
if [ "$NGPUS" -gt 0 ]; then
  GPU_IDX=$(( WM_PROCESS_INDEX % NGPUS ))
  export CUDA_VISIBLE_DEVICES=$GPU_IDX
fi

python production.py
python "$WEST_SIM_ROOT/common_files/cv.py"
cat cv.dat > "$WEST_PCOORD_RETURN"
cp "$WEST_SIM_ROOT/common_files/bstate.pdb" "$WEST_TRAJECTORY_RETURN"
cp seg.dcd "$WEST_TRAJECTORY_RETURN"
cp "$WEST_SIM_ROOT/common_files/bstate.pdb" "$WEST_RESTART_RETURN"
cp seg.xml "$WEST_RESTART_RETURN/parent.xml"
cp seg.log "$WEST_LOG_RETURN"
rm -f cv.dat production.py
