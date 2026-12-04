#!/bin/bash

if [ -n "${SEG_DEBUG:-}" ]; then
  set -x
  env | sort
fi

cd "$WEST_SIM_ROOT"
mkdir -pv "$WEST_CURRENT_SEG_DATA_REF"
cd "$WEST_CURRENT_SEG_DATA_REF"

for pdb in "$WEST_SIM_ROOT"/common_files/*.pdb; do
  [ -f "$pdb" ] && ln -sf "$pdb" .
done
ln -sf "$WEST_SIM_ROOT/common_files/seg_config.json" .
ln -sf "$WEST_SIM_ROOT/common_files/build_system.py" .
if [ -f "$WEST_SIM_ROOT/common_files/cv_families.py" ]; then
  ln -sf "$WEST_SIM_ROOT/common_files/cv_families.py" .
fi

if [ "$WEST_CURRENT_SEG_INITPOINT_TYPE" = "SEG_INITPOINT_CONTINUES" ]; then
  sed "s/RAND/$WEST_RAND16/g" "$WEST_SIM_ROOT/common_files/production.py" > production.py
  ln -sf "$WEST_PARENT_DATA_REF/seg.xml" ./parent.xml
elif [ "$WEST_CURRENT_SEG_INITPOINT_TYPE" = "SEG_INITPOINT_NEWTRAJ" ]; then
  sed "s/RAND/$WEST_RAND16/g" "$WEST_SIM_ROOT/common_files/production.py" > production.py
  if [ -f "$WEST_PARENT_DATA_REF/bstate.xml" ]; then
    ln -sf "$WEST_PARENT_DATA_REF/bstate.xml" ./parent.xml
  else
    ln -sf "$WEST_PARENT_DATA_REF" ./parent.xml
  fi
fi

: "${WM_PROCESS_INDEX:=0}"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -ra _DEVS <<< "$CUDA_VISIBLE_DEVICES"
  if [ "${#_DEVS[@]}" -gt 0 ]; then
    export CUDA_VISIBLE_DEVICES="${_DEVS[$(( WM_PROCESS_INDEX % ${#_DEVS[@]} ))]}"
  fi
elif command -v nvidia-smi >/dev/null 2>&1; then
  NGPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
  if [ "${NGPUS:-0}" -gt 0 ]; then
    export CUDA_VISIBLE_DEVICES=$(( WM_PROCESS_INDEX % NGPUS ))
  else
    export CUDA_VISIBLE_DEVICES=""
  fi
else
  export CUDA_VISIBLE_DEVICES=""
fi

python production.py
python "$WEST_SIM_ROOT/common_files/cv.py"
cat cv.dat > "$WEST_PCOORD_RETURN"
rm -f cv.dat production.py
