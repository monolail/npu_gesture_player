#!/bin/bash
# 발표 자료에 쓸 값을 한 번에 모아 measure_result.txt에 저장
cd "$(dirname "$0")"
source ~/Workspace/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate
E=~/Workspace/dx-app-examples/assets/models
A=~/Workspace/air_opi_scenarios/models
{
  for m in $E/yolov8s_pose.dxnn $A/yolov8-x-pose_640x640.dxnn $A/mediapipe-hands-lite_224x224.dxnn $E/HandLandmarkLite_1.dxnn; do
    echo "########## $m"
    [ -f "$m" ] || { echo "파일 없음"; continue; }
    parse_model -m "$m" -v
    run_model -m "$m" -l 100 | tail -4
  done
  if [ -f in.mp4 ]; then
    for o in "" "--async" "--no-gate" "--rule"; do
      echo "########## main.py -i in.mp4 $o"
      python main.py -i in.mp4 --no-show $o
    done
  else
    echo "in.mp4가 없어 앱 비교는 건너뜀 (python main.py -i 0 --record in.mp4 로 먼저 녹화)"
  fi
} 2>&1 | tee measure_result.txt
