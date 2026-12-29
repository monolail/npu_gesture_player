# NPU Gesture Player — DEEPX DX-M1 기반 비접촉 손동작 미디어 제어기

![DEEPX DX-M1](https://img.shields.io/badge/NPU-DEEPX%20DX--M1-143A5C)
![Platform](https://img.shields.io/badge/Board-Orange%20Pi%205%20Plus-0B7A55)
![SDK](https://img.shields.io/badge/SDK-DX--All--Suite%20v2.3.0-2563EB)
![Speedup](https://img.shields.io/badge/Async%20Speedup-3.93x%20(58.2%20FPS)-16A34A)
![License](https://img.shields.io/badge/License-MIT-64748B)

교육키트(**Orange Pi 5 Plus + DEEPX DX-M1 NPU**)에서 실시간으로 자세와 손 관절 21점을 추론하여, **한 손을 어깨보다 높이 들었을 때만 10가지 손동작으로 동영상을 비접촉 제어**하는 온디바이스 AI 프로젝트입니다.

![Dashboard Preview](docs/dashboard_preview.png)

> 📎 최종 발표 자료: [docs/presentation.pdf](docs/presentation.pdf) | 실측 벤치마크 원본 로그: [benchmarks/measure_result.txt](benchmarks/measure_result.txt)

---

## 주요 특징

- **오작동 방지 손 들기 게이트**: 한 손의 손목이 어깨보다 높이 올라간 상태가 `0.40초` 이상 유지될 때만 2단계 손 모델을 활성화 (손을 내리거나 두 손을 동시에 들면 무시 → 불필요한 NPU 호출 21.5% 절감 및 오작동 방지)
- **이기종 3단계 AI 파이프라인**: 무거운 비전 모델 2개(`YOLOv8s-pose`, `MediaPipe Hands Lite`)는 **DEEPX NPU**에서 실행하고, 21점 좌표 분류기(`gesture.npz` + `OK` 기하 규칙)는 **CPU(0.31ms)**에서 실행
- **Async 비동기 파이프라이닝**: 1단계 자세 추정에 `run_async` / `wait` (`depth=3`)을 적용해 동일 495프레임 영상 기준 **14.8 FPS → 58.2 FPS (3.93배 향상)** 달성
- **사용자 맞춤(Custom) 인터페이스**:
  - **오른손잡이 / 왼손잡이 모드 실시간 전환** (`H` 키 또는 상단 배지 클릭)
  - **5대 기능별 개별 ON / OFF 커스텀** (`1~5` 키 또는 표의 해당 행 클릭)
  - **볼륨 · 밝기 점진 가속** (초반 `±1%` 정밀 조절 → 지속 유지 시 `±2% → ±4% → ±6%` 자동 가속, 밝기 `10~100%`)
  - **4초 안전 종료 카운트다운** (실수 종료 방지)
  - **전체 한글 2단 대시보드 UI** (`NanumGothic` 폰트 내장, `F` 키 전체화면 전환, 스피커 없는 키트용 오디오 이퀄라이저, 실습 샘플 영상 자동 탐지 + `V` 키 전환, 2.5초 자리 비움 자동 일시정지)

---

## 시스템 아키텍처 (AI Pipeline)

```mermaid
flowchart LR
    A["USB 카메라<br/>(480×640×3 BGR)"] --> B["전처리 (CPU)<br/>RGB + Letterbox 640×640"]
    B --> C["1단계: YOLOv8s-pose<br/>DEEPX NPU (255.1 FPS)<br/>Sync / Async depth=3"]
    C --> D{"어깨 위 한 손<br/>0.40초 유지?"}
    D -- 아니오 --> H["대기 / 자리 비움 감지"]
    D -- 예 --> E["회전 정렬 손 크롭 (CPU)<br/>Affine 224×224 RGB"]
    E --> F["2단계: MediaPipe Hands Lite<br/>DEEPX NPU (4,435.4 FPS)<br/>손 관절 21점 추출"]
    F --> G["3단계: 하이브리드 분류 (CPU, 0.31ms)<br/>1순위 OK 기하 규칙 / 2순위 HaGRIDv2 MLP"]
    G --> I["한글 2단 대시보드 플레이어<br/>10가지 명령 · 가속 · 커스텀 ON/OFF"]
```

### 사용 모델 구성

| 단계 | 모델 | 실행 장치 | 입력 → 출력 | 단독 FPS (`run_model`) | 비고 |
|---|---|---|---|---|---|
| **1단계 (자세)** | `yolov8s_pose.dxnn` | **DEEPX NPU** (`npu_0→cpu_0`) | `[1,640,640,3] uint8` → `[1,56,8400] float32` | **255.05 FPS** | `yolov8-x-pose`(50.43 FPS) 대비 5.06배 빠름, 153.06 MB |
| **2단계 (손 관절)** | `mediapipe-hands-lite_224x224.dxnn` | **DEEPX NPU** (`npu_0→cpu_0`) | `[1,224,224,3] uint8` → `[1,63]×2, [1,1]×2` | **4,435.38 FPS** | 미존재 시 `HandLandmarkLite_1.dxnn`(4,963.27 FPS) 자동 대체 |
| **3단계 (분류)** | `gesture.npz` + `OK` 규칙 | **CPU** (NumPy) | `42` → `128 → 64 → 7` (14,215 params) | **3,225 FPS** (`0.31 ms`) | HaGRIDv2 105,000건 학습, 시험 정확도 **99.5%** (규칙 85.0%) |

---

## 실측 성능 분석 (Orange Pi 5 Plus + DEEPX DX-M1)

동일한 녹화 영상(`495프레임`)을 교육키트에서 `bash measure.sh`로 측정한 결과입니다.

| 실험 조건 | `pose(NPU)` | `hand(NPU)` | `gesture` | 손 추론 횟수 | 실행 명령 | **앱 전체 FPS** |
|---|---:|---:|---:|---:|---:|---:|
| Sync (기본, 게이트 ON, MLP+OK) | 60.96 ms | 3.48 ms | 0.31 ms | 375회 | 19건 | **14.8 FPS** |
| **Async (`--async`, depth=3)** | **11.04 ms** | 3.67 ms | 0.32 ms | 375회 | **19건 (동일)** | **58.2 FPS (3.93배 ↑)** |
| Gate OFF (`--no-gate`) | 61.44 ms | 3.65 ms | 0.30 ms | 478회 (+27.5%) | 21건 (+2건 오작동) | 14.5 FPS |
| 규칙 분류 (`--rule`) | 63.59 ms | 3.60 ms | 0.24 ms | 375회 | 19건 | 14.2 FPS |

- **직접 학습 모델(`gesture.npz`) 성능**: HaGRIDv2 시험 데이터 21,000건 기준 전체 정확도 **99.5%**, `'동작 아님(no_gesture)'` 정상 차단율 **99.2%** (단순 손가락 규칙 1.3% 대비 대폭 개선). *(데이터셋 출처: [HaGRIDv2](https://github.com/hukenovs/hagrid))*

---

## 10가지 손동작 및 단축키

한 손을 어깨 위로 `0.40초` 들면 조작이 켜지고, 동작을 `0.35초` 유지하면 실행됩니다. *(기본 오른손잡이 기준, 왼손잡이 모드에서는 좌우 완전 반전)*

| 번호 | 손 모양 | 오른손 (주 손) | 왼손 (보조 손) | 동작 특성 |
|---|---|---|---|---|
| `1` | ✋ **손바닥 (`PALM`)** | 재생 / 일시정지 | **완전 종료 (4초 유지)** | 종료 시 빨간 카운트다운 표시 |
| `2` | ☝️ **검지 (`ONE`)** | **볼륨 +** | **볼륨 -** | 유지 시 `±1 → ±2 → ±4 → ±6%` 자동 가속 (`0~100%`) |
| `3` | ✌️ **브이 (`PEACE`)** | **5초 앞으로** | **5초 뒤로** | 1회 실행 |
| `4` | 👌 **오케이 (`OK`)** | **밝기 +** | **밝기 -** | 유지 시 `±1 → ±2 → ±4 → ±6%` 자동 가속 (`10~100%`) |
| `5` | 🤘 **록 (`ROCK`)** | 속도 +0.25x | 속도 -0.25x | `0.50x ~ 2.00x` |
| - | ✊ **주먹 (`FIST`)** | 쉬는 동작 | 쉬는 동작 | 명령 초기화 |

### 키보드 & 마우스 조작
- **`H` / 상단 모드 배지 클릭**: 오른손잡이 ↔ 왼손잡이 모드 실시간 전환
- **`1~5` / 명령 표 행 클릭**: 각 기능 개별 ON / OFF 토글
- **`F`**: 전체화면 ↔ 창모드 전환 (`--fullscreen` 옵션 지원)
- **`V` / 플레이어 화면 클릭**: 자동 탐지된 실습 영상 전환
- **`Q` / `ESC`**: 종료

---

## 설치 및 실행 방법 (DEEPX 교육키트)

### 1. 환경 준비
- 하드웨어: Orange Pi 5 Plus + DEEPX DX-M1 NPU + USB 웹캠
- 소프트웨어: `DX-All-Suite v2.3.0` (`yolov8s_pose.dxnn`, `mediapipe-hands-lite_224x224.dxnn` 또는 `HandLandmarkLite_1.dxnn` 키트 내장)

```bash
git clone https://github.com/monolail/npu_gesture_player.git ~/Workspace/npu_gesture_player
cd ~/Workspace/npu_gesture_player
source ~/Workspace/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate
pip install -r requirements.txt
```

### 2. 실행
```bash
chmod +x run.sh measure.sh
./run.sh                    # 기본 실행 (웹캠 0번, 실습 영상 자동 탐지)
./run.sh 0 --async          # 비동기 고속 모드 (58.2 FPS)
./run.sh 0 --fullscreen     # 전체화면으로 시작
./run.sh 0 --left-handed    # 왼손잡이 모드로 시작
./run.sh 0 -p sample.mp4    # 특정 동영상 파일 지정 재생
```

### 3. 성능 벤치마크 재현
```bash
./run.sh 0 --record in.mp4  # 테스트용 입력 영상 녹화 (q로 종료)
bash measure.sh             # parse_model / run_model / Sync·Async 일괄 측정
```

---

## 디렉터리 구조

```text
npu_gesture_player/
├── main.py                      # 메인 프로그램 (NPU 2-Stage + 하이브리드 OK/MLP + 한글 대시보드 UI)
├── gesture.npz                  # HaGRIDv2 학습 손동작 분류 모델 가중치 (42→128→64→7)
├── gesture.onnx                 # 분류 모델 ONNX 내보내기 파일
├── run.sh                       # 교육키트 원클릭 실행 스크립트
├── measure.sh                   # 모델 분석 및 Sync/Async 일괄 벤치마크 스크립트
├── requirements.txt             # Python 의존 패키지
├── fonts/
│   ├── NanumGothic.ttf          # 한글 UI 내장 폰트
│   └── NanumGothicBold.ttf
├── training/
│   ├── train_gesture.py         # HaGRIDv2 105,000건 학습 스크립트
│   └── train_result.json        # 에폭별 학습 로그 및 7×7 혼동행렬
├── benchmarks/
│   └── measure_result.txt       # DEEPX DX-M1 실측 결과 로그
├── docs/
│   ├── presentation.pdf         # 최종 발표 자료 (3.1 ~ 3.5)
│   └── dashboard_preview.png    # 대시보드 UI 미리보기
├── LICENSE
└── README.md
```

---

## 팀원
- 경희대학교 **김민균**, **이호준**
