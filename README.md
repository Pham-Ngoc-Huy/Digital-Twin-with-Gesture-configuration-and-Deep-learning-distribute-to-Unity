# Digital Twin with Gesture Configuration and Deep Learning

Real-time hand-gesture tracking and control project for a digital-twin workflow. It measures hand joint angles with an ordinary camera instead of a sensor glove, then feeds those angles to a neural network for gesture recognition and to a digital twin in Unity.

## Project details

> [!NOTE]
>
> **Project name:** Real-time Hand-Gesture Tracking and Control
>
> **Technique:** Digital twin
>
> **Author:** Jedi (Pham Ngoc Huy)
>
> **Major:** Electrical & Computer Engineering

## What does this project do?

- **Problem:** sensor gloves (Yu et al., 2025) measure joint angles accurately but need dedicated hardware with 20 strain gauges.
- **Solution:** replace the physical sensors with "virtual sensors", the 21 3D hand landmarks that MediaPipe extracts from a camera.
- **Method:** pass the 21 landmarks through a biomechanical hand model (based on Cerveri et al., 2007) to compute each joint angle.
- **Goal:** joint angles → neural network for gesture recognition → virtual hand in Unity.

## Tech stack

- Python, NumPy, SciPy, OmegaConf
- MediaPipe, OpenCV
- Deep Learning (planned/experimental: MLP)
- Unity (3D model / digital twin)
- MATLAB / C++ (control theory and signal monitoring)
- ROS 2 (deployment/integration)

## Workflow

The diagram shows the full target system. The camera, MediaPipe and biomechanical engine stages are implemented in this repository; the MATLAB, ROS 2 and Unity stages are planned (see [Status](#status)).

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Video Camera
    participant MP as MediaPipe Node
    participant Bio as Biomechanical Engine
    participant MAT as MATLAB Controller
    participant ROS as ROS 2 Middleware
    participant Unity as Unity Digital Twin

    Cam->>MP: Push RGB Frame (~16ms)
    MP->>Bio: Extract 21 Landmarks (x, y, z)
    Note over Bio: Apply Joint Limits &<br/>Biomechanical Constraints
    Bio->>MAT: Validated Joint Vector ($Q_{valid}$)
    Note over MAT: Run EKF & Trajectory<br/>Smoothing Filter
    MAT->>ROS: Publish to /joint_states
    ROS->>Unity: Receive Joint Command
    Unity->>Unity: PhysX Kinematic Update & Render
    Unity-->>MAT: (Optional) Send Trajectory Lag & Position Error
```

## Inside the biomechanical engine

Each frame goes through 6 steps:

- **Step 1 – Capture and landmarking**
  - The camera captures an image and MediaPipe returns 21 3D hand landmarks.
- **Step 2 – Build coordinate frames**
  - Root frame of the hand: the origin is the centroid of landmarks 0, 5, 9, 17.
  - `Z` axis: from the wrist to the middle-finger MCP joint.
  - `X` axis: from the pinky to the index finger (orthogonalized).
  - `Y = Z × X`.
  - Each finger segment also gets its own local frame.
- **Step 3 – Anatomical calibration**
  - Measure segment lengths over 100–300 frames and take the median.
  - Locate each joint's center of rotation (CoR): offset by half the joint thickness along the local `Y` axis.
  - Define the axes of rotation (AoR): flexion–extension (FE) about `X`, abduction–adduction (AA) about `Y`.
- **Step 4 – Occlusion recovery and constraints**
  - Recover occluded landmarks for the 4 long fingers (the thumb currently gets a validity check only).
  - Clip angles to each joint's range of motion (RoM).
  - Joint coupling: `θ_DIP = 2/3 θ_PIP`.
  - Smooth with a 3-frame moving-average filter.
- **Step 5 – Compute joint angles**
  - 2-DoF joints (long-finger MCP, thumb CMC): XY Euler decomposition.
  - Hinge joints (PIP, DIP, thumb MCP and IP): a single flexion angle.
- **Step 6 – Validate with forward kinematics**
  - Reconstruct landmark positions from the computed joint angles.
  - Compare with the original landmarks and report RMSE in mm.

## Hand model

- **Four long fingers:** each has an MCP (2 DoF), a PIP and a DIP (1 DoF each).
- **Thumb:** a 4-DoF chain made of CMC (2), MCP (1), IP (1).
  - The CMC center of rotation sits at 12.5% of the first metacarpal length (`cmc_cor_offset_ratio: 0.125`, from Hollister et al., 1992).
  - The thumb base frame is approximated from the index MCP joint, because MediaPipe has no landmark on the trapezium.
- **Default range of motion (from Cerveri 2007):**
  - MCP flexion–extension: 0–90°
  - MCP abduction–adduction: ±15°
  - PIP: 0–110°
  - DIP: 0–90°
- **Joint thickness (from Lee et al., 2015), shared by the 4 long fingers:**
  - MCP: 17.08 mm
  - PIP: 7.31 mm
  - DIP: 4.95 mm

## Requirements

- Python `>=3.12`
- [`uv`](https://docs.astral.sh/uv/) (recommended)
- A webcam (for live pipeline)

## Local setup

```bash
# Install dependencies
uv sync

# Run tests
uv run pytest -q

# Run the live hand-tracking pipeline
uv run python main.py

# Run on a single frame
uv run python main_one_frame.py
```

## Docker (recommended on Ubuntu)

This repository includes a `Dockerfile` and `.docker-compose.yaml` for running the project in a consistent Linux environment.

### 1. Run tests in Docker

```bash
docker compose -f .docker-compose.yaml run --rm app
```

### 2. Run the live pipeline in Docker (Linux)

The live pipeline uses a webcam and OpenCV windows (`cv2.imshow`), so Docker needs camera and X11 GUI passthrough.

1. Edit `.docker-compose.yaml` and uncomment the `devices` and X11-related `environment`/`volumes` lines for the `pipeline` service.
2. Allow Docker to access your X11 display (on the host):

```bash
xhost +local:docker
```

3. Start the pipeline:

```bash
docker compose -f .docker-compose.yaml --profile pipeline run --rm pipeline
```

> [!NOTE]
>
> - If you only want to validate the processing logic, run the test container (`app`) instead of the live pipeline.
> - On non-Linux hosts, webcam/GUI passthrough settings may differ.

## Project structure

- `main.py` – runs the live pipeline
- `main_one_frame.py` – runs on a single frame
- `Dockerfile`, `.docker-compose.yaml` – container setup
- `src/camera/` – camera capture and MediaPipe hand tracking
- `src/process/` – kinematics, calibration, angle computation, constraints, FK
  - `config/cfg.yaml` – all configuration parameters
  - `base.py` – shared helpers for the palm, metacarpal and thumb-base frames
  - `frame_builders/` – root and local frames
  - `anatomical_calibration/` – segment lengths, centers and axes of rotation
  - `occlusion_recovery/` – occlusion recovery, geometrical and functional constraints
  - `angles_computation/` – joint angle computation
  - `forward_kinematics/` – reconstruction and RMSE
- `src/pipeline/` – runtime pipeline and formatters
- `src/visualizer/` – 3D hand plot
- `src/utils/` – utilities
- `test/` – pytest test suite
- `literature-review/` – reading notes
- `paper/` – 9 reference papers (PDF)
- `digital-twin-hand-gesture-with-neural-network/main.tex` – paper draft
- `system_design.md` – system design

## Configuration

All parameters live in `src/process/config/cfg.yaml`:

- Landmark indices for each finger
- Range of motion (RoM) for each joint
- Joint thickness (`joint_thickness`)
- Thumb CMC center-of-rotation ratio (`cmc_cor_offset_ratio`)

## Status

- **Done:**
  - Capture and landmarking
  - Coordinate frames, including the thumb
  - Anatomical calibration
  - Occlusion recovery for the 4 long fingers
  - Joint angle computation
  - Forward kinematics and RMSE
  - 3D visualization
- **Not yet in the repo:**
  - EKF/MLP training in MATLAB
  - ROS 2 bridge (`/joint_states`)
  - Unity PhysX digital twin
  - Paper text (`main.tex` only has the title)

## Paper-to-repo mapping

What each paper supports and what the repo uses.

### Group A – Used directly in the code

| Paper                       | What the paper provides                                                  | Where the repo uses it                                                 | How the repo differs                                                                   |
| --------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| **Cerveri et al. (2007)**   | 22-DoF hand model, frame hierarchy                                       | `frame_builders/`                                                      | The paper uses 24 reflective markers; the repo uses 21 MediaPipe landmarks             |
|                             | CoR offset by half the joint thickness                                   | `anatomical_calibration/center_of_rotation.py` (along local `Y`)       | The paper measures 4 joint thicknesses directly; the repo takes values from Lee (2015) |
|                             | FE and AA axes of rotation                                               | `anatomical_calibration/axis_of_rotation.py` (FE = `X`, AA = `Y`)      | –                                                                                      |
|                             | Range of motion, `θ_DIP = 2/3 θ_PIP`, FIR filter                         | `occlusion_recovery/functional_constraints.py` (3-frame filter)        | –                                                                                      |
|                             | Occlusion recovery (Figure 5b–d)                                         | `occlusion_recovery/occlusion_recovery.py`                             | Applied to the 4 long fingers only, not the thumb                                      |
|                             | Forward kinematics (Eq. 5) and RMSE                                      | `forward_kinematics/forward_kinematics.py`                             | –                                                                                      |
| **Lee et al. (2015)**       | Index-finger joint thickness: MCP 17.08 mm, PIP 7.31 mm, DIP 4.95 mm     | `cfg.yaml`, `joint_thickness` section                                  | Index values are applied to all 4 long fingers; the thumb is set to `0.0`              |
|                             | Its own range of motion (MCP AA 0–30°, PIP 0–90°, DIP 0–50°)             | Not used                                                               | The repo takes its range of motion from Cerveri                                        |
| **Hollister et al. (1992)** | AA axis in the first metacarpal base, `l/L = 12.5%`                      | `cfg.yaml` (`cmc_cor_offset_ratio: 0.125`) and `center_of_rotation.py` | –                                                                                      |
|                             | Two axes 72.7° apart that do not intersect; `b/B = 36.0%`, `t/T = 59.5%` | Not used                                                               | The repo merges both axes into one CoR and treats them as orthogonal                   |
| **Wu et al. (2005)**        | Trapezium frame for the thumb CMC joint                                  | `process/base.py`, function `build_thumb_base_frame`                   | Approximated from the index MCP joint because there is no trapezial landmark           |
|                             | ISB axis convention: `Y` proximal, `X` volar, `Z` radial                 | Not used as is                                                         | The repo uses `X` across the palm (FE), `Y` dorsal–palmar normal, `Z` along the finger |

### Group B – System-level target, matching parts not yet in the repo

| Paper                | What the paper provides                 | Where the repo uses it                                  | Not yet in the repo      |
| -------------------- | --------------------------------------- | ------------------------------------------------------- | ------------------------ |
| **Yu et al. (2025)** | Glove with 20 strain gauges             | The idea of replacing it with MediaPipe virtual sensors | –                        |
|                      | Per-finger 3-layer BPNN, under 1° error | –                                                       | Surrogate neural network |
|                      | Unity digital twin, 95.75% recognition  | –                                                       | Unity digital twin       |

### Group C – Background only, not in the code

| Paper                           | What the paper provides                                                                                                                | Role in the repo                                                   |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| **Buchholz & Armstrong (1992)** | Thumb CMC neutral pose (48° flexion, 38° abduction, 80° pronation); anthropometric scaling; note on error propagating to the DIP joint | Reference for the thumb model and for understanding error behavior |
| **Supuk et al. (2004)**         | Dynamic CoR estimation by optimization over marker motion                                                                              | Alternative to compare against the static thickness-based CoR      |
| **Akdağ & Baykan (2024)**       | Sign language recognition pipeline using MediaPipe, ResNet-18 and SVM                                                                  | Benchmark for gesture recognition results                          |
| **Langenderfer et al. (2004)**  | Shoulder and elbow musculoskeletal parameters, sample-size analysis                                                                    | General background, not directly about the hand                    |
