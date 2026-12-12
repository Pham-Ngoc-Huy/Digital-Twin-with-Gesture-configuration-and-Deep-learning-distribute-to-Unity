# Digital Twin with Gesture Configuration and Deep Learning

Real-time hand-gesture tracking and control project for a digital-twin workflow.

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

## Tech stack

- Python, NumPy, SciPy, OmegaConf
- MediaPipe, OpenCV
- Deep Learning (planned/experimental: MLP)
- Unity (3D model / digital twin)
- MATLAB / C++ (control theory and signal monitoring)
- ROS 2 (deployment/integration)

## Workflow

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

## Project structure (main)

- `src/camera/` - camera capture and MediaPipe hand tracking
- `src/process/` - kinematics, calibration, angle computation, constraints, FK
- `src/pipeline/` - runtime pipeline and formatters
- `test/` - pytest test suite
