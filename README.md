# L2MswarmCtrl: Safe and Interactive Drone Swarm Control with LLMs

This repository presents a language-driven control framework for Crazyflie 2.1 swarms. A user describes a swarm behavior in natural language; LLM agents turn it into a sequence of motion primitives, generating new primitives when the library does not cover the request. The resulting waypoints are made collision-free by the [axswarm](https://github.com/utiasDSL/axswarm) trajectory optimizer and checked in the [Crazyflow](https://github.com/utiasDSL/crazyflow) simulator with a control barrier function (CBF) safety filter before they are flown on the real drones, as enforcement of safety.

- [Pipeline](#pipeline)
- [Installation](#installation)
- [Running](#running)
- [Deployment](#deployment)
- [Repository structure](#repository-structure)
- [Citing](#citing)

## Pipeline

1. **Router**: an LLM checks whether the command can be built from the existing motion
   primitives (`swarm_gpt/data/primitives.yaml`) or whether new primitives are needed.
2. **Primitive generation**: for missing behaviors, a multi-stage LLM pipeline designs,
   writes, statically checks, tests at runtime and reviews a new primitive. Accepted primitives
   are added to `swarm_gpt/core/motion_primitives.py` and become available immediately.
3. **Choreographer**: an LLM composes the primitives into a choreography, which is converted into
   time-stamped waypoints for each drone.
4. **Trajectory optimization**: axswarm turns the waypoints into smooth, collision-free
   trajectories within the flight-area limits in `swarm_gpt/data/settings.yaml`.
5. **Safety-filtered simulation**: the trajectories are simulated in Crazyflow with a CBF safety
   filter (QP solved with OSQP) that enforces a minimum separation between drones.
6. **Corrected trajectories**: the filtered positions are smoothed into new trajectories, which
   are simulated again without the filter. These corrected trajectories are the ones replayed and
   deployed.
7. **Deployment**: the corrected trajectories are streamed to the Crazyflies through Crazyswarm2
   (ROS 2).

## Installation

[![Pixi Badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.sh)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-blue.svg)](https://docs.ros.org/en/humble/)

The environment is managed with [Pixi](https://pixi.sh) and includes Python 3.11, ROS 2 Humble
(RoboStack), colcon and the Crazyflow simulator.

### Prerequisites

- Linux x64
- [Pixi](https://pixi.sh/latest/installation/)
- An OpenAI API key

### Setup

Clone the repository and enter the environment:
```bash
git clone https://github.com/mboanini/swarmGPT_mb.git
cd swarmGPT_mb
pixi shell
```
On the first run Pixi reports that `install/setup.bash` and `openai_api_key.sh` are missing; both
are created in the next steps.

Create `openai_api_key.sh` in the repository root (it is git-ignored and sourced by `pixi shell`):
```bash
export OPENAI_API_KEY="your-api-key-here"
```

Build Crazyswarm2 (included in `submodules/crazyswarm2`), then restart the shell so that
`install/setup.bash` is sourced:
<!-- CHECK: replace with the exact build commands used on the workstation -->
```bash
colcon build --symlink-install --base-paths submodules/crazyswarm2
exit
pixi shell
```

Install axswarm, SwarmGPT and the QP solver used by the safety filter:
<!-- CHECK: remove the osqp/qpsolvers line once they are added to pixi.toml -->
```bash
git clone https://github.com/utiasDSL/axswarm.git submodules/axswarm
pip install -e .
pip install -e ./submodules/axswarm
pip install osqp qpsolvers
```
axswarm is installed last because it requires `numpy>=2.0`.

## Running

Inside `pixi shell`, from the repository root:
```bash
python swarm_gpt/launch.py
```
Optional arguments:
```bash
python swarm_gpt/launch.py --model_id="gpt-6-luna"
```
Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`).

## Commands
```
#Terminal 1

source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash

cd /data/home/crazyflie/crazyflie-firmware
make bindings_python
export PYTHONPATH="$PWD/build:$PYTHONPATH"
python3 -c "import cffirmware; print(cffirmware.__file__)"

#for simulation
ros2 launch crazyflie launch.py backend:=sim
#for deployment
ros2 launch crazyflie launch.py

#Terminal 2

conda activate ros_env
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash

export OPENAI_API_KEY='your-api-key'
python swarm_gpt/launch.py
```

### Using the interface

1. **Describe the behavior** in natural language (e.g. "form a circle, then spiral upward") and
   send it. New primitives are generated automatically if needed.
2. **▶ Simulate**: runs axswarm, the CBF-filtered simulation and the simulation of the corrected
   trajectories.
3. **↻ Replay**: replays the corrected trajectories.
4. **✎ Refine motion**: asks the LLM to modify the current choreography in terms of parameters.
5. **Fly with real drones ↗**: deploys the corrected trajectories (see [Deployment](#deployment)).

Primitive generation modifies tracked files (`swarm_gpt/core/motion_primitives.py`,
`swarm_gpt/data/primitives.yaml`, `swarm_gpt/data/prompt_generated_primitives.yaml`). To discard
generated primitives:
```bash
git checkout swarm_gpt/core/motion_primitives.py swarm_gpt/data/primitives.yaml swarm_gpt/data/prompt_generated_primitives.yaml
```
<!--
## Deployment

The drones are localized with the Bitcraze Loco Positioning System (LPS), using the onboard
Kalman state estimator and the Mellinger controller. The swarm (IDs, radio URIs, initial
positions and firmware parameters) is configured in `config/crazyflies.yaml`.

The Crazyswarm2 server must be running **before** SwarmGPT is started:

1. In a first terminal (inside `pixi shell`):
```bash
   ros2 launch launch/hover_swarm.launch.py
```
2. In a second terminal, launch SwarmGPT as described in [Running](#running).
3. Generate the choreography and run **▶ Simulate**. Deployment is allowed only for the corrected
   trajectories of the current simulation.
4. Click **Fly with real drones ↗**: the drones take off, move to their initial positions, fly the
   corrected trajectories and land.
-->

## Repository structure

```
config/crazyflies.yaml        Crazyswarm2 swarm configuration
launch/hover_swarm.launch.py  ROS 2 launch file (crazyflie_server, joy, rviz2)
swarm_gpt/
  launch.py                   entry point (Gradio interface)
  core/
    router.py                 routing between existing and new primitives
    agent_b/                  pipeline that generates new motion primitives
    choreographer.py          LLM choreography -> waypoints
    motion_primitives.py      motion primitive library
    backend.py                axswarm, CBF-filtered simulation, corrected trajectories, deploy
    sim.py                    axswarm simulation
    drone_controller.py       interface to the real drones (Crazyswarm2)
  data/                       prompts, primitive descriptions and settings
  ui/                         Gradio interface
```
Music playback (`music/`, `swarm_gpt/utils/music*`) and `config/motion_capture.yaml` are legacy
parts of the original SwarmGPT and are not used by this pipeline - everything is commented.

## Citing

This work started from SwarmGPT.
```bibtex
@article{schuck2025swarmgpt,
  title={SwarmGPT: Combining Large Language Models with Safe Motion Planning for Drone Swarm Choreography},
  author={Schuck, Martin and Dahanaggamaarachchi, Dinushka Orrin and Sprenger, Ben and Vyas, Vedant and Zhou, Siqi and Schoellig, Angela P.},
  journal={IEEE Robotics and Automation Letters},
  year={2025},
  publisher={IEEE}
}
```