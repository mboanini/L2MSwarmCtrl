"""Backend module for the swarm_gpt web app."""

from __future__ import annotations

import json
import logging
import os
import pickle
import subprocess
import sys
import tempfile
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Literal, ParamSpec, TypeVar

import numpy as np
import yaml
from scipy.interpolate import make_smoothing_spline

import swarm_gpt.core.motion_primitives as _mp_module

from swarm_gpt.core import Choreographer, DroneController
from swarm_gpt.core.agent_b.pipeline import Pipeline
from swarm_gpt.core.agent_b.primitive_writer import register_with_router, write_descriptions_to_yaml, write_to_file
from swarm_gpt.core.sim import simulate_axswarm
from swarm_gpt.exception import LLMException

_PRIMITIVES_PATH = Path(__file__).resolve().parent / "motion_primitives.py"

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

colors = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.7, 0.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 0.5],
]

P = ParamSpec("P")
R = TypeVar("R")


def correct_velocity(positions, nominal_velocity, dt):
    """Filter one swarm (N, 3), checking OSQP's result in the input precision."""
    from osqp import OSQPException
    from qpsolvers import solve_qp
    from qpsolvers.exceptions import SolverError
    from scipy import sparse

    positions = np.asarray(positions)
    nominal_velocity = np.asarray(nominal_velocity)
    dtype = np.result_type(positions.dtype, nominal_velocity.dtype, np.float32)
    positions = positions.astype(dtype, copy=False)
    nominal_velocity = nominal_velocity.astype(dtype, copy=False)
    n = len(positions)
    d_safe, kz, alpha, tol = 0.20, 2.5, 4.0, 1e-4  # Same as CBFSim.
    w = np.array([1.0, 1.0, 1.0 / kz**2], dtype=dtype)
    G, hb = [], []
    for i in range(n):
        for j in range(i + 1, n):
            d = positions[i] - positions[j]
            h_val = np.sum(w * d**2) - dtype.type(d_safe**2)
            Lf_h = 0
            g_i = np.zeros((3, 3 * n), dtype=dtype)
            g_j = np.zeros((3, 3 * n), dtype=dtype)
            g_i[:, 3*i:3*i+3] = np.eye(3)
            g_j[:, 3*j:3*j+3] = np.eye(3)
            Lg_h = (2.0 * w * d) @ (g_i - g_j)
            G.append(-Lg_h)
            hb.append(Lf_h + min(alpha, 1.0 / float(dt)) * h_val)
    G = np.asarray(G, dtype=dtype).reshape(-1, 3 * n)
    hb = np.asarray(hb, dtype=dtype)
    candidate = nominal_velocity.reshape(-1)
    if len(G):
        try:
            candidate = solve_qp(
                sparse.eye(3 * n, format="csc"),
                -nominal_velocity.reshape(-1).astype(np.float64),
                sparse.csc_matrix(G, dtype=np.float64), hb.astype(np.float64),
                solver="osqp",
            )
        except (SolverError, OSQPException):
            candidate = None
    if candidate is None:
        candidate = np.full(3 * n, np.nan, dtype=dtype)
    # In Crazyflow this casts the solution back to the simulator precision first.
    candidate = np.asarray(candidate, dtype=dtype)
    residual = np.max(G @ candidate - hb, initial=-np.inf)
    threshold = tol * (1.0 + np.max(np.abs(hb), initial=0.0))
    fallback = not (np.all(np.isfinite(candidate)) and residual <= threshold)
    velocity = np.zeros_like(nominal_velocity) if fallback else candidate.reshape(n, 3)
    return velocity, dict(residual=float(residual), threshold=float(threshold), fallback=fallback)


def self_correct(n_retries: int) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Create a decorator that retries a function n times if it fails."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        @wraps(fn)
        def wrapper(self: AppBackend, *args: P.args, **kwargs: P.kwargs) -> R:
            assert isinstance(self, AppBackend), "self_correct decorator must be used on AppBackend"
            try:
                return fn(self, *args, **kwargs)
            except LLMException as e:
                error_message = str(e)
                for i in range(n_retries):
                    try:
                        logger.info("Reprompting due to LLM error")
                        message = "The provided response failed with the following error:"
                        message += f"\n{error_message}\n\n"
                        message += "Analyze the error, re-read the instructions and try again."
                        return self.reprompt.__wrapped__(self, message)
                    except LLMException as inner_e:
                        if i == n_retries - 1:
                            raise inner_e
                        error_message = str(inner_e)
                        continue
                raise e

        return wrapper

    return decorator


# Subprocess-based visualizer

_VIZ_SCRIPT = """
from pathlib import Path
import json
import sys, pickle, logging
logging.basicConfig(level=logging.WARNING)

data_path = sys.argv[1]
with open(data_path, "rb") as f:
    payload = pickle.load(f)

splines   = payload["splines"]    # dict drone -> list of scipy splines
settings  = payload["settings"]
duration  = payload["duration"]

output_dir = Path(payload["output_dir"])
output_dir.mkdir(parents=True, exist_ok=True)

CBF_MODE = payload.get("cbf_mode", "osqp")
if CBF_MODE not in ("off", "osqp"):
    raise ValueError(f"Unknown CBF mode: {CBF_MODE}")

from collections import deque
import time
import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.control import Control
from crazyflow.sim import Physics, Sim
from swarm_gpt.utils.utils import draw_line
from swarm_gpt.core.backend import correct_velocity


from functools import partial
from crazyflow.sim.sim import (
    generate_control_fn,
    generate_wrench_fn,
    generate_physics_fn,
    generate_sync_fn,
)


class CBFSim(Sim):
    # These settings are fixed for each instance, before building the JAX functions.
    cbf_d_safe = 0.20
    cbf_kz = 2.5
    cbf_alpha = 4.0
    cbf_tol = 1e-4

    def __init__(self, *args, cbf_mode="osqp", **kwargs):
        if cbf_mode not in ("off", "osqp"):
            raise ValueError(f"Unknown CBF mode: {cbf_mode}")
        self.cbf_mode = cbf_mode
        self.last_cbf_diagnostics = None
        super().__init__(*args, **kwargs)

    def build_step_fn(self):
        control_fn = generate_control_fn(self.control)
        wrench_fn = generate_wrench_fn(self.physics)
        disturbance_fn = self.disturbance_fn
        self._original_integrate = jax.jit(generate_physics_fn(self.physics, self.integrator))
        sync_fn = generate_sync_fn(self.physics)

        @jax.jit
        def control_and_wrench(data):
            return wrench_fn(control_fn(data))

        def single_step(data, _):
            data = control_and_wrench(data)
            data = disturbance_fn(data)
            data, diagnostics = self._integrate(data)
            data = data.replace(core=data.core.replace(steps=data.core.steps + 1))
            data = sync_fn(data)
            diagnostics = dict(diagnostics, positions=data.states.pos,
                               velocities=data.states.vel,
                               steps=data.core.steps.reshape(self.n_worlds))
            return data, diagnostics

        @partial(jax.jit, static_argnames="n_steps")
        def step_jax(data, n_steps=1):
            return jax.lax.scan(single_step, data, length=n_steps)

        def step(data, n_steps=1):
            optimize_mjx_model = data.mjx_model is None
            if optimize_mjx_model:
                data = data.replace(mjx_model=self.mjx_model)
            data = self.sync_sim2mjx(data)

            if self.cbf_mode == "osqp":
                # Carry the ENTIRE corrected SimData, including controller memory,
                # from one physical substep into the next. References stay at 80 Hz.
                diagnostics = []
                for _ in range(n_steps):
                    data, sample = single_step(data, None)
                    diagnostics.append(sample)
                diagnostics = jax.tree.map(lambda *xs: jnp.stack(xs), *diagnostics)
            else:
                data, diagnostics = step_jax(data, n_steps=n_steps)
            if optimize_mjx_model:
                data = data.replace(mjx_model=None)
            self.last_cbf_diagnostics = diagnostics
            return data

        self._step = step

    def _integrate(self, data):
        dt = 1.0 / data.core.freq
        predicted = self._original_integrate(data)
        nominal_vel = predicted.states.vel

        if self.cbf_mode == "osqp":
            safe_vel, diagnostics = self.correct_velocity_osqp(
                data, nominal_vel, dt
            )
        else:
            safe_vel = nominal_vel
            diagnostics = dict(residual=jnp.full((self.n_worlds,), jnp.nan),
                               threshold=jnp.full((self.n_worlds,), jnp.nan),
                               fallback=jnp.zeros((self.n_worlds,), dtype=bool))

        result = predicted.replace(
            states=predicted.states.replace(
                pos=data.states.pos + safe_vel * dt,
                vel=safe_vel,
            )
        )
        diagnostics = dict(diagnostics, nominal_velocities=nominal_vel)
        return result, diagnostics

    def correct_velocity_osqp(self, data, nominal_vel, dt):
        velocities, diagnostics = [], []
        for p, u_nom in zip(data.states.pos, nominal_vel):
            safe, sample = correct_velocity(np.asarray(p), np.asarray(u_nom), dt)
            velocities.append(jnp.asarray(safe, dtype=u_nom.dtype))
            diagnostics.append(sample)
        safe = jnp.stack(velocities)
        diagnostics = jax.tree.map(lambda *xs: jnp.stack(xs), *diagnostics)
        return safe, diagnostics

fps          = 60
amswarm_freq = settings["axswarm"]["freq"]

sim = CBFSim(
    cbf_mode=CBF_MODE,
    n_worlds=1,
    n_drones=len(splines),
    physics=Physics.analytical,
    control=Control.state,
    freq=settings["sim_freq"],
    attitude_freq=settings["attitude_freq"],
    state_freq=settings["state_freq"],
    device="cpu",
)
sim.max_visual_geom = 100_000
sim.reset()
sim.state_control(np.random.default_rng(0).random((1, sim.n_drones, 13)))
sim.step(sim.freq // sim.control_freq)
jax.block_until_ready(sim.data)
sim.reset()
assert sim.freq % sim.control_freq == 0
reference_freq = payload.get("reference_freq") or sim.control_freq
if reference_freq <= 0 or sim.control_freq % reference_freq != 0:
    raise ValueError("Reference frequency must divide the controller frequency")
reference_stride = int(sim.control_freq / reference_freq)

vel_splines = {k: [s.derivative() for s in v] for k, v in splines.items()}
pos = np.array([[s(0) for s in splines[j]] for j in splines])[None, ...]
if payload.get("initial_positions") is not None:
    pos = np.asarray(payload["initial_positions"])[None, ...]
sim.data = sim.data.replace(
    states=sim.data.states.replace(pos=sim.data.states.pos.at[...].set(pos))
)

rng   = np.random.default_rng(0)
rgbas = rng.random((sim.n_drones, 4))
rgbas[..., 3] = 1
swarm_pos = [deque(maxlen=100) for _ in range(sim.n_drones)]


tstart   = time.time()
n_steps  = int(duration * sim.control_freq)

times, positions = [], []

try:
    for i in range(n_steps):
        ct = i / sim.control_freq

        if i % reference_stride == 0:
            des_pos = np.array([[s(ct) for s in splines[j]] for j in splines])
            des_vel = np.array([[s(ct) for s in vel_splines[j]] for j in splines])
            controls = np.concatenate(
                (des_pos, des_vel, np.zeros((sim.n_drones, 7))), axis=-1
            )[None, ...]

        if i % reference_stride == 0:
            sim.state_control(controls)
        sim.step(sim.freq // sim.control_freq)
        jax.block_until_ready((sim.data, sim.last_cbf_diagnostics))

        actual_pos = np.asarray(
            sim.data.states.pos[0]
        ).copy()

        times.append((i + 1) / sim.control_freq)
        positions.append(actual_pos)

        if payload.get("render", True) and ((i * fps) % sim.control_freq) < fps:
            for j, dq in enumerate(swarm_pos):
                dq.append(np.asarray(sim.data.states.pos[0, j]))
                draw_line(sim, np.array(dq), rgba=rgbas[j % len(rgbas)], min_size=2, max_size=5)

            sim.render()

            dt = ct - (time.time() - tstart)
            if dt > 0:
                time.sleep(dt)

finally:
    np.savez_compressed(
        output_dir / f"cbf_{CBF_MODE}.npz",
        timestamps=np.asarray(times),
        positions=np.asarray(positions),
    )

    sim.close()
"""


class AppBackend:
    """Backend class for the swarm_gpt gradio web app."""

    def __init__(
        self,
        config_file: Path,
        *,
        strict_processing: bool = True,
        strict_drone_match: bool = True,
        model_id: str = "gpt-6-luna",
        use_motion_primitives: bool = False,
    ):
        """Initialize the backend by loading the music files and initializing the choreographer.

        Args:
            config_file: Path to the config file.
            strict_processing: Flag to raise an error on waypoint collisions.
            strict_drone_match: Flag to raise an error when preset drones do not match the current
                swarm.
            model_id: The OpenAI GPT model ID.
            use_motion_primitives: If we want LLM to use motion primitives for choreography
        """
        self.root_path = Path(__file__).resolve().parents[2]
        with open(self.root_path / "swarm_gpt/data/settings.yaml", "r") as f:
            self.settings = yaml.safe_load(f)
        # Initialize drone control elements
        self.waypoints = None # High-level LLM commands
        self.splines: dict = {} # Low-level optimized commands from axswarm
        self.splines_duration: float | None = None
        self.reconstructed_splines: dict = {}
        self.reconstructed_splines_duration: float | None = None
        self._simulated_waypoints: bytes | None = None
        self._replay_kwargs: dict = {}
        
        self.drone_controller = DroneController(10) # Controller for the Crazyflie drones
        # Initialize chat elements
        self.choreographer = Choreographer(
            config_file=config_file,
            model_id=model_id,
            use_motion_primitives=use_motion_primitives,
        )
        self.mode: Literal["preset", "real"] = "real"
        # self._preset: None | str = None
        self._strict_processing = strict_processing
        self._strict_drone_match = strict_drone_match
        
        # Subprocess visualizer state
        self._viz_proc: subprocess.Popen | None = None
        self._viz_data_path: str | None = None   # temporary pickle file

    # Subprocess visualizer helpers 

    def _stop_viz(self) -> None:
        """Terminate the visualizer subprocess and clean up the temp file."""
        if self._viz_proc is not None:
            if self._viz_proc.poll() is None:          # still running
                logger.info("Terminating visualizer subprocess (pid=%d)…", self._viz_proc.pid)
                self._viz_proc.terminate()
                try:
                    self._viz_proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    logger.warning("Visualizer did not exit — killing.")
                    self._viz_proc.kill()
                    self._viz_proc.wait()
            self._viz_proc = None

        if self._viz_data_path and os.path.exists(self._viz_data_path):
            try:
                os.unlink(self._viz_data_path)
            except OSError:
                pass
            self._viz_data_path = None

    def _start_viz(
        self, splines: dict, duration: float, cbf_mode: Literal["off", "osqp"] = "osqp",
        output_dir: Path | None = None,
        *, reference_freq: int | None = None, initial_positions: np.ndarray | None = None,
        lam: float | None = None,
    ) -> None:
        """Kill any existing visualizer, serialize splines to disk, launch new subprocess."""
        if cbf_mode not in ("off", "osqp"):
            raise ValueError(f"Unknown CBF mode: {cbf_mode}")
        self._stop_viz()

        payload = {
            "splines": {k: list(v) for k, v in splines.items()},
            "settings": dict(self.settings),
            "duration": duration,
            "cbf_mode": cbf_mode,
            "output_dir": str(output_dir),
            "reference_freq": reference_freq,
            "initial_positions": initial_positions,
        }
        if lam is not None:
            payload["lam"] = lam
        fd, tmp_path = tempfile.mkstemp(suffix=".pkl", prefix="swarmgpt_viz_")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(payload, f)
        except Exception:
            os.unlink(tmp_path)
            raise

        self._viz_data_path = tmp_path

        env = os.environ.copy()
        self._viz_proc = subprocess.Popen(
            [sys.executable, "-c", _VIZ_SCRIPT, tmp_path],
            env=env,
            stdout=None,
            stderr=None,
        )
        logger.info("Visualizer subprocess started (pid=%d).", self._viz_proc.pid)

    # @property
    # def presets(self) -> list[str]:
    #     return [s.name for s in (self.root_path / "swarm_gpt/data/presets").glob("*")]

    @self_correct(n_retries=2)
    def initial_prompt(self, text: str, *, response: str | None = None) -> list[dict[str, str]]:
        logger.info("Generating initial choreography for: %s", text)
        self.choreographer.reset_history()
        agent_one = self.choreographer.analyze_command(text)
        if agent_one['routing'] == "existing_system":
            prompt = self.choreographer.format_initial_prompt(text)

            fixed_response = response is not None
            preset = False
            if response is None:
                response = self.choreographer.generate_choreography(prompt)
            else:
                self.choreographer.messages.append({"role": "assistant", "content": response})

            try:
                self.waypoints = self.choreographer.response2waypoints(
                    response, strict=self._strict_processing
                )
            except LLMException as e:
                if preset or fixed_response:
                    raise RuntimeError("Initial prompt failed") from e
                raise e
            logger.info("Successfully generated choreography")
            return self.choreographer.messages
        else:

            missing = agent_one.get("missing", [])
            logger.info("Agent B: generating %d new primitive(s): %s", len(missing), missing)

            nodes = Pipeline().run(missing)

            # inject into running module (immediate availability, no reload)
            for node in nodes:
                exec(node.body, _mp_module.__dict__)  # noqa: S102
                _mp_module.motion_primitives[node.name] = {"n_args": node.n_args}

            write_to_file(nodes, _PRIMITIVES_PATH)
            write_descriptions_to_yaml(nodes)
            register_with_router(nodes, self.choreographer.router)

            # run existing system now that the new primitives are available
            prompt = self.choreographer.format_initial_prompt(text)
            response = self.choreographer.generate_choreography(prompt)
            try:
                self.waypoints = self.choreographer.response2waypoints(
                    response, strict=self._strict_processing
                )
            except LLMException as e:
                raise e
            logger.info("Successfully generated choreography after primitive generation")

        return self.choreographer.messages
        

    @self_correct(n_retries=3)
    def reprompt(self, message: str) -> list[dict[str, str]]:
        logger.info("Reprompting with: %s", message)
        if message == "":
            return self.choreographer.messages
        prompt = self.choreographer.format_reprompt(message)
        response = self.choreographer.generate_choreography(prompt)
        self.waypoints = self.choreographer.response2waypoints(
            response, strict=self._strict_processing
        )
        logger.info("Successfully generated choreography")
        return self.choreographer.messages

    def _build_corrected_splines(self, path: Path, *, lam: float = 0.1) -> tuple[dict, float]:
        """Fit the OSQP positions in the original simulation's drone order."""
        with np.load(path, allow_pickle=False) as result:
            timestamps = np.asarray(result["timestamps"], dtype=float)
            positions = np.asarray(result["positions"], dtype=float)
        drone_order = list(self.splines)
        if (
            timestamps.ndim != 1 or timestamps.size == 0
            or positions.shape != (timestamps.size, len(drone_order), 3)
            or not np.all(np.isfinite(timestamps))
            or not np.all(np.isfinite(positions))
            or np.any(np.diff(timestamps) <= 0) or timestamps[0] < 0
        ):
            raise ValueError("Invalid OSQP timestamps or positions for corrected splines")
        if timestamps[0] > 0:
            initial_positions = np.array([
                [s(0.0) for s in self.splines[drone]] for drone in drone_order
            ])
            timestamps = np.concatenate(([0.0], timestamps))
            positions = np.concatenate((initial_positions[None, ...], positions), axis=0)
        if timestamps.size < 5 or timestamps[-1] <= 0:
            raise ValueError("At least five timestamps are required for corrected splines")
        corrected = {
            drone: [make_smoothing_spline(timestamps, positions[:, i, axis], lam=lam)
                    for axis in range(3)]
            for i, drone in enumerate(drone_order)
        }
        return corrected, float(timestamps[-1])

    def simulate(self, gui: bool = True):
        """Run axswarm, build splines, then launch visualizer in a fresh subprocess."""
        logger.info("Simulating trajectories with axswarm")
        self.splines.clear()
        self.splines_duration = None
        self.reconstructed_splines.clear()
        self.reconstructed_splines_duration = None
        self._simulated_waypoints = None
        if hasattr(self, "sim_results"):
            del self.sim_results
        assert self.waypoints is not None, "Please generate a choreography first"
        simulated_waypoints = pickle.dumps(self.waypoints)

        sim_data = None
        for key, data, total in simulate_axswarm(self.waypoints, self.settings, gui=False):
            if key == "progress":
                yield key, data, total
            else:
                sim_data = data

        assert sim_data is not None, "simulate_axswarm returned no data"

        t = sim_data["timestamps"][::10]
        lam = 0.1
        self.splines.clear()
        for i, drone in self.choreographer.agents.items():
            controls = sim_data["controls"][:, i, :3]
            self.splines[drone] = [
                make_smoothing_spline(t, controls[:, j], lam=lam) for j in range(3)
            ]
        self.splines_duration = float(np.max(self.waypoints["time"][:, -1]))
        self._simulated_waypoints = simulated_waypoints

        if gui:
            duration = float(t[-1])
            # the corrected splines are built from the positions of the cbf sim
            output_dir = Path(tempfile.mkdtemp(prefix="swarmgpt_cbf_"))

            # Simulation 1: axswarm trajectories with the CBF safety filter
            logger.info("Starting Crazyflow simulation with the CBF safety filter")
            self._start_viz(self.splines, duration, cbf_mode="osqp", output_dir=output_dir)
            rc = self._viz_proc.wait()
            if rc != 0:
                raise RuntimeError(f"Crazyflow CBF simulation failed: {rc}")

            # Simulation 2: corrected trajectories (smoothed at lam=0.1, sent at 10 Hz), no filter
            initial_positions = np.array([[s(0.0) for s in axes] for axes in self.splines.values()])
            smoothed, smoothed_duration = self._build_corrected_splines(
                output_dir / "cbf_osqp.npz", lam=0.1
            )
            self._replay_kwargs = dict(
                cbf_mode="off", output_dir=output_dir / "corrected", reference_freq=10,
                initial_positions=initial_positions, lam=0.1,
            )
            logger.info("Starting Crazyflow simulation of the corrected trajectories")
            self._start_viz(smoothed, smoothed_duration, **self._replay_kwargs)
            rc = self._viz_proc.wait()
            if rc != 0:
                raise RuntimeError(f"Crazyflow simulation of the corrected trajectories failed: {rc}")
            self.reconstructed_splines = smoothed
            self.reconstructed_splines_duration = smoothed_duration
            logger.info("Corrected trajectories ready for deployment")

        logger.info("Simulation successful")
        return sim_data

    def replay(self) -> None:
        """Replay the corrected trajectories, i.e. the ones that are deployed."""
        assert self.reconstructed_splines, "Please run Simulate first before replaying."
        duration = self.reconstructed_splines_duration
        logger.info("Starting replay of the corrected trajectories (duration=%.2f s)", duration)
        self._start_viz(self.reconstructed_splines, duration, **self._replay_kwargs)

    def deploy(self, drone_ids: list[int] | None = None):
        """Fly the corrected trajectories (filtered by the CBF in simulation) on the drones."""
        logger.info("Deploying drones")
        spline_set = "corrected trajectories"
        splines = self.reconstructed_splines
        duration = self.reconstructed_splines_duration
        if not splines or duration is None or not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"{spline_set}: complete the corresponding simulation before deploying.")
        if self._simulated_waypoints != pickle.dumps(self.waypoints):
            raise ValueError("The choreography has changed. Run Simulate again before deploying.")
        if set(splines) != set(self.choreographer.agents.values()):
            raise ValueError("The selected splines do not match the current choreography's drones.")
        for drone, axes in splines.items():
            try:
                valid = len(axes) == 3 and all(
                    np.all(np.isfinite(s.t)) and np.all(np.isfinite(s.c))
                    and np.all(np.diff(s.t) >= 0)
                    and np.all(np.isfinite(s([0.0, duration])))
                    and np.all(np.isfinite(s.derivative()([0.0, duration])))
                    for s in axes
                )
            except (AttributeError, TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(f"Invalid {spline_set} splines for drone {drone}.")
        if not self.drone_controller._ros_running:
            raise RuntimeError("ROS is not running. Please start ROS before deploying.")

        cfs = self.drone_controller.swarm.allcfs.crazyfliesById
        selected_ids = set(cfs) if drone_ids is None else set(drone_ids)
        if not selected_ids or not selected_ids.issubset(cfs) or not selected_ids.issubset(splines):
            raise ValueError("The selected drones are unavailable or have no trajectory.")
        if drone_ids is not None:
            cfs = {k: v for k, v in cfs.items() if k in selected_ids}
            self.drone_controller.swarm.allcfs.crazyfliesById = cfs

        # for i, drone in enumerate(self.drone_controller.swarm.allcfs.crazyfliesById.values()):
        #     drone.setLEDColor(*colors[i % len(colors)])

        # original_song = self.music_manager.song
        print(self.waypoints)
        
        # duration = next(iter(self.waypoints.values()))[-1, 0]
        logger.info("Deploying the corrected trajectories (duration=%.2f s)", duration)
        # try:
        #     self.music_manager.song = original_song + "[deploy]"
        # except AssertionError:
        #     pass
        self.drone_controller.arm(True)
        self.drone_controller.takeoff(target_height=1.0, duration=3.0)
        self.drone_controller.move_to_initial_positions(height=1.0, duration=3.0)
        #self.music_manager.play()
        # self.drone_controller.run_spline_trajectories(self.splines, duration=duration)
        try:
            self.drone_controller.run_spline_trajectories(splines, duration=duration)
        finally:
            self.drone_controller.land_full_state(landing_height=0.05, duration=6.0)
        
        # self.drone_controller.land()
        # self.music_manager.song = original_song
        logger.info("Deployment successful")

    def load_preset(self, preset_id: str) -> list[dict[str, str]]:
        assert preset_id, "Please select a valid preset"
        assert preset_id in self.presets, "No preset for this song"
        preset_path = self.root_path / "swarm_gpt/data/presets" / preset_id
        n_drones = self.choreographer.num_drones
        preset_n_drones = int(preset_id.split("|")[1].strip())
        if preset_n_drones != n_drones and self._strict_drone_match:
            raise ValueError(
                f"Preset n_drones ({preset_n_drones}) do not match current swarm ({n_drones})"
            )
        with open(preset_path / "history.json", "r") as f:
            history = json.load(f)
        with open(preset_path / "meta.json", "r") as f:
            meta = json.load(f)
        if meta["use_motion_primitives"] != self.choreographer.use_motion_primitives:
            raise ValueError("Preset was generated with a different use_motion_primitives setting")
        assert history[-1]["role"] == "assistant"
        self.choreographer.messages = history
        return history[-1]["content"]

    def save_preset(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        preset_name = self.music_manager.song + f" | {self.choreographer.num_drones} | {timestamp}"
        path = self.root_path / "swarm_gpt/data/presets" / preset_name
        path.mkdir(parents=True, exist_ok=True)
        if not self.choreographer.messages:
            raise ValueError("No preset to save. Run Simulation first")
        with open(path / "history.json", "w") as f:
            json.dump(self.choreographer.messages, f)
        meta = {"n_drones": self.choreographer.num_drones, "song": self.music_manager.song}
        meta["use_motion_primitives"] = self.choreographer.use_motion_primitives
        with open(path / "meta.json", "w") as f:
            json.dump(meta, f)
        if self.waypoints is not None:
            np.save(path / "waypoints.npy", self.waypoints)

    def reset_data(self) -> None:
        """Terminate visualizer subprocess, then reset all session state."""
        logger.info("Resetting backend data for a new command...")

        self._stop_viz()

        self.waypoints = None
        self.splines.clear()
        self.splines_duration = None
        self.reconstructed_splines.clear()
        self.reconstructed_splines_duration = None
        self._replay_kwargs = {}
        self._simulated_waypoints = None
        for attr in ("full_trajectory", "sim_results"):
            if hasattr(self, attr):
                delattr(self, attr)

        self.choreographer.reset_history()
        logger.info("Backend reset complete.")
