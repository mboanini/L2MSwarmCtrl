"""The choreographer module handles the interaction with the LLM."""

from __future__ import annotations

import ast
import json
import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import einops
import numpy as np
import ollama
import yaml
# from openai import OpenAI  # moved to swarm_gpt/core/_llm_client.py

from swarm_gpt.core._llm_client import client
from swarm_gpt.core.motion_primitives import motion_primitives as motion_primitives_collection
from swarm_gpt.core.motion_primitives import primitive_by_name
from swarm_gpt.exception import LLMFormatError, LLMPlanError, LLMResponseProcessingError, LLMException
from swarm_gpt.core.router import Router

if TYPE_CHECKING:
    from numpy.typing import NDArray

# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))  # moved to swarm_gpt/core/_llm_client.py
logger = logging.getLogger(__name__)

STEP_DURATION = 0.5  # seconds per default tick


def _is_steps_based(fn_name: str) -> bool:
    """True if the primitive's first param is `steps` (steps × STEP_DURATION = duration)."""
    import inspect as _inspect
    import swarm_gpt.core.motion_primitives as _mp
    fn = getattr(_mp, fn_name, None)
    if fn is None or not callable(fn):
        return False
    # Try source (file-based functions)
    try:
        src = _inspect.getsource(fn)
        return bool(re.search(r'^\s+steps\s*,', src, re.MULTILINE))
    except OSError:
        pass
    # Fallback: docstring (exec-injected generated primitives)
    doc = fn.__doc__ or ""
    return bool(re.search(r'^\s+steps\s*:', doc, re.MULTILINE))


class Choreographer:
    """The choreographer handles the interaction with the language model.

    It formats the prompts and parses the output of the language model into the desired format.
    """

    def __init__(
        self,
        config_file: Path,
        *,
        model_id: str = "gpt-6-luna",
        use_motion_primitives: bool = False,
    ):
        """Initialize the choreographer.

        Args:
            config_file: Path to the drone configuration file that is used for crazyswarm.
            model_id: The OpenAI GPT model ID.
            use_motion_primitives: Whether to use motion primitives or raw waypoints.
        """
        self.settings = None
        self._model_id = model_id
        self.use_motion_primitives = use_motion_primitives
        self.agents = {}
        self.starting_pos = {}
        self.num_drones = 0
        self.messages = []
        self._generated_yaml = Path(__file__).resolve().parents[1] / "data/prompt_generated_primitives.yaml"
        self.router = Router(
            primitives_path=Path(__file__).resolve().parents[1] / "data/primitives.yaml",
            openai_client=client
        )
        # Load prompts from file
        prompt = "prompts_prim" if self.use_motion_primitives else "prompt_choreographer"
        with open(Path(__file__).resolve().parents[1] / f"data/{prompt}.yaml", "r") as f:
            self.prompts = yaml.safe_load(f)
        self.load_drone_config(config_file)
        # Limits define boundaries of permissible flying area
        self.lim_lower = np.array(self.settings["axswarm"]["pos_min"])
        self.lim_upper = np.array(self.settings["axswarm"]["pos_max"])
        assert len(self.lim_lower) == 3 and len(self.lim_upper) == 3, "Limits must be 3D"

    def analyze_command(self, command: str) -> dict:
        """Route a natural language command using an only-llm router."""
        return self.router.route(command)

    def format_initial_prompt(self, user_command: str) -> list[dict[str, str]]:
        """Format the initial prompt for the LLM.

        Args:
            user_command: Prompt given by the user.

        Returns:
            The formatted initial prompt.
        """
        logger.debug("Formatting initial prompt")
        msgs = []
        user_prompt = self._format_initial_user_prompt(user_command)
        msgs.append({"role": "system", "content": self.prompts["system_initial"]})
        msgs.append({"role": "system", "content": user_prompt})
        msgs.append({"role": "user", "content": user_command})
        msgs.append({"role": "system", "content": self.prompts["example"]})
        msgs.append({"role": "system", "content": self.prompts["output_format"]})

        return msgs

    def format_reprompt(self, message: str) -> list[dict[str, str]]:
        """Format the reprompt for the LLM."""
        logger.debug("Formatting reprompt")
        msgs = []
        msgs.append({"role": "user", "content": message})
        msgs.append({"role": "system", "content": self.prompts["output_format"]})
        return msgs

    def generate_choreography(self, prompt: list[dict[str, str]]) -> str:
        """Generate the initial choreography for the LLM."""
        logger.debug(f"Generating choreography with model: {self._model_id}")
        self.messages.extend(prompt)
        if re.match("^gpt-[0-9].*", self._model_id):
            response = self._call_openai(self.messages)
        elif re.match("^llama[0-9].*", self._model_id):
            response = self._call_local_llama(self.messages)
        else:
            raise ValueError(f"Model ID {self._model_id} not recognized")
        self.messages.append({"role": "assistant", "content": response})
        return response

    def _load_generated_primitives_content(self) -> str:
        """Return the pre-formatted LLM content from prompt_generated_primitives.yaml, or ''."""
        try:
            with open(self._generated_yaml, "r") as f:
                data = yaml.safe_load(f) or {}
        except FileNotFoundError:
            return ""
        return (data.get("content") or "").strip()

    def reset_history(self):
        """Reset the LLM history to ensure a clean slate."""
        self.messages.clear()

    def load_drone_config(self, config_file: Path):
        """Load the drone configuration from the config file.

        The configuration file is a yaml file that contains the drone IDs and their initial
        positions.
        """
        print("load_drone_config - config_file =")
        print(config_file)
        with open(config_file) as f:
            cfg = yaml.safe_load(f)
        with open(Path(__file__).resolve().parents[1] / "data/settings.yaml", "r") as f:
            self.settings = yaml.safe_load(f)
        ros2_params = cfg.get("/crazyflie_server", {}).get("ros__parameters", {})
        raw_robots = ros2_params.get("robots", cfg.get("crazyflies", {}))
        # Support both ROS2 dict format and legacy ROS1 list format
        if isinstance(raw_robots, dict):
            robots = sorted(
                [{"id": int(name.lstrip("cf")), "initialPosition": data["initial_position"]}
                 for name, data in raw_robots.items()],
                key=lambda x: x["id"],
            )
        else:
            robots = sorted(raw_robots, key=lambda x: x["id"])

        for i, robot in enumerate(robots):
            self.agents[i] = int(robot["id"])
            self.starting_pos[i] = np.array(robot["initialPosition"])
            self.starting_pos[i][2] = self.settings["starting_height"]
        self.num_drones = len(self.agents.values())
        assert self.num_drones > 0, "No drones detected in config file"

    def _format_initial_user_prompt(self, user_command: str) -> str:
        """Format the initial user prompt for the LLM.

        Args:
            user_command: prompt given by the user
        """
        # Convert to cm for LLM compatibility
        starting_pos = [(pos * 100).astype(int).tolist() for pos in self.starting_pos.values()]
        max_speed_cm_s = self.settings["axswarm"]["vel_max"] * 100
        text = (
            self.prompts["user_initial"]
            .replace("{num_drones}", str(self.num_drones))
            .replace("{starting_pos}", str(starting_pos))
            .replace("{max_speed}", str(int(max_speed_cm_s)))
            .replace("{max_dist_per_step}", str(int(max_speed_cm_s * 0.5)))
            .replace("{generated_primitives}", self._load_generated_primitives_content())
        )
        return text.replace("{prompt}", user_command)

    def _call_openai(self, messages: list[dict[str, str]]) -> str:
        response = client.chat.completions.create(
            model=self._model_id, messages=messages, max_completion_tokens=8192
        )
        return response.choices[0].message.content

    def _call_local_llama(self, messages: list[dict[str, str]]) -> str:
        return ollama.chat(model=self._model_id, messages=messages)["message"]["content"]

    def _collision_check(self, pos: NDArray, min_dist: float = 0.1):
        """Check that no two drones are too close to each other at the same time.

        Args:
            pos: The positions of the drones as a (n_drones, T, 3) array.
            min_dist: The minimum allowed distance between any two drones at the same time.

        Raises:
            ValueError: If two drones are too close together at the same time.
        """
        differences = pos[:, None, :, :] - pos[None, :, :, :]  # Reshape for broadcasting
        distance = np.linalg.norm(differences, axis=-1)
        # Set the diagonal to a large number to avoid comparing the same drone
        distance += np.eye(self.num_drones).reshape(self.num_drones, self.num_drones, 1) * 1000
        min_distance = np.min(distance, axis=1)  # (n_drones, T). Closest encounter for each time
        if np.any(min_distance < min_dist):
            drones, times = np.nonzero(min_distance < min_dist)
            drones, times = drones.tolist(), times.tolist()
            # raise LLMPlanError(f"Drones {set(drones)} get too close at waypoints {set(times)}")
            raise LLMException(f"Drones {set(drones)} get too close at waypoints {set(times)}. Fix: increase spacing between these two drones at timestep {times} only.")

    def response2waypoints(
        self, text: str, strict: bool = True
    ) -> dict[str, NDArray]:
        """Translate the LLM output into waypoints.

        Args:
            text: The output of the LLM. Is expected to follow the format specified in the
                format instructions of the output parser.
            music_info: The beat times, amplitude and frequency of the song.
            strict: Enable/disable waypoint proximity and distance checks.

        Returns:
            The waypoints as a dictionary of "time", "pos", "vel", "acc". "time" has shape
            (n_drones, T), and "pos", "vel", "acc" have shape (n_drones, T, 3).
        """
        logger.debug("Converting LLM output into waypoints")

        choreo_steps = self._slice_choreography_from_text(text)
        waypoints = self._choreo2waypoints(choreo_steps)

        print(
            f"[DEBUG choreographer] pre-clip pos range (m): "
            f"min={waypoints['pos'].min(axis=(0, 1))} max={waypoints['pos'].max(axis=(0, 1))}"
        )
        # Clip waypoint values to the physical limits
        waypoints["pos"] = np.clip(waypoints["pos"], self.lim_lower, self.lim_upper)
        if strict:
            self._collision_check(waypoints["pos"])
        return waypoints

    def _response2choreo(self, text: str) -> dict[int, list[str]]:
        """Translate the LLM output into a choreography."""
        assert self.use_motion_primitives, "Motion primitives not set in _response2choreo"
        choreography = self._slice_choreography_from_text(text)
        # Filter out unnecessary PLAN commands
        for i, moves in choreography.items():
            if any(k in moves for k in ["helix", "spiral", "zig_zag", "wave"]) and (
                moves.endswith("PLAN")
            ):
                moves = moves.replace("PLAN", "").strip()
                moves = moves.replace("-", "").strip()
            # Count no of PLAN in moves
            elif moves.count("PLAN") > 1:
                moves = "PLAN"
            choreography[i] = moves
        return choreography

    def _choreo2waypoints(
        self, choreography: dict[int, list[str]]
    ) -> dict[int, np.ndarray]:
        """Translate the choreography into waypoints."""
        if missing := set(range(1, len(choreography) + 1)) - set(choreography.keys()):
            raise LLMResponseProcessingError(f"Choreography plan is missing primitive at {missing}")

        motion_primitives = {}
        for i in sorted(choreography.keys()):
        # for i in choreography:
            motion_primitives[i] = []
            moves = choreography[i].strip(" ;").split(";")
            for move in moves:
                move = move.strip()
                fn_name = move.split("(")[0].strip(" -\n")
                if fn_name == "PLAN":
                    if "(" in move:
                        raw_arg = move.split("(")[1].split(")")[0]
                        try:
                            duration = float(raw_arg.strip())
                        except ValueError:
                            raise LLMFormatError(
                                f"Cannot interpret PLAN duration '{move}' at timestep {i}"
                            )
                        motion_primitives[i].append({fn_name: (duration,)})
                    else:
                        motion_primitives[i].append({fn_name: ()})
                    continue
                if fn_name.lower() not in motion_primitives_collection:
                    raise LLMResponseProcessingError(
                        f"Unknown motion primitive '{fn_name}' at timestep {i}"
                    )
                # Get the arguments after "(", remove comments, and add a , before the closing ) to
                # enforce that one argument functions are length 1 tuples.
                try:
                    # fn_args = ast.literal_eval("(" + move.split("(")[1].split("#")[0][:-1] + ",)")
                    raw_args = move.split("(")[1].split(")")[0]
                    fn_args = ast.literal_eval("(" + raw_args + ",)")
                except (SyntaxError, ValueError) as e:
                    raise LLMFormatError(
                        f"Cannot interpret arguments of '{move}' at timestep {i}. Failed with "
                        f"{e.__class__.__name__}: {e}"
                    )
                n_args = motion_primitives_collection[fn_name.lower()]["n_args"]
                if len(fn_args) != n_args:
                    raise LLMFormatError(
                        f"{fn_name} at timestep {i} must have {n_args} arguments, got {fn_args}"
                    )
                motion_primitives[i].append({fn_name: fn_args})

        t, pos = self._motion_primitives2time_and_pos(motion_primitives)
        return {"time": t, "pos": pos, "vel": np.zeros_like(pos), "acc": np.zeros_like(pos)}

    def _raw_response2waypoints(self, text: str, timestamps: NDArray) -> dict[int, np.ndarray]:
        """Translate the raw LLM output into waypoints."""
        assert not self.use_motion_primitives, "Motion primitives set in raw response processing"
        choreography = self._slice_choreography_from_text(text)
        if missing := set(range(1, len(timestamps) + 1)) - set(choreography.keys()):
            raise LLMResponseProcessingError(f"Choreography plan is missing waypoints {missing}")

        for i, positions in choreography.items():
            try:
                # literal_eval is safe because it only supports a restricted subset of python
                positions = ast.literal_eval(positions)
            except (SyntaxError, ValueError):
                raise LLMFormatError(f"Cannot interpret waypoint {i} as a list (got {positions})")
            if not all(len(pos) == 3 for pos in positions):
                raise LLMResponseProcessingError("Waypoints must have 3 columns for x, y, z")

        positions = np.array([ast.literal_eval(p) for p in choreography.values()], dtype=np.float64)
        positions /= 100.0  # Convert back to meters. TODO: Remove all conversions
        positions = einops.rearrange(positions, "t d c -> d t c")
        start_pos = np.array(list(self.starting_pos.values()))
        pos = np.concatenate((start_pos[:, None, :], positions), axis=1)
        t = np.tile(np.concatenate(([0], timestamps)), (pos.shape[0], 1))
        return {"time": t, "pos": pos, "vel": np.zeros_like(pos), "acc": np.zeros_like(pos)}

    @staticmethod
    def _slice_choreography_from_text(text: str) -> dict[int, str]:
        """Extract the choreography from the YAML output of the LLM.

        The LLM output might not be a valid YAML because of its formatting, use of quotes and
        dashes. To reduce formatting issues, we slice out the waypoints manually before attempting
        to parse the YAML.

        Args:
            text: The YAML output of the LLM.

        Returns:
            The sliced YAML output. Not guaranteed to be valid YAML.
        """
        yaml_text = re.findall(r"```yaml\n(.*?)(?:```)", text, re.DOTALL)
        try:
            yaml_text = yaml_text[0]
        except IndexError:
            yaml_text = text

        # Step 1: Extract the chunk between `choreography:` and `END` or end of file
        match = re.search(r"choreography:\s*(.*?)(?:\s*END|$)", yaml_text, re.DOTALL)
        if not match:
            raise LLMFormatError(
                "Could not find a valid choreography in the YAML text. Make sure to start the "
                "choreography plan with the 'choreography' keyword."
            )
        choreography = match.group(1).strip()  # Extract and trim whitespace

        # Step 2: Remove everything after # up to newline
        choreography = "\n".join(line.split("#")[0].strip() for line in choreography.splitlines())

        # Step 3: Parse the extracted chunk into a dictionary
        choreography_steps = {}
        # Find all entries that start with a number and are followed by a colon
        entries = re.findall(r"(\d+):\s*(.*?)\s*(?=\d+:|$)", choreography, re.DOTALL)
        for i, entry in enumerate(entries):
            try:
                step = int(entry[0])
            except (IndexError, ValueError, TypeError) as e:
                # We do not raise from because all information has to be included in the message of
                # the LLM exception.
                raise LLMFormatError(
                    f"Planning step {i} does not have a valid timestep number. Make sure to start "
                    "every planning step with the timestep number. E.g. 1: rotate(90, z). This "
                    f"error originated from the following error: {e}"
                )
            choreography_steps[step] = entry[1].strip()

        return dict(sorted(choreography_steps.items()))

    def _motion_primitives2time_and_pos(
        self, motion_primitives: dict
    ) -> tuple[NDArray, NDArray]:
        """Convert motion primitives to waypoint.

        Returns:
            The motion primitive waypoint timings and positions.
        """
        waypoints = {}
        # TODO: Remove all conversions into cm
        swarm_pos = np.array(list(self.starting_pos.values())) * 100
        waypoints[0] = {i: p.copy() for i, p in enumerate(swarm_pos)}
        motion_primitives = self._merge_motion_primitives(motion_primitives)
        for motion_primitive in motion_primitives.values():
            for fn, args in zip(motion_primitive["fn"], motion_primitive["args"]):
                swarm_pos, _waypoints = self._primitive2waypoints(
                    fn, args, swarm_pos, motion_primitive["tstart"], motion_primitive["tend"]
                )
                for k, v in _waypoints.items():
                    waypoints[k] = v if k not in waypoints else waypoints[k] | v
                print(
                    f"[DEBUG choreographer] primitive={fn} args={args} "
                    f"tstart={motion_primitive['tstart']:.2f} tend={motion_primitive['tend']:.2f} "
                    f"-> swarm_pos[:3] (cm)=\n{swarm_pos[:3]}"
                )

        waypoints = self._fill_missing_waypoints(waypoints)
        waypoints = dicts2arrays(waypoints)
        pos = einops.rearrange(np.array(list(waypoints.values())), "t d c -> d t c")
        pos /= 100  # Convert back to meters. TODO: Remove all conversions
        t = np.tile(np.array(list(waypoints.keys())), (self.num_drones, 1))
        print(f"[DEBUG choreographer] _motion_primitives2time_and_pos: t.shape={t.shape} pos.shape={pos.shape}")
        print(f"[DEBUG choreographer] final_pos (m) per drone:\n{pos[:, -1, :]}")
        return t, pos

    def _fill_missing_waypoints(
        self, waypoints: dict[float, dict[int, NDArray]]
    ) -> dict[float, dict[int, NDArray]]:
        """Fill in missing waypoints.

        Some motion primitives operate on a subset of drones. Therefore, some drones will not have a
        waypoint at every timestep. We fill in the missing ones by copying over the previous
        timestep.
        """
        for i, waypoint in enumerate(waypoints.values()):
            # First time step must have all drones because we added the start positions at time 0
            if i == 0:
                assert all(d in waypoint for d in range(self.num_drones)), "Missing start positions"
                continue
            for drone_id in range(self.num_drones):
                if drone_id not in waypoint:
                    waypoint[drone_id] = list(waypoints.values())[i - 1][drone_id]
        return waypoints

    def _merge_motion_primitives(self, motion_primitives: dict) -> dict:
        """Merge and annotate motion primitives with tstart/tend using a cumulative clock.

        Each entry's `tstart` is wherever the clock stands when it's processed. How far the
        clock then advances depends on the entry:
          - Steps-based primitives (first param is `steps`) intrinsically last `steps * STEP_DURATION`
            seconds, computed from their own first argument — independent of anything else.
          - Everything else defaults to a single STEP_DURATION tick.
        `PLAN`/`PLAN(n)` doesn't advance the clock on its own — it extends the `tend` of the
        immediately preceding (non-PLAN) entry by STEP_DURATION, or by n seconds if given.
        """
        merged_motion_primitives = []
        running_t = 0.0
        for i in sorted(motion_primitives):
            fns = [list(d.keys())[0] for d in motion_primitives[i]]
            if "PLAN" in fns:
                if not merged_motion_primitives:
                    raise LLMFormatError("PLAN can't be in the first step.")
                plan_args = next(d["PLAN"] for d in motion_primitives[i] if "PLAN" in d)
                duration = plan_args[0] if plan_args else STEP_DURATION
                running_t += duration
                merged_motion_primitives[-1]["tend"] = running_t
                continue

            fn_args = [(list(d.keys())[0], list(d.values())[0]) for d in motion_primitives[i]]
            duration = max(
                args[0] * STEP_DURATION if _is_steps_based(fn.lower()) else STEP_DURATION
                for fn, args in fn_args
            )
            tstart = running_t
            running_t += duration
            merged_motion_primitives.append(
                {
                    "fn": [fn for fn, _ in fn_args],
                    "args": [args for _, args in fn_args],
                    "key": i,
                    "tstart": tstart,
                    "tend": running_t,
                }
            )
        return {primitive["key"]: primitive for primitive in merged_motion_primitives}

    def _primitive2waypoints(
        self, fn_name: str, args: tuple, swarm_pos: dict, tstart: float, tend: float
    ) -> tuple[NDArray, dict[float, dict[int, NDArray]]]:
        """Convert a motion primitive to waypoint coordinates."""
        if fn_name == "PLAN":
            raise ValueError("PLAN should have been handled before")
        fn = primitive_by_name(fn_name)
        if motion_primitives_collection[fn_name]["n_args"] != len(args):
            raise LLMFormatError(f"Wrong number of arguments for {fn_name}")
        limits = {"lower": self.lim_lower, "upper": self.lim_upper}
        swarm_pos, waypoints = fn(args, swarm_pos, tstart, tend, limits)
        return swarm_pos, waypoints


def dicts2arrays(dict_of_dicts: dict[float, dict[int, NDArray]]) -> dict[float, NDArray]:
    """Convert a dictionary of dictionaries to a dictionary of arrays.

    Assumes that all inner dictionaries have the same keys.
    """
    print("choreographer.py - dicts2arrays: input dict of dicts = ")
    print(dict_of_dicts)
    dict_of_lists = {}
    for outer_key, inner_dict in dict_of_dicts.items():
        if inner_dict:
            dict_of_lists[outer_key] = [inner_dict[key] for key in sorted(inner_dict.keys())]
    homogeneous_len = len(list(dict_of_lists.values())[0])
    if not all(len(v) == homogeneous_len for v in dict_of_lists.values()):
        raise RuntimeError("Expected all lists to have the same length")
    print("choreographer.py - dicts2arrays: output dict_of_lists = ")
    print(dict_of_lists)
    return {k: np.array(v) for k, v in dict_of_lists.items()}
