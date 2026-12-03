"""L2MswarmCtrl - GUI module for the gradio web app"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List

import gradio as gr

if TYPE_CHECKING:
    from swarm_gpt.core import AppBackend


css = (Path(__file__).resolve().parent / "ui.css").read_text(
    encoding="utf-8"
)

def update_visibility(visible_flags: List[bool]) -> Callable:
    """Return Gradio visibility updates."""

    def gradio_ui_update() -> List[dict]:
        return [
            gr.update(visible=value)
            for value in visible_flags
        ]

    return gradio_ui_update


def run_with_bar(
    backend: AppBackend,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
) -> str:
    """Run the existing simulation and report progress."""

    for key, data, total in backend.simulate():

        if key == "progress":
            if total:
                fraction = max(
                    0.0,
                    min(1.0, data / total),
                )

                progress(
                    fraction,
                    desc="Simulating...",
                )

        else:
            return "Simulation playing."

    return "Simulation completed."


def create_ui(backend: AppBackend) -> gr.Blocks:
    """Create the swarmCtrl Gradio interface."""

    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message="api_name",
    )

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.green,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
    )

    with gr.Blocks(
        theme=theme,
        css=css,
        title="swarmCtrl",
        fill_width=True,
    ) as ui:

        # header

        gr.HTML(
            """
            <div class="app-title">
                <strong>L2MswarmCtrl</strong>
                <span class="subtitle">Interactive drone swarm control</span>
            </div>
            """,
            elem_id="sw-header",
        )

        # initial command

        with gr.Column(
            elem_id="sw-command-section",
        ) as command_section:

            gr.Markdown(
                "## Describe your motion",
                elem_id="sw-command-heading",
            )

            gr.Markdown(
                (
                    "Tell swarmCtrl what you want your drones to do. "
                    "Use natural language to describe their movements."
                ),
                elem_id="sw-command-description",
            )

            user_prompt_input = gr.Textbox(
                label="",
                show_label=False,
                container=False,
                placeholder=(
                    "e.g. Form a circle with all drones, "
                    "rotate clockwise for 10 seconds, "
                    "then return to the initial positions."
                ),
                lines=4,
                max_lines=8,
                elem_id="sw-prompt",
            )

            with gr.Row(elem_id="sw-generate-row"):

                start_button = gr.Button(
                    "✦ Generate motion",
                    variant="primary",
                    interactive=False,
                    scale=0,
                    min_width=220,
                    elem_id="sw-generate",
                )

        # Original hidden prompt-mode component.

        prompt_choices = list(
            backend.choreographer.prompts.keys()
        )

        prompt_mode = gr.Dropdown(
            choices=prompt_choices,
            label="Prompt mode",
            value=prompt_choices[0] if prompt_choices else None,
            visible=False,
            interactive=True,
        )

        # conversation

        with gr.Column(
            visible=False,
            elem_id="sw-chat-section",
        ) as chat_section:

            gr.Markdown(
                "## Conversation",
                elem_id="sw-chat-heading",
            )

            chatbot = gr.Chatbot(
                label="swarmCtrl",
                height=420,
                visible=True,
                elem_id="sw-chat",
            )

        # refinement

        with gr.Column(
            visible=False,
            elem_id="sw-refine-panel",
        ) as refine_panel:

            gr.Markdown(
                "### Refine your motion",
                elem_id="sw-refine-heading",
            )

            gr.Markdown(
                "Describe what you'd like to change.",
                elem_id="sw-refine-description",
            )

            message = gr.Textbox(
                label="",
                show_label=False,
                container=False,
                placeholder=(
                    "e.g. Make the circle wider "
                    "and slow down the rotation."
                ),
                lines=2,
                max_lines=5,
                elem_id="sw-refine-input",
            )

            with gr.Row(elem_id="sw-refine-actions"):

                refine_button = gr.Button(
                    "Apply changes",
                    variant="primary",
                    elem_id="sw-apply-refine",
                )

                cancel_refine_button = gr.Button(
                    "Cancel",
                    elem_id="sw-cancel-refine",
                )

        # main actions

        with gr.Row(elem_id="sw-actions"):

            sim_button = gr.Button(
                "▶ Simulate",
                variant="primary",
                visible=False,
                elem_id="sw-simulate",
            )

            replay_sim_button = gr.Button(
                "↻ Replay",
                visible=False,
                elem_id="sw-replay",
            )

            alter_button = gr.Button(
                "✎ Refine motion",
                visible=False,
                elem_id="sw-refine-button",
            )

        # simulation progress

        progress_bar = gr.Textbox(
            value="",
            label="",
            show_label=False,
            container=False,
            visible=False,
            interactive=False,
            elem_id="sw-progress",
        )

        # new command - deploy

        with gr.Row(elem_id="sw-secondary-actions"):

            new_command_button = gr.Button(
                "＋ New command",
                visible=False,
                elem_id="sw-new-command",
            )

            # PRESET — TEMPORARILY DISABLED
            #
            # save_preset_button = gr.Button(
            #     "Save preset",
            #     visible=False,
            #     elem_id="sw-save",
            # )

            deploy_button = gr.Button(
                "Fly with real drones ↗",
                visible=False,
                elem_id="sw-deploy",
            )
            deploy_spline_set = gr.Dropdown(
                choices=["Original"], value="Original", label="Deploy splines",
                visible=False,
            )

        # event handlers

        user_prompt_input.change(
            lambda text: gr.update(
                interactive=bool(text and text.strip())
            ),
            inputs=[user_prompt_input],
            outputs=[start_button],
        )

        generation = start_button.click(
            lambda: gr.update(interactive=False),
            inputs=[],
            outputs=[start_button],
            show_progress="hidden",
        )

        generation = generation.success(
            backend.initial_prompt,
            inputs=[user_prompt_input],
            outputs=[chatbot],
        )

        generation.success(
            lambda: (
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=True, interactive=True),
                gr.update(visible=True),
                gr.update(visible=True),
                gr.update(visible=True),
                gr.update(visible=True, choices=["Original"], value="Original"),
            ),
            inputs=[],
            outputs=[
                command_section,
                chat_section,
                sim_button,
                alter_button,
                new_command_button,
                deploy_button,
                deploy_spline_set,
            ],
            show_progress="hidden",
        )

        generation.failure(
            lambda: gr.update(interactive=True),
            inputs=[],
            outputs=[start_button],
            show_progress="hidden",
        )

        alter_button.click(
            lambda: (
                gr.update(visible=True),
                gr.update(value=""),
                gr.update(visible=False),
            ),
            inputs=[],
            outputs=[
                refine_panel,
                message,
                alter_button,
            ],
            show_progress="hidden",
        )

        cancel_refine_button.click(
            lambda: (
                gr.update(visible=False),
                gr.update(visible=True),
            ),
            inputs=[],
            outputs=[
                refine_panel,
                alter_button,
            ],
            show_progress="hidden",
        )

        def begin_refinement():
            return gr.update(interactive=False)

        def finish_refinement():
            return (
                gr.update(visible=False),
                gr.update(visible=True, interactive=True),
                gr.update(visible=True, interactive=True),
                gr.update(interactive=True),
                gr.update(value=""),
                gr.update(visible=False),
                gr.update(choices=["Original"], value="Original"),
            )

        def refinement_failed():
            return gr.update(interactive=True)

        def connect_refinement(trigger):

            refinement = trigger(
                begin_refinement,
                inputs=[],
                outputs=[refine_button],
                show_progress="hidden",
            )

            refinement = refinement.success(
                backend.reprompt,
                inputs=[message],
                outputs=[chatbot],
            )

            refinement.success(
                finish_refinement,
                inputs=[],
                outputs=[
                    refine_panel,
                    alter_button,
                    sim_button,
                    refine_button,
                    message,
                    replay_sim_button,
                    deploy_spline_set,
                ],
                show_progress="hidden",
            )

            refinement.failure(
                refinement_failed,
                inputs=[],
                outputs=[refine_button],
                show_progress="hidden",
            )

        connect_refinement(refine_button.click)
        connect_refinement(message.submit)

        simulation = sim_button.click(
            lambda: (
                gr.update(interactive=False),
                gr.update(visible=False),
                gr.update(visible=True, value=""),
                gr.update(choices=["Original"], value="Original", interactive=False),
            ),
            inputs=[],
            outputs=[
                sim_button,
                replay_sim_button,
                progress_bar,
                deploy_spline_set,
            ],
            show_progress="hidden",
        )

        simulation = simulation.success(
            lambda: run_with_bar(backend),
            inputs=[],
            outputs=[progress_bar],
            show_progress="full",
        )

        simulation.success(
            lambda: (
                gr.update(interactive=True),
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(
                    choices=(["Original", "with CBF"] if backend.reconstructed_splines
                             and backend.reconstructed_splines_duration is not None else ["Original"]),
                    value="Original", interactive=True,
                ),
            ),
            inputs=[],
            outputs=[
                sim_button,
                replay_sim_button,
                progress_bar,
                deploy_spline_set,
            ],
            show_progress="hidden",
        )

        # Recover the UI if simulation raises an exception.
        simulation.failure(
            lambda: (
                gr.update(interactive=True),
                gr.update(visible=False),
                gr.update(choices=["Original"], value="Original", interactive=True),
            ),
            inputs=[],
            outputs=[
                sim_button,
                progress_bar,
                deploy_spline_set,
            ],
            show_progress="hidden",
        )

        # replay

        replay = replay_sim_button.click(
            lambda: gr.update(interactive=False),
            inputs=[],
            outputs=[replay_sim_button],
            show_progress="hidden",
        )

        replay = replay.success(
            backend.replay,
            inputs=[],
            outputs=[],
        )

        replay.success(
            lambda: gr.update(interactive=True),
            inputs=[],
            outputs=[replay_sim_button],
            show_progress="hidden",
        )

        replay.failure(
            lambda: gr.update(interactive=True),
            inputs=[],
            outputs=[replay_sim_button],
            show_progress="hidden",
        )

        # deploy

        def deploy_selected(spline_set):
            try:
                return backend.deploy(spline_set=spline_set)
            except (ValueError, RuntimeError) as exc:
                raise gr.Error(str(exc)) from exc

        deploy_button.click(
            deploy_selected,
            inputs=[deploy_spline_set],
            outputs=[chatbot],
        )

        # save preset

        # save_preset_button.click(
        #     backend.save_preset,
        #     inputs=[],
        #     outputs=[],
        # )

        # new command

        RESETABLE_FLOW = [
            command_section,
            user_prompt_input,
            start_button,
            chat_section,
            chatbot,
            refine_panel,
            message,
            sim_button,
            replay_sim_button,
            alter_button,
            new_command_button,
            deploy_button,
            deploy_spline_set,
            refine_button,
            cancel_refine_button,
            progress_bar,
        ]

        def full_reset_ui():
            return [
                gr.update(visible=True),
                gr.update(value="", visible=True),
                gr.update(interactive=False, visible=True),
                gr.update(visible=False),
                gr.update(value=[]),
                gr.update(visible=False),
                gr.update(value=""),
                gr.update(visible=False, interactive=True),
                gr.update(visible=False, interactive=True),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(choices=["Original"], value="Original", visible=False, interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(value="", visible=False),
            ]

        new_command_button.click(
            fn=backend.reset_data,
            inputs=[],
            outputs=[],
        ).success(
            fn=full_reset_ui,
            inputs=[],
            outputs=RESETABLE_FLOW,
            show_progress="hidden",
        )

    return ui
