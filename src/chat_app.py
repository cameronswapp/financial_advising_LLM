"""Small Gradio chat demo backed by the client database and saved LoRA.

Start an ephemeral Modal deployment from the project root with:

    uv run modal serve src/chat_app.py

The URL printed by Modal is the chat interface. Stop the ephemeral app with
Ctrl-C when finished.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import modal
from fastapi import FastAPI, HTTPException, Request


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Modal builds the local database into the image; runtime code uses this copy.
DATABASE_PATH = PROJECT_ROOT / "client_profiles.db"
REMOTE_DATABASE_PATH = "/root/client_profiles.db"

# Keep the inference settings together so the deployed model and prompt limits
# can be reviewed without searching through the UI callbacks.
MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
ADAPTER_PATH = "/artifacts/qwen3-4b-instruct-2507-20261213-043844/adapter"
MAX_MODEL_LENGTH = 2048
MAX_NEW_TOKENS = 256

SYSTEM_PROMPT = """You are a financial-advising assistant. Answer using the supplied context.
Do not invent client-specific facts. If the context says No Records Found,
explain that no matching client record was found and ask the user for details
that would help answer their question. Distinguish general guidance from facts
about a client. Respond only in English. Do not emit tool calls, tool-call
markers, or other control tokens; answer in plain text."""

TOOL_CALL_MARKERS = re.compile(r"</?\s*tool_call\s*>", flags=re.IGNORECASE)

app = modal.App("financial-advising-chat")

chat_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.21.0",
        "transformers==5.8.1",
        "gradio>=5.38.2",
    )
    .env(
        {
            "HF_HOME": "/model-cache",
            # Avoid FlashInfer's runtime JIT sampler build, which was
            # interrupted during container startup on Modal.
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
    # Local files must be added after image build steps. Copying the small
    # SQLite database into the image makes the demo self-contained.
    .add_local_file(DATABASE_PATH, REMOTE_DATABASE_PATH, copy=True)
)

model_cache_volume = modal.Volume.from_name(
    "financial-advising-lora-model-cache", create_if_missing=True
)
artifacts_volume = modal.Volume.from_name(
    "financial-advising-lora-artifacts", create_if_missing=True
)


def lookup_client(name: str) -> tuple[str, str, bool]:
    """Return status, JSON context, and whether no record matched."""
    normalized_name = name.strip()
    if not normalized_name:
        return "Please enter a name to begin.", "No Records Found", False

    # Parameter binding keeps the supplied name as data rather than SQL text.
    with sqlite3.connect(REMOTE_DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM client_profiles WHERE name = ? COLLATE NOCASE LIMIT 2",
            (normalized_name,),
        ).fetchall()

    if not rows:
        return (
            "No matching client record found. You can still ask a general question.",
            "No Records Found",
            True,
        )
    if len(rows) > 1:
        return (
            f"More than one record matches ‘{normalized_name}’. Please contact the project administrator.",
            "No Records Found",
            False,
        )

    record = json.dumps(dict(rows[0]), ensure_ascii=False)
    return (
        f"Loaded the profile for {rows[0]['name']}. Ask a question to get started.",
        record,
        False,
    )


@app.cls(
    image=chat_image,
    gpu="T4",
    timeout=60 * 60,
    scaledown_window=5 * 60,
    # Gradio keeps session and queue state in memory. One container avoids
    # requests from the same browser session landing on different replicas.
    max_containers=1,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={
        "/model-cache": model_cache_volume,
        "/artifacts": artifacts_volume,
    },
)
@modal.concurrent(max_inputs=100)
class FinancialAdvisingChat:
    @modal.enter()
    def load_model(self) -> None:
        from transformers import AutoTokenizer
        from vllm import SamplingParams
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.lora.request import LoRARequest
        from vllm.sampling_params import RequestOutputKind
        from vllm.v1.engine.async_llm import AsyncLLM

        # Fail early with a clear message if the configured Modal volume path
        # does not contain a saved PEFT adapter.
        adapter_config = Path(ADAPTER_PATH) / "adapter_config.json"
        if not adapter_config.is_file():
            raise FileNotFoundError(
                f"LoRA adapter not found at {ADAPTER_PATH}. Check that the path "
                "matches a directory in the financial-advising-lora-artifacts volume."
            )

        print(f"Loading base model {MODEL_NAME} with adapter {ADAPTER_PATH}")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        engine_args = AsyncEngineArgs(
            model=MODEL_NAME,
            enable_lora=True,
            max_lora_rank=16,
            max_loras=1,
            max_model_len=MAX_MODEL_LENGTH,
            gpu_memory_utilization=0.90,
            # Avoid capturing dozens of CUDA graphs on the T4 during startup.
            # This trades some inference throughput for a simpler, faster startup.
            enforce_eager=True,
        )
        self.model = AsyncLLM.from_engine_args(engine_args)
        self.lora_request = LoRARequest("financial-advisor", 1, ADAPTER_PATH)
        self.sampling_params = SamplingParams(
            temperature=0.1,
            top_p=0.9,
            max_tokens=MAX_NEW_TOKENS,
            output_kind=RequestOutputKind.DELTA,
        )

    @modal.exit()
    def shutdown_model(self) -> None:
        if hasattr(self, "model"):
            self.model.shutdown()

    async def _stream_answer(
        self, message: str, history: list[dict[str, Any]], context: str
    ) -> AsyncIterator[str]:
        # Rebuild every prompt with the fixed client context and newest query;
        # only older conversation turns are eligible for trimming.
        context = context or "No Records Found"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        retained_history = list(history)
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{message.strip()}",
            }
        )

        def format_messages(chat_history: list[dict[str, Any]], tokenize: bool):
            full_messages = [messages[0], *chat_history, messages[-1]]
            return self.tokenizer.apply_chat_template(
                full_messages,
                tokenize=tokenize,
                add_generation_prompt=True,
                enable_thinking=False,
            )

        # Reserve space for generation so prompt plus completion fits the
        # model's configured context window.
        prompt_token_limit = MAX_MODEL_LENGTH - MAX_NEW_TOKENS
        while len(format_messages(retained_history, tokenize=True)) > prompt_token_limit:
            if len(retained_history) < 2:
                raise ValueError(
                    "The profile and current question are too long for the configured context window."
                )
            # Drop the oldest complete user/assistant exchange. The active
            # profile and current question are rebuilt into every prompt.
            retained_history = retained_history[2:]

        prompt = format_messages(retained_history, tokenize=False)
        request_id = str(uuid.uuid4())
        async for output in self.model.generate(
            prompt=prompt,
            sampling_params=self.sampling_params,
            request_id=request_id,
            lora_request=self.lora_request,
        ):
            if output.outputs and output.outputs[0].text:
                yield output.outputs[0].text

    @modal.asgi_app()
    def web(self):
        import gradio as gr

        # Loading a name starts a fresh session and returns the profile as
        # Gradio state, keeping database JSON out of the visible chat.
        def start_chat(name: str):
            status, context, no_match = lookup_client(name)
            has_name = bool(name and name.strip())
            warning = gr.update(
                value="Warning: No matching client records found.",
                visible=True,
            ) if no_match else gr.update(value="", visible=False)
            return status, context, warning, gr.update(visible=has_name), []

        # Gradio consumes this async generator to update the last assistant
        # message as vLLM emits each text delta.
        async def respond(
            message: str, history: list[dict[str, Any]] | None, context: str
        ):
            if not message or not message.strip():
                yield history or [], ""
                return
            history = history or []
            updated_history = history + [
                {"role": "user", "content": message.strip()},
                {"role": "assistant", "content": ""},
            ]
            answer = ""
            try:
                async for token_text in self._stream_answer(message, history, context):
                    answer += token_text
                    visible_answer = TOOL_CALL_MARKERS.sub("", answer)
                    updated_history[-1] = {
                        "role": "assistant",
                        "content": visible_answer,
                    }
                    yield updated_history.copy(), ""
                if not TOOL_CALL_MARKERS.sub("", answer).strip():
                    updated_history[-1] = {
                        "role": "assistant",
                        "content": "I couldn't produce a response. Please try rephrasing your question.",
                    }
                    yield updated_history, ""
            except Exception:
                logging.exception("Chat generation failed")
                updated_history[-1] = {
                    "role": "assistant",
                    "content": (
                        "I couldn't complete that response. Please try again. "
                        "If the problem continues, check the Modal logs."
                    ),
                }
                yield updated_history, ""

        # Build the UI inside an ASGI app so Modal can serve Gradio at `/`.
        with gr.Blocks(title="Financial Advising Chat") as demo:
            gr.Markdown("# Financial Advising Chat\nEnter a client name to begin.")
            with gr.Row():
                with gr.Column(scale=4):
                    name = gr.Textbox(
                        label="Client name",
                        placeholder="For example, Michael Scott",
                    )
                    name_warning = gr.Markdown(
                        value="",
                        visible=False,
                        elem_id="name-warning",
                    )
                start = gr.Button("Load profile / Restart chat", variant="primary", scale=1)
            status = gr.Markdown()
            context_state = gr.State("No Records Found")
            with gr.Column(visible=False) as chat_panel:
                # Gradio 6 uses role/content message dictionaries by default;
                # its Chatbot no longer accepts the `type` argument.
                chatbot = gr.Chatbot(label="Conversation", height=480)
                with gr.Row():
                    message = gr.Textbox(
                        label="Your question",
                        placeholder="Ask a question or follow up without re-entering the name.",
                        show_label=False,
                        scale=5,
                    )
                    send = gr.Button("Send", variant="primary", scale=1)

            start.click(
                start_chat,
                inputs=[name],
                outputs=[status, context_state, name_warning, chat_panel, chatbot],
                queue=False,
            )
            name.submit(
                start_chat,
                inputs=[name],
                outputs=[status, context_state, name_warning, chat_panel, chatbot],
                queue=False,
            )
            send.click(
                respond,
                inputs=[message, chatbot, context_state],
                outputs=[chatbot, message],
                # Gradio streams generator callbacks through its queue/SSE API.
                queue=True,
            )
            message.submit(
                respond,
                inputs=[message, chatbot, context_state],
                outputs=[chatbot, message],
                queue=True,
            )

        web_app = FastAPI()

        @web_app.post("/api/chat")
        async def api_chat(request: Request):
            """Return one completed answer as JSON for non-Gradio clients."""
            try:
                payload = await request.json()
            except ValueError as error:
                raise HTTPException(
                    status_code=400, detail="Request body must be valid JSON."
                ) from error

            if not isinstance(payload, dict):
                raise HTTPException(
                    status_code=400, detail="Request body must be a JSON object."
                )

            name = payload.get("name")
            message_text = payload.get("message")
            history = payload.get("history", [])
            if not isinstance(name, str) or not name.strip():
                raise HTTPException(
                    status_code=422, detail="'name' must be a non-empty string."
                )
            if not isinstance(message_text, str) or not message_text.strip():
                raise HTTPException(
                    status_code=422, detail="'message' must be a non-empty string."
                )
            if not isinstance(history, list) or any(
                not isinstance(turn, dict)
                or not isinstance(turn.get("role"), str)
                or turn["role"] not in {"user", "assistant"}
                or not isinstance(turn.get("content"), str)
                for turn in history
            ):
                raise HTTPException(
                    status_code=422,
                    detail="'history' must be a list of role/content user and assistant messages.",
                )

            # Resolve the profile on each API request; callers retain their own
            # conversation state by sending previous turns in the next request.
            status, context, _ = lookup_client(name)
            answer_parts = []
            async for token in self._stream_answer(message_text, history, context):
                answer_parts.append(token)
            answer = "".join(answer_parts)
            answer = TOOL_CALL_MARKERS.sub("", answer).strip()
            if not answer:
                answer = (
                    "I couldn't produce a response. Please try rephrasing your question."
                )

            return {
                "answer": answer,
                "profile_found": context != "No Records Found",
                "status": status,
            }

        demo.queue(default_concurrency_limit=1)
        return gr.mount_gradio_app(
            web_app,
            demo,
            path="/",
            css="""
            #name-warning, #name-warning p {
                color: #c62828 !important;
                font-weight: 600 !important;
            }
            .gradio-container button.primary {
                background: #000 !important;
                border-color: #000 !important;
                color: #fff !important;
            }
            .gradio-container button.primary:hover {
                background: #222 !important;
                border-color: #222 !important;
            }
            """,
        )
