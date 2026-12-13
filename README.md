# Financial Advising LoRA Demo

This project includes synthetic financial profiles, a SQLite client database,
synthetic training and test data, and a Qwen3-4B-Instruct LoRA adapter trained
with Unsloth on Modal.

## Live model

The deployed chat application is available at
[cameronswapp--financial-advising-chat-financialadvisingchat-web.us-east.modal.run](https://cameronswapp--financial-advising-chat-financialadvisingchat-web.us-east.modal.run).

## Start the chat demo

From the project root, run:

```bash
uv run modal serve src/chat_app.py
```

Modal prints a temporary web URL for the Gradio chat. Keep the command running
while using the demo and stop it with `Ctrl-C`. Enter a name and click **Load
profile / Restart chat** to confirm it. This runs an exact name lookup in
`client_profiles.db` and starts a fresh conversation. If there is no match, the
app displays a warning and uses `No Records Found` as context. The selected
context is retained for follow-up questions and each answer streams into the
chat as it is generated. The app uses the LoRA at
`/artifacts/qwen3-4b-instruct-2507-20261213-043844/adapter` in the
`financial-advising-lora-artifacts` Modal Volume.

To use a different adapter, update `ADAPTER_PATH` near the top of
`src/chat_app.py`. To make a persistent Modal deployment, use
`uv run modal deploy src/chat_app.py` instead of `modal serve`.

The database and profiles are fictional project data. The database file is
copied into the Modal image when it is built, so rerun the command after
changing the local database.
