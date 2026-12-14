# Financial Advising LoRA Demo

This project includes synthetic financial profiles, a SQLite client database,
synthetic training and test data, and a Qwen3-4B-Instruct LoRA adapter trained
with Unsloth on Modal.

## Live model

Open the deployed Gradio dashboard at:

<https://cameronswapp--financial-advising-chat-financialadvisingchat-web.us-east.modal.run>

The same deployment's FastAPI endpoint is:

<https://cameronswapp--financial-advising-chat-financialadvisingchat-web.us-east.modal.run/api/chat>

If the model has not been used recently, loading the web page and completing
the first chat or API request may take a couple of minutes while Modal starts
the container and loads the model. Later requests should be faster while the
model remains warm.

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

## Database information and model focus

Each fictional client profile stores these fields:

| Field | What it represents |
| --- | --- |
| `client_id` | Unique profile ID |
| `name` | Client name used for lookup |
| `age` | Age in years |
| `job` | Occupation or retired status |
| `salary` | Annual salary |
| `emergency_fund` | Emergency savings balance |
| `retirement_401k` | 401(k) balance |
| `investment` | Other investments balance |
| `total_debt` | Total debt balance |
| `years_until_retirement` | Estimated years until retirement; zero for retired profiles |

The model is designed to apply the project's simple debt and emergency-fund
guidelines to the supplied profile. For debt, it compares total debt with
one-third of annual salary; when debt exceeds that screen, the project guidance
is to make a payoff plan, generally prioritizing higher-interest debt. This is
a project-specific debt-to-salary screen, not a full debt-to-income calculation:
the database does not store monthly income, debt payments, or interest rates.

For emergency savings, the project guidance uses a target of at least six
months of expenses. The database contains the emergency-fund balance but not
monthly expenses, so the model should ask for monthly expenses before judging
whether the fund is adequate or advise what the maximum monthly budget that
the fund can support is. These are simplified project guidelines, not a
substitute for individualized financial advice.

## JSON API

The same Modal deployment exposes a non-streaming FastAPI route at
`POST /api/chat`. Send the client name,
the new message, and any previous conversation turns as JSON:

```json
{
  "name": "Michael Scott",
  "message": "What is my salary?",
  "history": [
    {"role": "user", "content": "What is my name?"},
    {"role": "assistant", "content": "Your profile lists Michael Scott."}
  ]
}
```

For a quick command-line request, run this from a shell with `curl` installed:

```bash
curl -i --max-time 300 \
  -X POST "https://cameronswapp--financial-advising-chat-financialadvisingchat-web.us-east.modal.run/api/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Michael Scott",
    "message": "What is my name?",
    "history": []
  }'
```

The response is JSON containing `answer`, `profile_found`, and `status`. The
request waits for the complete answer; the Gradio chat page continues to stream
tokens independently. The API does not store conversation history, so callers
send prior turns with each request. After adding or changing the route, update
the deployment from the project root with:

```bash
uv run modal deploy src/chat_app.py
```

## Test-set evaluation

The evaluator compares the base model and LoRA on the same held-out synthetic
test set using ROUGE F1. The latest recorded results are:

| Metric | Base model | LoRA | Change |
| --- | ---: | ---: | ---: |
| ROUGE-1 | 0.5332 | 0.6093 | +0.0762 |
| ROUGE-2 | 0.3248 | 0.4346 | +0.1097 |
| ROUGE-L | 0.4310 | 0.5250 | +0.0940 |

These scores measure overlap with the synthetic reference answers; they do not
by themselves establish financial accuracy.

## Calling the model from the Gradio API page

In the deployed dashboard, select **Use via API** in the Gradio footer. This
opens Gradio's generated API guide for the dashboard's UI actions and provides
Python/JavaScript client examples. Use that guide when you want to call the
Gradio interface programmatically. Use the `/api/chat` route above when you
want the simpler custom request containing a client name, message, and history.
