# AutoGen Projects: Backend

A single FastAPI app (`app.py`) that serves five AutoGen demos, using a free Gemini API key.

| Route | Project |
|---|---|
| `POST /autogen/agent3` | Trip Planner (RoundRobinGroupChat, tools, memory, human feedback) |
| `POST /autogen/agent4` | Data Analyst (code writing and execution on a CSV) |
| `POST /autogen/agent5` | Customer Support Desk (Swarm handoffs, refund approval) |
| `POST /autogen/agent7` | Content Studio (GraphFlow fan-out / fan-in, web search) |
| `POST /autogen/agent9` | Feature Factory (GraphFlow with test and review loops) |
| `GET /` | Health check: `{"status": "ok"}` |

Every POST takes `{"input": "..."}` and always returns `{"output": "..."}`. Errors, timeouts and quota problems come back as a friendly message in `output`, never as a stack trace.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Create a `.env` file next to `app.py` (it is git-ignored):

```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-2.5-flash-lite
```

`gemini-2.5-flash-lite` is the model tested with all five routes. Other Gemini models can fail on the agents that call tools (agents 3, 5 and 9) with a "missing thought_signature" error.

## Run

```powershell
.venv\Scripts\python -m uvicorn app:app --port 8000
```

Quick test:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/
Invoke-RestMethod -Method Post http://127.0.0.1:8000/autogen/agent5 -ContentType "application/json" -Body '{"input":"APPROVE REFUND A-1041"}'
```

In Postman, use POST, header `Content-Type: application/json`, and raw body `{"input": "Add a function is_prime(n) that returns True for prime numbers."}`.

## Input formats

- **agent3:** a trip request. Add `feedback: ...` at the end to give the planner one round of feedback. Without it, the plan is approved automatically.
- **agent4:** a question, then a line containing only `CSV:`, then the CSV text.
- **agent5:** a customer message (sample orders are A-1041 to A-1045). A refund waits for approval; send `APPROVE REFUND <order id>` to issue it. The approval step uses no model call.
- **agent7:** a product brief. Add `feedback: ...` for one editing round.
- **agent9:** a feature request in plain English.

## Limits that keep model calls low

- Every team has stop rules and a maximum message count.
- Each run has a 90 second timeout, and each model call has a 40 second timeout.
- One run at a time (a semaphore). Other requests wait briefly, then get a "busy" message.
- Input is capped at 60,000 characters.

Approximate model calls per run: agent3 about 3, agent4 2 to 4, agent5 2 to 3, agent7 about 6 to 8, agent9 6 to 15. The free tier allows roughly 20 requests per day per model, so one or two runs of agent9 can use the day's quota.

## Safety notes

- Code written by the model runs with `LocalCommandLineCodeExecutor` in a fresh temporary folder, with a 30 second timeout.
- Before execution, Python code is checked and blocked if it imports modules outside an allowlist or uses calls such as `exec`, `eval` or `open` outside the work folder. Shell code blocks are not run.
- `GEMINI_API_KEY` is removed from the process environment after it is read, so executed code cannot see it.
- Agent9's `write_file` and `read_file` tools only touch files inside the run's temporary folder. Its state is saved to `state.json` there, and old folders are cleaned up after 6 hours.
- This is a demo setup. Local execution is not a full sandbox, so do not expose it publicly without adding real isolation.

## Dependencies

Versions in `requirements.txt` are pinned to the ones the tests were run with: AutoGen 0.7.5, FastAPI 0.166.0, uvicorn 0.56.0 and ddgs 9.16.1. `python-dotenv` is optional; without it a small built-in `.env` reader is used.
