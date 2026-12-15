# AutoGen Multi-Agent Projects Backend

[![Deployed on Render](https://img.shields.io/badge/Deployed%20on-Render-46E3B7?logo=render)](https://YOUR-SERVICE.onrender.com)
[![Model: Gemini 3.1 Flash Lite](https://img.shields.io/badge/Model-Gemini%203.1%20Flash%20Lite-4285F4?logo=googlegemini)](https://aistudio.google.com/)

A FastAPI service that runs five multi-agent projects built with Microsoft AutoGen (AgentChat 0.7). Each project is exposed as a `POST` route that accepts plain text and returns plain text. The language model is Google Gemini, accessed through its OpenAI-compatible endpoint. A browser dashboard at the root URL describes each project and allows it to be run directly.

## Repository Contents

| File | Purpose |
|---|---|
| `app.py` | The complete application: the five agent teams, the API routes and the embedded dashboard. |
| `requirements.txt` | The direct dependencies, pinned to tested versions. |
| `README.md` | This document. |

## Live Service

Base URL: `https://YOUR-SERVICE.onrender.com`

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Interactive dashboard: project details, flow diagrams and a form to run each project. |
| `GET` | `/health` | Health check. Returns `{"status": "ok", "model": "..."}`. |
| `POST` | `/autogen/agent3` | Project 3: Trip Planner with Human Feedback. |
| `POST` | `/autogen/agent4` | Project 4: Data Analyst with Code Execution. |
| `POST` | `/autogen/agent5` | Project 5: Customer Support Desk. |
| `POST` | `/autogen/agent7` | Project 7: Content Studio. |
| `POST` | `/autogen/agent9` | Project 9: Feature Factory. |

## The Five AutoGen Agents

| Route | Project | AutoGen Pattern | Description |
|---|---|---|---|
| `POST /autogen/agent3` | **Trip Planner with Human Feedback** | RoundRobinGroupChat with UserProxyAgent | A planner retrieves the weather forecast through a function tool, reads traveller preferences from `ListMemory` and writes a day-by-day itinerary. A line beginning with `Feedback:` triggers one revision before approval. |
| `POST /autogen/agent4` | **Data Analyst with Code Execution** | RoundRobinGroupChat with CodeExecutorAgent | A coder writes a Python script for the question, an executor runs it against the supplied CSV data in a temporary folder, and an analyst checks the output, requesting corrections when the script fails. |
| `POST /autogen/agent5` | **Customer Support Desk** | Swarm with handoffs | A triage agent hands each message to an orders, FAQ or refund specialist. Refunds are handed to a human and are issued only after `APPROVE REFUND <order number>` is sent. |
| `POST /autogen/agent7` | **Content Studio** | GraphFlow (parallel fan-out and fan-in, conditional edge) | A researcher performs one web search, three writers draft blog copy, SEO material and social posts in parallel, and an editor assembles the pack, requesting further research once if key facts are missing. |
| `POST /autogen/agent9` | **Feature Factory** | GraphFlow with conditional loops and saved state | A planner, test writer, coder, test runner, security reviewer, code reviewer and documentation writer produce a tested feature. Failed tests and requested changes loop back to the coder, and the team state is saved with `save_state`. |

## API Specification

All agent routes use the same contract.

**Request**

```http
POST /autogen/agent{3|4|5|7|9}
Content-Type: application/json

{
  "input": "text"
}
```

**Response**

```json
{
  "output": "text"
}
```

- The response always contains a single `output` field, including when an error occurs; the field then holds an explanatory message.
- Input is limited to 60,000 characters. A malformed body returns HTTP 422 with an explanatory `output`.
- Runs are processed one at a time and are stopped after 90 seconds.

**Input formats**

| Route | Example input |
|---|---|
| `agent3` | `3 days in Lisbon in March, mid budget, loves food` |
| `agent4` | `Which region earned the most?` followed by a line containing only `CSV:` and then the CSV data |
| `agent5` | `Where is order A-1042?`, `I would like a refund for order A-1043`, or `APPROVE REFUND A-1043` |
| `agent7` | `Product: a reusable insulated water bottle. Audience: university students. Tone: practical and friendly.` |
| `agent9` | `Add a function that validates email addresses.` |

## Testing with Postman and cURL

### Postman

1. Set the method to `POST` and the URL to `https://YOUR-SERVICE.onrender.com/autogen/agent5`.
2. Under **Body**, select **raw** and **JSON**, and enter `{"input": "Where is order A-1042?"}`.
3. Send the request and confirm that the response has the form `{"output": "..."}`.
4. Repeat for `agent3`, `agent4`, `agent7` and `agent9` with the inputs listed above.

### cURL (bash)

```bash
curl -X POST https://YOUR-SERVICE.onrender.com/autogen/agent5 \
  -H "Content-Type: application/json" \
  -d '{"input": "Where is order A-1042?"}'
```

### cURL (Windows PowerShell)

In Windows PowerShell, `curl` is an alias for `Invoke-WebRequest`, so call `curl.exe` explicitly. Piping the JSON body through standard input avoids quoting differences between PowerShell versions:

```powershell
'{"input": "Where is order A-1042?"}' | curl.exe -X POST "https://YOUR-SERVICE.onrender.com/autogen/agent5" -H "Content-Type: application/json" --data-binary '@-'
```

## Local Setup

### 1. Create a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux or macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the environment

Create a file named `.env` next to `app.py`. It is read at start-up and must not be committed.

```env
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3.1-flash-lite
```

`GEMINI_MODEL` is optional and defaults to `gemini-3.1-flash-lite`. A free API key is available from Google AI Studio.

### 4. Run the server

```bash
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/` for the dashboard. Alternatively, `python app.py` starts the server on the port given by the `PORT` environment variable (default 8000).

## Deployment on Render

1. Push this repository to GitHub.
2. In Render, create a new **Web Service** from the repository.
3. Use the following settings:

| Setting | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |

4. Add these environment variables:

| Variable | Value |
|---|---|
| `GEMINI_API_KEY` | Your Gemini API key |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` |
| `PYTHON_VERSION` | `3.11.9` |

5. Deploy, then open the service URL to confirm that the dashboard loads and `/health` returns `{"status": "ok", ...}`.

Run the service with a single worker: the queue that serialises runs is held in process memory.

## Limitations

- **Rate limits.** The Gemini free tier allows a limited number of requests per minute and per day. The service spaces model calls at least four seconds apart and retries HTTP 429 and 503 responses with exponential backoff, but a run may still fail when the daily quota is exhausted.
- **Code execution.** Projects 4 and 9 run model-written Python with `LocalCommandLineCodeExecutor` in a temporary folder, with a 30-second timeout and a restrictive import check. This is not a full sandbox.
- **Saved state.** The team state saved by project 9 is written to the server's temporary folder. It is not persistent and is lost when the service restarts or is redeployed.
- **Cold starts.** Free Render instances sleep when idle, so the first request after a period of inactivity may take up to a minute.

## Final Submission Details

| Item | Link |
|---|---|
| Deployed backend URL | `https://YOUR-SERVICE.onrender.com` |
| GitHub repository | `https://github.com/YOUR-USERNAME/YOUR-REPOSITORY` |
