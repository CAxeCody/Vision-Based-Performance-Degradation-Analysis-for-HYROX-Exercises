# Local multimodal feedback service

New requests default to [grounded feedback v2.2](FEEDBACK_METRIC_GROUNDING.md): typed metric
facts, exact explanations, explicitly cited review cues and withholding of inconsistent
claims. Historical v1 requests/responses are preserved and remain auditable. A same-video
retry is a development regression, not independent validation of coaching effectiveness.
The guide also provides `--focus-phase-review` for smaller phase-comparison requests.

The optional service is **Ollama v0.40.16 + qwen3-vl:4b-instruct (Q4_K_M)**.
It is separate from the production pipeline and depth MLP. No fine-tuning occurs.
Runtime binaries and model weights are stored under ignored `outputs/local_llm/`.
No global Python package, system service or startup task is installed.

Official references:
[Windows portable runtime](https://docs.ollama.com/windows),
[Qwen3-VL 4B Instruct](https://ollama.com/library/qwen3-vl:4b-instruct),
[chat API](https://docs.ollama.com/api/chat),
[structured output](https://docs.ollama.com/capabilities/structured-outputs),
[local-only settings](https://docs.ollama.com/faq).

## Start and inspect

```powershell
./scripts/start_local_feedback.ps1
Invoke-RestMethod http://127.0.0.1:11434/api/version
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

For this local installation the verified official portable runtime lives at
`outputs/local_llm/v0.40.16/ollama.exe`. `runtime_receipt.json` records the archive
URL/SHA-256 and executable hash. The Windows executable's Authenticode signature
was checked against Ollama Inc. The downloaded ZIP was removed only after verified
extraction; the runtime is retained. `installed_models.json` records the model digest.

The startup script binds `127.0.0.1:11434`, disables cloud features with
`OLLAMA_NO_CLOUD=1`, uses project-local model storage, sets one concurrent request
and a five-minute model keep-alive. It does not modify persistent system environment
variables or enable LAN access. An existing service is not replaced.

The client additionally restricts endpoints to literal loopback addresses, disables
HTTP proxies and redirects, rejects cloud model tags and checks installed-model
metadata. It never downloads a model or falls back to a remote provider during inference.

On another machine, install an official Ollama runtime or configure an existing
local service and explicitly pull `qwen3-vl:4b-instruct`. The service/model binaries
are intentionally not Git assets. The model is approximately 3.3 GB, in addition
to the portable runtime libraries. No API key is required.

## Run the frozen comparison

First generate an evidence run using `src/run_wall_ball_feedback.py`; see
[the evidence guide](WALL_BALL_FEEDBACK.md). Then:

```powershell
python src/run_local_feedback.py --run-dir <feedback-run-directory> --condition all
```

The three conditions are:

1. `evidence_only`: structured computed evidence and coaching sources.
2. `video_only`: timestamped 3x3 contact sheets plus identical sources/rep boundaries.
3. `video_plus_evidence`: the same image bytes plus structured evidence.

The names retain the planned video experiment terminology, but **the actual transport
is sparse contact sheets, not full-video input**. Exact timing claims cannot be
validated from those images alone. The frozen native-rate clips remain available
for human review. No depth MLP color or human depth label is passed as quality truth.

Both image conditions require `--video` when preparing the evidence run. Without
images, they are blocked; evidence-only remains usable. The frame/rep CSVs stay
the same regardless of whether the optional service runs.

Fixed initial settings: temperature 0, seed 5810, 16,384-token context and at most
3,000 generated tokens. A structured JSON schema constrains output format, not
the truth of the text. Fixed settings do not guarantee bitwise determinism on all GPUs.
There is no test-driven prompt/model selection in this pilot.

Each actual request gets a new `llm_runs/<condition>/<timestamp>/` folder containing:

- `wire_request_without_base64.json` plus image hashes and complete wire-request hash;
- `raw_response.json` and parsed, unedited `response.json`;
- `audit.json`: mechanical reference/numeric checks, not expert correctness;
- `execution_started.json` and `execution.json`: installed model digest, runtime,
  sampling settings, completion/failure, elapsed time and token counters.

Failures preserve the original response and error; no automatic retry or template
substitution hides them. The final CLI path is a separate `comparison.html` with
all actual responses, matched-rep template baseline and blank human-review CSV.

An externally obtained response can also be checked without calling any service:

```powershell
python src/audit_feedback_response.py --run-dir <run> --condition video_plus_evidence --response <response.json> --output <new-audit.json>
```

Prompt/evidence/image hashes bind inputs. Source references and numerical agreement
do not establish correctness of recommendations. All natural-language advice remains
experimental until reviewed against actual motion and appropriate expertise.

## Stop

```powershell
./scripts/stop_local_feedback.ps1
```

This stops only the process whose PID and executable path match this project's
runtime. The model otherwise unloads after five minutes idle; the listener remains
available. No training, cloud video upload or Git commit/push is part of these commands.
