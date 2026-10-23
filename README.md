# ReviewerBrain

**Capturing and Replicating Reviewer Expertise Using Locally Deployed LLMs**

ReviewerBrain is a research project investigating whether reviewer-specific retrieval and parameter-efficient fine-tuning can shape code-review behavior toward a particular reviewer's historical feedback. General-purpose LLMs can review code; reproducing the preferences, concerns, and feedback style of one human reviewer is a separate challenge. ReviewerBrain combines retrieval-augmented generation (RAG) over that reviewer's past comments with a separately trained LoRA/QLoRA adapter. The project does not establish that reviewer behavior has been successfully replicated or that any mode is superior.

The current workbench supports two reviewer profiles, four research modes, and local inference through llama.cpp. RAG indexes and held-out retrieval artifacts are implemented. The adapter training workflow is implemented, but its provenance and training outcomes are not established in the repository; reviewer-fidelity conclusions require independent human evaluation.

## Research objective

The project asks whether reviewer-specific historical evidence, reviewer-specific fine-tuning, or their combination changes the issues and feedback generated for new code diffs. The intended setting is local inference: the Streamlit UI calls a loopback llama.cpp server, which must be started separately. Training is a distinct Kaggle GPU workflow.

## Key features

- Historical PR review collection, cleaning, and reviewer-specific SFT preparation.
- PR-level held-out splitting and filtering to prevent held-out PRs from entering retrieval results or SFT data.
- Comment-first embeddings and reviewer-specific ChromaDB retrieval indexes.
- Four separately implemented generation modes with versioned prompts.
- A Streamlit workbench for reviewer selection, diff input, generation, and diagnostics.
- Retrieval, latency, token, automated-analysis, and blinded human-annotation tooling. Tooling and artifacts do not by themselves constitute validated review-quality results.

## Architecture

```mermaid
flowchart TD
    A[GitHub PR review history] --> B[Collection and cleaning]
    B --> C[Reviewer-specific examples]
    C --> D[PR-level held-out split]
    D --> E[Comment-first embeddings]
    E --> F[Per-reviewer ChromaDB indexes]
    C --> G[Leakage-guarded SFT dataset]
    G --> H[QLoRA training workflow on Kaggle GPU]
    H -. adapter artifacts, when available .-> I[Local llama.cpp server]
    F --> J[Four-mode inference pipeline]
    I --> J
    J --> K[Streamlit workbench]
    J --> L[Evaluation and human review]
```

Collection, preprocessing, retrieval, inference modes, evaluation tooling, and the UI are implemented. Adapters are external generated artifacts and are not tracked. The configured Kaggle training workflow has not been documented as completed with traceable training reports. The diagram describes the implemented workflow, not an assertion that every stage has produced a validated result.

### Research modes

| Mode | Prompt | Retrieval | Reviewer adapter |
|---|---|---|---|
| `base` | `baseline_v1` | No | No |
| `base_rag` | `rag_v1` | Yes | No |
| `lora` | `sft_v1` | No | Yes |
| `lora_rag` | `rag_v1` | Yes | Yes |

Base inference uses the base model and a general baseline prompt. RAG retrieves up to three similar historical review examples from the selected reviewer index (cosine threshold 0.5) and includes them in the prompt. LoRA inference activates the selected reviewer's adapter. The combined mode does both. Prompt templates differ between modes, so comparisons are comparisons of system bundles and do not isolate the causal effect of retrieval or fine-tuning.

## Technology stack

| Component | Role |
|---|---|
| Python | Data, retrieval, inference orchestration, evaluation, and UI |
| PyTorch, Transformers, PEFT, bitsandbytes | GPU-side QLoRA training workflow; dependencies are isolated in `requirements-training.txt` |
| Qwen2.5-Coder-7B-Instruct | Configured Hugging Face training base model |
| llama.cpp | Only inference backend exposed by the current Streamlit UI; serves a local GGUF model and optional LoRA adapters |
| Streamlit | Local research workbench in `ui/app.py` |
| ChromaDB | Persistent vector indexes, one collection per reviewer plus a combined collection |
| Sentence Transformers, `all-MiniLM-L6-v2` | CPU embedding generation; 384-dimensional embeddings |

The inference endpoint defaults to `http://127.0.0.1:8080`. The UI does not start the model server. The project also contains other experimental CLI backends, but Ollama is not a UI backend.

## Setup and UI usage (Windows PowerShell)

### Install the project

The raw reviewer datasets and held-out query artifact are tracked with Git LFS. Install Git LFS before cloning so those files are populated.

```powershell
git lfs install
git clone https://github.com/SamarthGautam1/ReviewerBrain.git
Set-Location ReviewerBrain
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements.txt
```

`pyproject.toml` requires Python 3.10 or newer. `requirements.txt` contains retrieval, embedding, data, and test dependencies; it pins PyTorch and related packages, which may require a compatible Python/platform combination. Training-only GPU dependencies belong to `requirements-training.txt` and the Kaggle workflow; they are not needed to launch the UI. The repo's license is Apache-2.0 (`LICENSE`).

### Model and adapter files

Model weights and trained adapters are not tracked in Git. Obtain a llama.cpp-compatible GGUF build of the configured Qwen2.5-Coder-7B model separately. For LoRA modes, obtain PEFT adapter directories containing `adapter_config.json` and `adapter_model.safetensors` and place them at `adapters/thockin/` and `adapters/ezyang/`, respectively. These local paths are ignored by Git. The training configuration names `Qwen/Qwen2.5-Coder-7B-Instruct` as the training base; that Hugging Face model is distinct from the GGUF serving file. Adapter presence and compatibility must be verified for the GGUF build and llama.cpp version in use.

Start a llama.cpp server in a separate PowerShell window. Adjust the executable and model paths to your local installation. The following uses the llama.cpp server's `--lora` option to load both reviewer adapters at startup:

```powershell
& 'C:\path\to\llama-server.exe' `
  --model 'D:\models\qwen2.5-coder-7b-instruct.gguf' `
  --lora 'D:\New folder\ReviewerBrain\adapters\thockin' `
  --lora 'D:\New folder\ReviewerBrain\adapters\ezyang' `
  --host 127.0.0.1 `
  --port 8080
```

The exact server binary, GGUF file, and adapter paths are machine-specific and are not supplied by the repository. The UI uses llama.cpp's adapter listing and control API to select the requested reviewer and disable adapters for base modes. Confirm that your llama.cpp build accepts the adapter format and multiple `--lora` arguments. The endpoint constant is in `src/reviewerbrain/inference/llama_cpp_client.py`; changing it is a source configuration change.

Launch the workbench from the repository root in another PowerShell window:

```powershell
streamlit run ui/app.py
```

Open [http://localhost:8501](http://localhost:8501). Select **thockin** or **ezyang**, enter a file path and PR title/context, paste a diff or upload a `.diff`, `.patch`, or `.txt` file, then choose `base`, `base_rag`, `lora`, or `lora_rag` and generate. The result panel shows generated findings, elapsed time and token metadata when returned, retrieved examples for RAG modes, prompt details, and request diagnostics. Diff input is capped at 6,000 characters and PR description at 1,000. Adapter modes require the selected adapter to be present and loaded by the server.

## Data and preparation

The tracked raw JSONL datasets are Git LFS files: 839 Kubernetes PRs for `thockin` and 499 PyTorch PRs for `ezyang`. Cleaned data, SFT data, and Chroma indexes are generated locally and ignored by Git. The cleaning pipeline and reproducibility details are in [`docs/methodology/rag_reproduction.md`](docs/methodology/rag_reproduction.md).

Data cleaning and approved amendments emit JSONL sections to stdout; they do not directly write the processed files. Index building expects those processed files to be in place. Follow the complete, verified regeneration procedure in [`docs/methodology/rag_reproduction.md`](docs/methodology/rag_reproduction.md) rather than running the scripts without their required output handling. Once the cleaned corpora are available, build the leakage-guarded SFT data with:

```powershell
python scripts/training/build_sft_dataset.py
```

For adapter training, follow [`kaggle/README.md`](kaggle/README.md). The workflow is designed for a Kaggle GPU and requires cleaned corpora to be attached there. It is not a local UI setup step, and no trained adapter or training result is distributed in Git.

## Evaluation methodology and status

The retrieval evaluator uses a deterministic per-reviewer PR-level split: every fifth sorted unique PR is held out, and all examples from held-out PRs are excluded from the retrieval index. The frozen retrieval setup uses comment-first representation, `all-MiniLM-L6-v2`, cosine similarity, top three results, and a 0.5 similarity gate. The committed held-out artifact contains 496 retrieval queries. Retrieval metrics are file/directory-location proxies, not direct measurements of review quality.

The inference harness records the mode, prompt, retrieval evidence, backend metadata, latency, and token counts where available. Evaluation scripts include reference-match and automated issue-quality analysis plus preparation and scoring workflows for blinded annotations. `score_query` only scores complete, verified reference inventories and adjudicated findings. The local 2026 evaluation artifacts include 200 generated records across 50 queries and four modes, but their provenance notes that adapter training provenance needs resolution. The automated judge failed its discrimination check, and the human rating sheet has no scores. Issue-quality metrics remain pending human adjudication. These artifacts do not support claims of accuracy, reviewer fidelity, speedup, significance, or superiority.

Human review is needed to assess correctness, relevance, localization, actionability, severity, false positives, and reviewer fidelity. The current sample is limited, prompt templates differ by mode, and historical comments are incomplete evidence of all issues in a change. See [`evaluations/reports/rag_evaluation.md`](evaluations/reports/rag_evaluation.md) and the generated research report under `evaluations/finalization/` for methodology and limitations; generated evaluation artifacts are not all committed.

## Tests

Run the repository's test suite from the root:

```powershell
python -m pytest
```

The test suite covers configuration, data splitting and leakage guards, retrieval representation, inference modes, evaluation utilities, and path handling. It does not download or run the 7B model.

## Repository map

| Path | Contents |
|---|---|
| `src/reviewerbrain/` | Retrieval, embeddings, evaluation, training-data, and inference modules |
| `scripts/data/` | Data collection, audit, and cleaning CLIs |
| `scripts/retrieval/` | Chroma index construction |
| `scripts/training/` | SFT preparation and LoRA/QLoRA training entry points |
| `scripts/inference/` | Four-mode pipeline and generation evaluation CLIs |
| `scripts/evaluation/` | Held-out, automated, and annotation evaluation workflows |
| `configs/` | RAG, prompt, and training configurations |
| `data/raw/` | Git LFS source datasets |
| `evaluations/heldout/` | Tracked held-out retrieval query artifact |
| `kaggle/` | GPU training notebook and workflow guide |
| `ui/app.py` | Streamlit local research workbench |
| `tests/` | Unit and workflow tests |

## Current limitations and next steps

- Confirm adapter artifacts and training provenance, then document reproducible training runs.
- Complete blinded human adjudication of issue quality and reviewer fidelity.
- Expand the held-out sample and investigate system-level differences with prompts and adapter provenance controlled.
- Test model and adapter compatibility across documented llama.cpp builds and hardware.

## License

The repository includes an [Apache License 2.0](LICENSE).
