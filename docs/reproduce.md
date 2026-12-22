# Reproduce

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

## Stage 1: the benchmark

```sh
uv sync
cp .env.example .env    # set SEC_USER_AGENT="Your Name you@example.com"

# 1. Data: releases, links to 10-Q/10-K, XBRL answer key
uv run python -m secbench.releases AAPL CAT HD MSFT NFLX NKE NVDA ORCL WMT XOM \
    --since 2025-04-01 --until 2026-10-10
uv run python -m secbench.link
uv run python -m secbench.answers
uv run python -m secbench.grade --check-inputs   # every answer is in the model input

# 2. One run per model and prompt; each run is graded when it finishes
uv run python -m secbench.extract --env-file .env.gpt-6-luna --prompt extract_v2

# 3. Comparison table and chart
uv run python -m secbench.compare --gpu-hourly 1
uv run python scripts/plot_results.py

uv run pytest
```

Each model gets a settings file. For an API model:

```sh
# .env.gpt-6-luna
MODEL_PROVIDER=openai
MODEL_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-6-luna
MODEL_API_KEY=...
MODEL_EFFORT=medium
MODEL_PRICE_INPUT=0.1
MODEL_PRICE_OUTPUT=0.5
```

For an open model, serve it with vLLM's OpenAI-compatible server on the A100, one
model at a time:

```sh
vllm serve openai/gpt-oss-20b --max-model-len 65536
vllm serve google/gemma-3-12b-it --max-model-len 65536
vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 65536
vllm serve Qwen/Qwen3-8B --max-model-len 40960
```

and point its settings file at it:

```sh
# .env.llama-8b
MODEL_BASE_URL=http://localhost:8000/v1
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
MODEL_TEMPERATURE=0
MODEL_CONCURRENCY=16
MODEL_GPU_HOURLY=1
```

Qwen3-8B without thinking adds two settings (single-quote the JSON in a settings file):

```sh
# .env.qwen3-8b-nothink
MODEL_BASE_URL=http://localhost:8000/v1
MODEL_NAME=Qwen/Qwen3-8B
MODEL_TEMPERATURE=0
MODEL_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
MODEL_CONCURRENCY=16
MODEL_GPU_HOURLY=1
```

Claude models use `MODEL_PROVIDER=anthropic`. Every run saves its raw requests and
replies under `runs/`. SEC data can be amended, so a fresh download may differ
slightly.

## Stage 2: fine-tuning and the test sets

Each module's docstring gives its options.

```sh
# 1. Data: the companies and splits, every company's releases, links and answers,
#    the frozen split files, and the training labels
uv run python -m secbench.companies --revision 1382097112
uv run python -m secbench.stage2
uv run python -m secbench.splits
uv run python -m secbench.labels

# 2. Training and checkpoint choice on validation, on a GPU instance
uv run python -m secbench.bundle
bash scripts/vast_setup.sh gpu-bundle-<commit>.tar configs/train/qwen3-8b-2k.toml

# 3. Test predictions on a GPU instance, one split at a time, graded on the laptop
uv run python -m secbench.bundle --test-config configs/test/qwen3-8b-2k.toml \
    --split company_test
bash scripts/vast_setup.sh gpu-bundle-<commit>-company_test.tar --split company_test \
    --gpu-hourly <price per hour>
uv run python -m secbench.grade runs/qwen3-8b-2k--company_test--step-00025/ \
    --links data/splits/company_test/links.csv \
    --answers data/splits/company_test/answers.csv --releases data/stage2/releases

# 4. The API references on the same split
uv run python -m secbench.extract --env-file .env.gpt-6-luna --prompt extract_v2 \
    --run-name gpt-6-luna--company_test --links data/splits/company_test/links.csv \
    --answers data/splits/company_test/answers.csv --releases data/stage2/releases

# 5. The report and its chart
uv run python -m secbench.testreport
uv run python scripts/plot_test_results.py
```

From a fresh clone these commands won't regenerate the reported results exactly.
`secbench.splits` stops if a fresh download changes any frozen release's links,
answers or input (company facts lacked some filings at the 2026-10-28 download). The
test config accepts only the original step-00025 adapter (sha256 b93376d9…), which
isn't in the repository. And `secbench.testreport` reads the original runs, their test
records and the logs that `configs/report/stage2.toml` names (`runs/` and `training/`
aren't tracked).

## Stage 3: serving

```sh
# 1. The AWQ calibration examples and the bundle, on the laptop
uv run python -m secbench.quantize calibration --config configs/serving/qwen3-8b-2k.toml
uv run python -m secbench.bundle --serving-config configs/serving/qwen3-8b-2k.toml

# 2. Every variant on a GPU instance (an H100 with 100 GB free disk)
bash scripts/vast_setup.sh gpu-bundle-<commit>-serving.tar --serving \
    --gpu-hourly <price per hour>

# 3. The report and its chart, on the laptop
uv run python -m secbench.servereport
uv run python scripts/plot_serving.py
```

Like the test config, the serving config accepts only the original step-00025 adapter,
and the report reads the session's files under `training/` and `runs/`.
