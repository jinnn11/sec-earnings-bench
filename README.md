# Can LLMs read an earnings release without mistakes?

[![tests](https://github.com/jinnn11/sec-earnings-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/jinnn11/sec-earnings-bench/actions/workflows/tests.yml)

Every quarter, public companies announce their revenue, net income and earnings per
share in a press release, and each one lays out its tables differently. I built a
benchmark that asks large language models (LLMs) to pull those figures out, and grades
every answer automatically against the numbers the company files with the SEC in its
next quarterly or annual report. I compared nine models, fine-tuned a small open model
to do the job on one rented GPU, and measured what it costs to serve. For anyone who
needs these figures from thousands of releases, it shows how accurate each model is,
what it costs per document, and which mistakes to check for.

[Results explorer](https://huggingface.co/spaces/Jinnn2001/sec-earnings-explorer)
(every release, figure and verdict) · [Full results](RESULTS.md) ·
[Dataset](https://huggingface.co/datasets/Jinnn2001/sec-earnings-bench) ·
[Fine-tuned model](https://huggingface.co/Jinnn2001/qwen3-8b-sec-earnings-lora) ·
[4-bit version](https://huggingface.co/Jinnn2001/qwen3-8b-sec-earnings-int4-awq)

![Overview: earnings releases matched to an answer key from SEC filings, nine LLMs compared, Qwen3-8B fine-tuned with LoRA and served four ways on one H100, and one grader for every run](figures/overview.png)
*How it fits together: each release gets an answer key from the company's next
filing, nine models are compared, a small one is fine-tuned and then served four ways,
and one grader scores every run.*

## What I found

- **In the nine-model comparison, the best commercial models made no mistakes, and the
  cheapest made almost none.** Claude Opus 5.5, Claude Sonnet 5.5 and GPT-6.1 Sol got
  every figure right. Claude Haiku 5.5 and GPT-6 Luna missed one or two, at less than a
  tenth of the price.
- **Open models mostly got the units wrong, not the numbers.** Their usual mistake was
  the right figure off by a power of ten, such as a table's "in millions" applied
  wrongly. Asking for revenue and net income as printed, with their unit, and doing
  the conversion in code cut their errors by 65%.
- **Fine-tuning a small open model took it from 89% to 99% correct on companies it had
  never seen.** I trained Qwen3-8B on releases labelled automatically from the SEC
  data, and fixed how it would be tested before running the test.
- **Running it with 8-bit weights served 37% more releases per hour** than its
  original set-up, with almost no loss in accuracy.
- **Its advantage is cost, not accuracy.** On newer releases it still trails the
  commercial models by about 2 points. Kept busy on one rented H100 GPU, it costs about
  $0.56 per 1,000 releases, less than half the cheapest commercial model's cost on the
  same releases.

## How it works

1. Download the 8-K filings that announce results (Item 2.02) from SEC EDGAR, and
   convert each press release from HTML to Markdown with its tables intact.
2. Link each release to the company's next 10-Q or 10-K, and take revenue, net income
   and diluted EPS from that filing's XBRL facts (the tagged, machine-readable numbers
   in the filing). A check confirms that every answer is printed in the text the model
   sees.
3. Ask each model for the figures in a fixed JSON format; a reply that fails
   validation gets one retry. Prompt v1 asks for raw dollars. Prompt v2 asks for
   revenue and net income as printed, with their unit, and the code does the
   conversion.
4. Grade each figure: it is correct if it equals the answer at the precision printed.
   A wrong one gets the first verdict that explains it (missing, sign, scale, wrong
   period, wrong line and a few more), and a match that needed a power of ten counts
   as a unit slip.
5. Fine-tune: split the S&P 500's non-financial companies by company and filing date,
   write each training label by code from XBRL (never from a model's output), train a
   LoRA adapter on Qwen3-8B, pick the checkpoint on validation, and score the held-out
   test sets once, under a protocol fixed before any test call.
6. Serve the fine-tuned model four ways with vLLM on one H100 (adapter, merged, FP8 and
   4-bit AWQ), and load-test each from 1 to 64 requests at a time.

| Models | Runs on |
| --- | --- |
| Claude Opus 5.5, Claude Sonnet 5.5, Claude Haiku 5.5 | Anthropic API |
| GPT-6.1 Sol, GPT-6 Luna | OpenAI API |
| gpt-oss-20b, Gemma-3-12B, Llama-3.1-8B, Qwen3-8B with and without thinking | 1× A100 80GB |
| Qwen3-8B fine-tuned with LoRA (stages 2 and 3), and its base model | 1× H100 NVL |

Built with Python 3.11 and uv; httpx, BeautifulSoup and markdownify for the SEC data;
pydantic to validate replies; vLLM 0.32.0 to serve the open models; PEFT, transformers
and PyTorch for the LoRA training; llm-compressor for AWQ; GPUs rented on Vast.ai; and
pytest, ruff and GitHub Actions. Every step in detail: [docs/method.md](docs/method.md).

## Run it

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/). The tests run on saved SEC
responses and never touch the network.

```sh
uv sync
uv run pytest

# Stage 1 data: releases, links to the 10-Q/10-K, the XBRL answer key
cp .env.example .env    # set SEC_USER_AGENT="Your Name you@example.com"
uv run python -m secbench.releases AAPL CAT HD MSFT NFLX NKE NVDA ORCL WMT XOM \
    --since 2025-04-01 --until 2026-10-10
uv run python -m secbench.link
uv run python -m secbench.answers
uv run python -m secbench.grade --check-inputs   # every answer is in the model input

# One run per model and prompt, graded when it finishes; then the table and chart
uv run python -m secbench.extract --env-file .env.gpt-6-luna --prompt extract_v2
uv run python -m secbench.compare --gpu-hourly 1
uv run python scripts/plot_results.py
```

Each model gets a settings file. [docs/reproduce.md](docs/reproduce.md) has examples for
API models and for open models served with vLLM, the commands for stage 2 (training and
the test sets) and stage 3 (serving), and why a fresh clone won't regenerate the
reported test results exactly.

## Results in more detail

The full tables, charts, failure modes and limitations are in [RESULTS.md](RESULTS.md).

### Stage 1: nine models on 60 releases from 10 companies (293 figures)

- Claude Haiku 5.5 and GPT-6 Luna cost $1.61 and $1.11 per 1,000 releases, against
  $21.40 to $63.38 for the three models that got every figure right.
- Same price per token doesn't mean same cost per release. Claude Haiku 5.5 and GPT-6
  Luna have the same token prices, yet Haiku costs 45% more per release, because
  Claude's tokenizer counts 48% more input tokens for an average release.
- On prompt v1, 80% of the open models' errors were unit slips. Prompt v2 cut their
  errors by 65% and their unit slips by 90%; Llama-3.1-8B went from 44.4% to 85.0%.
- The best off-the-shelf open model, gpt-oss-20b, scored 94.2% on prompt v2 at $0.35
  per 1,000 releases on one A100 (at $1 per GPU-hour).
- Every miss by the two cheap commercial models on prompt v1 is the same line:
  Oracle's net income, where the income statement shows two bottom lines.

### Stage 2: Qwen3-8B fine-tuned with LoRA, on two held-out test sets

The company test is 148 releases from 37 companies never trained on. The time test is
346 later releases from the training companies.

| Model | Runs on | Company test (662 figures) | Time test (1,740 figures) | Cost / 1,000 releases, time test |
| --- | --- | --- | --- | --- |
| Fine-tuned (step-00025) | 1× H100 NVL | 657 (99.2%) | 1,699 (97.6%) | $0.59 |
| Qwen3-8B base | 1× H100 NVL | 590 (89.1%) | 1,516 (87.1%) | $0.55 |
| GPT-6.1 Sol | OpenAI API | 662 (100.0%) | 1,733 (99.6%) | $24.11 |
| Claude Haiku 5.5 | Anthropic API | 662 (100.0%) | 1,730 (99.4%) | $1.86 |
| GPT-6 Luna | OpenAI API | 654 (98.8%) | 1,731 (99.5%) | $1.24 |

- The primary result, fixed before any test call: +10.1 points over the base model on
  the company test (95% interval +5.1 to +15.6).
- On the company test it made 5 errors where GPT-6.1 Sol and Claude Haiku 5.5 made
  none (−0.76 points, interval −1.95 to 0.00), and it is level with GPT-6 Luna (+0.45,
  interval −1.41 to +2.67).
- On the time test it trails all three commercial models, by 1.78 to 1.95 points. 29
  of its 41 misses there are net income read from a line for common shareholders,
  after preferred dividends or participating securities.

### Stage 3: the fine-tuned model served four ways on one H100

- FP8 weights served fastest at every load: 6,143 releases per hour at 32 requests in
  flight, 1.37 times the adapter's, with 2 fewer validation figures right (285 of 293).
- Merging the adapter into the weights cost no accuracy and added 10% throughput.
- 4-bit AWQ cut the weights from 15.3 to 5.8 GiB but was no faster under load: with
  prompts of about 13,000 tokens, most of the GPU's work is reading the prompt.
- At the $3.429 per GPU-hour paid, FP8 costs $0.56 per 1,000 releases while the GPU is
  kept busy; setup and idle time aren't counted.

## Data and license

- The releases and answers come from SEC EDGAR: 8-K earnings releases and the XBRL
  facts of the matching 10-Q or 10-K. Downloads send a User-Agent with a name and
  email, stay under 10 requests per second and are cached, so no URL is fetched twice.
  SEC data can be amended, so a fresh download may differ slightly.
- Code: MIT ([LICENSE](LICENSE)).
- [Dataset](https://huggingface.co/datasets/Jinnn2001/sec-earnings-bench): the
  annotations (links, answer key, training labels, predictions and verdicts) are CC BY
  4.0; the release texts are the companies' press releases as filed with the SEC.
- [Fine-tuned model](https://huggingface.co/Jinnn2001/qwen3-8b-sec-earnings-lora):
  Apache-2.0, like Qwen3-8B.

## Author

Nathan Sankaran · [swaminathansankaran.com](https://www.swaminathansankaran.com) ·
[GitHub](https://github.com/jinnn11)
