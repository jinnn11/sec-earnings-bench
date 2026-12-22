# Method

How the benchmark and each stage were built. The results are in
[RESULTS.md](../RESULTS.md), and the commands to run each stage in
[reproduce.md](reproduce.md).

## Stage 1: the benchmark

**Data.** 8-K filings that report Item 2.02 (results of operations) from 10 large US
non-financial companies: AAPL, CAT, HD, MSFT, NFLX, NKE, NVDA, ORCL, WMT and XOM,
downloaded from SEC EDGAR and cached. The press release (EX-99.1) is converted from
HTML to Markdown with its tables intact. If it has no income statement, the exhibit
that does is appended; filings with no income statement at all (such as an executive
change) are left out. Each release is linked to the first 10-Q or 10-K filed on or after
it whose fiscal period ended at most 100 days before it, giving 60 linked releases.

**Answer key.** XBRL company facts, using only facts reported in the linked filing
(matched by accession number) for its period. The first tag with a value wins:

- revenue: `Revenues`, then `RevenueFromContractWithCustomerExcludingAssessedTax`;
- net income: `NetIncomeLoss`, then `NetIncomeLossAvailableToCommonStockholdersBasic`,
  then `ProfitLoss` only when noncontrolling interest is tagged zero;
- diluted EPS: `EarningsPerShareDiluted`, then `EarningsPerShareBasicAndDiluted`.

A 10-Q gives the quarter and the fiscal year to date, and a 10-K the full year.
Fourth-quarter revenue and net income are derived as the 10-K's full year minus the
third-quarter 10-Q's nine months. A check confirms every answer appears in the text
the model sees.

**Grader.** A figure is correct if it equals the answer after rounding to the precision
printed; EPS must be exact to the cent. A wrong figure gets the first verdict that
explains it:
- missing or sign;
- scale (off by 1,000 or 1,000,000) or zeros (another power of ten);
- wrong_period (another period's figure) or noncontrolling_interest (net income
  including minority interests);
- rounded, adjusted (a non-GAAP figure from the release), wrong_line (another table
  line), or other.

Each check is retried on the figure times a power of ten, and any match that needed
one counts as a unit slip.

**Prompts.** One change per version, so an effect can be credited to it. v1 asks for
raw dollars; v2 changes only the output format. Each released prompt is frozen, and
its SHA-256 is pinned in the tests. A reply that fails validation gets one retry with
its errors; if it is still invalid, its figures count as missing.

**Models.** API: the three Claude 5.5 tiers (Opus, Sonnet, Haiku) and the two OpenAI
models priced the same per token as Sonnet and Haiku (GPT-6.1 Sol, GPT-6 Luna), so each
pair is a same-price comparison. OpenAI's top model, GPT-6 Astra, was left out: Opus and
Sonnet had already scored 100%, so it could at best tie. Open-weight models were picked
by fixed rules: runs on one A100 80GB under vLLM (8-20B parameters), one model per major
open family (OpenAI, Google, Meta, Alibaba), a context window of at least 32k tokens, a
license that allows commercial use and fine-tuning, and a mix of reasoning and
non-reasoning models. That gives gpt-oss-20b, Gemma-3-12B, Llama-3.1-8B and Qwen3-8B;
Qwen3-8B runs with thinking on and off as a controlled comparison.

**Tests.** The tests run on saved SEC responses and never touch the network. Each step
has rows checked by hand against the filings, which the test suite asserts:
`tests/fixtures/links_handchecked.csv` (linking),
`tests/fixtures/answers_handchecked.csv` (answer key) and
`tests/fixtures/grade_handchecked.csv` (grader verdicts).

## Stage 2: fine-tuning Qwen3-8B

- **Companies and splits.** The S&P 500's non-financial companies, split by company
  with a fixed seed before any of the new companies' filings were downloaded: stage
  1's 10 for validation, 40 drawn for the company test, and the rest for training.
- **Training labels.** Each training example's target reply is written by code from
  the XBRL answer key, as the release prints it (the figure and its table's unit),
  never from a model's output. A release with any figure that can't be labelled that
  way is left out, so no label is null. 3,200 training releases were labelled; 2,000
  were drawn from the 3,101 under 32,768 tokens.
- **Training.** LoRA (r 16, alpha 32) on all seven projections of every layer of
  Qwen3-8B, thinking off, loss on the reply only: one pass of 125 steps of 16 examples,
  a checkpoint every 25 steps.
- **Checkpoint choice.** Each checkpoint was scored on stage 1's 60 releases
  (validation). The best was step 25 of 125, the first one saved, after 400 examples.
  Its validation score, 98.0% (287/293), is chosen on validation (the checkpoint was
  picked for that score, so it may overstate; the test sets give the estimate). The
  base model scored 262/293 there.
- **Test sets.** The company test is 148 releases (each company's latest 4) from 37
  companies never trained on. The time test is 346 releases from the training
  companies, filed from 2026-07-01 to 2026-09-30, after the releases trained on; 9 more
  are left out for every model because their prompts exceed 39,936 tokens (the GPU
  model's context minus the reply's allowance).
- **Answer key.** As in stage 1, with additions for the many more companies: net
  income's `NetIncomeLossAvailableToCommonStockholdersBasic` fallback is never used
  when the filing reports nonzero preferred dividends for the period; revenue also
  from `RegulatedAndUnregulatedOperatingRevenue` (utilities) or
  `RevenueFromContractWithCustomerIncludingAssessedTax` when a filing has neither
  earlier revenue tag; diluted EPS from
  `IncomeLossFromContinuingOperationsPerDilutedShare` when the filing reports no
  discontinued operations; a revenue answer dropped when another revenue-like fact for
  the period is at least 5 times larger (a component, not the total); and an EPS
  answer of 1,000 or more dropped (mis-scaled XBRL). A figure is graded only if the
  release prints its answer: in whole millions, millions to one decimal or thousands,
  and EPS to two or three decimals.
- **Models.** step-00025 and the base model on vLLM 0.32.0 on one H100 NVL,
  temperature 0, 16 calls at a time; the API references, GPT-6.1 Sol, Claude Haiku 5.5
  and GPT-6 Luna, with their stage 1 settings (medium effort) on prompt v2.

### Protocol

The analysis was fixed before any test call, in
[results/test_protocol.md](../results/test_protocol.md) (commit cf77acb; a private copy,
uploaded before the first test call, is kept outside the repository), together with
the company test's releases, by sha256. The primary
result is step-00025's accuracy minus the base model's on the company test, with a 95%
bootstrap interval over companies; everything else is descriptive. The time test's
cutoff was set on 2026-11-07, after the company test was scored and before any
time-test call, although the protocol said it would be set when the Q3 2026 releases
were added: a deviation, recorded with three others in
[results/test_results.md](../results/test_results.md).

## Stage 3: serving the fine-tuned model

- **Four variants of step-00025,** served one at a time by vLLM 0.32.0 on one H100 NVL
  (a Vast.ai virtual machine at $3.429 per hour):
  - **adapter:** the bf16 base model with the LoRA adapter applied at run time, as
    stage 2 served it;
  - **merged:** the adapter merged into the weights (in fp32, saved in bf16);
  - **fp8:** the merged model, its weights quantized to FP8 by vLLM as it loads them
    (the KV cache stays bf16);
  - **int4-awq:** the merged model quantized offline with AWQ (llm-compressor 0.15.0):
    4-bit weights in groups of 128, calibrated on 128 training examples (1.38 million
    tokens).
- **Server.** The same flags for every variant: a 40,960-token context and prefix
  caching off, because the same prompts are sent at every level; vLLM's defaults
  otherwise.
- **Load test.** 128 time-test prompts drawn with a fixed seed (12,967 tokens on
  average; the replies average 133), sent at 1, 2, 4, 8, 16, 32 and 64 requests in
  flight, each level after 8 warm-up requests. Each worker sends its next request when
  its last one finishes. Requests are as stage 2 sent them (prompt v2, temperature 0,
  thinking off, at most 1,024 output tokens), streamed to time the first token.
- **Accuracy.** Each variant extracted validation's 60 releases and the time test's
  346, 16 calls at a time, graded as in stage 2. Validation compares the variants. The
  time test was already scored in stage 2, so here it only shows how far each variant
  moves from that run.
