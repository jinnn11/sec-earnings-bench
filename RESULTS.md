# Results

Every number here is from the reports the code writes in [results/](results/):
[comparison.md](results/comparison.md) for stage 1,
[test_results.md](results/test_results.md) for stage 2 and
[serving_results.md](results/serving_results.md) for stage 3. How each stage was run
is in [docs/method.md](docs/method.md), and the commands are in
[docs/reproduce.md](docs/reproduce.md). To look at any single release, figure or
verdict, use the
[results explorer](https://huggingface.co/spaces/Jinnn2001/sec-earnings-explorer).

- [Stage 1: nine models on 60 releases](#stage-1-nine-models-on-60-releases)
- [Stage 2: fine-tuning Qwen3-8B](#stage-2-fine-tuning-qwen3-8b)
- [Stage 3: serving the fine-tuned model](#stage-3-serving-the-fine-tuned-model)
- [Limitations](#limitations)
- [Possible extensions](#possible-extensions)

## Stage 1: nine models on 60 releases

60 earnings releases from 10 companies, 293 graded figures per model.

| Model | Runs on | Prompt | Accuracy | Unit slips | Cost / 1,000 releases | Typical time per call |
| --- | --- | --- | --- | --- | --- | --- |
| Claude Opus 5.5 | Anthropic API | v1 | 293/293 (100.0%) | 0 | $63.38 | 3.29 s |
| Claude Sonnet 5.5 | Anthropic API | v1 | 293/293 (100.0%) | 0 | $33.95 | 1.39 s |
| GPT-6.1 Sol | OpenAI API | v1 | 293/293 (100.0%) | 0 | $21.40 | 1.81 s |
| Claude Haiku 5.5 | Anthropic API | v1 | 292/293 (99.7%) | 0 | $1.61 | 1.23 s |
| Claude Haiku 5.5 | Anthropic API | v2 | 290/293 (99.0%) | 2 | $1.65 | 1.36 s |
| GPT-6 Luna | OpenAI API | v1 | 291/293 (99.3%) | 0 | $1.11 | 2.60 s |
| GPT-6 Luna | OpenAI API | v2 | 290/293 (99.0%) | 0 | $1.12 | 2.38 s |
| gpt-oss-20b | 1× A100 80GB | v1 | 277/293 (94.5%) | 5 | $0.40 | 18.91 s |
| gpt-oss-20b | 1× A100 80GB | v2 | 276/293 (94.2%) | 0 | $0.35 | 19.25 s |
| Qwen3-8B (thinking) | 1× A100 80GB | v1 | 205/293 (70.0%) | 73 | $1.86 | 78.62 s |
| Qwen3-8B (thinking) | 1× A100 80GB | v2 | 264/293 (90.1%) | 3 | $1.42 | 63.21 s |
| Qwen3-8B (no thinking) | 1× A100 80GB | v1 | 199/293 (67.9%) | 81 | $0.41 | 22.24 s |
| Qwen3-8B (no thinking) | 1× A100 80GB | v2 | 260/293 (88.7%) | 14 | $0.38 | 21.39 s |
| Gemma-3-12B | 1× A100 80GB | v1 | 210/293 (71.7%) | 59 | $0.53 | 27.66 s |
| Gemma-3-12B | 1× A100 80GB | v2 | 259/293 (88.4%) | 13 | $0.51 | 26.81 s |
| Llama-3.1-8B | 1× A100 80GB | v1 | 130/293 (44.4%) | 137 | $0.31 | 16.20 s |
| Llama-3.1-8B | 1× A100 80GB | v2 | 249/293 (85.0%) | 4 | $0.31 | 18.08 s |

- **Accuracy:** correct figures out of the 293 with an answer in XBRL (revenue, net
  income and diluted EPS, for the quarter and the fiscal year to date).
- **Unit slips:** wrong figures that match the answer once multiplied or divided by a
  power of ten.
- **Cost:** API runs at list token prices. GPU runs at **$1.00 per GPU-hour** times the
  run's wall-clock time, so they compare with each other; the runs actually paid
  $0.167 per GPU-hour (v1) and $0.056 (v2). Open models are served by vLLM.
- **Time per call:** median latency, with 4 calls at a time on the APIs and 16 sharing
  the GPU.
- **Settings:** API models at medium effort. Gemma, Llama and Qwen3 without thinking
  ran at temperature 0; Qwen3 with thinking and gpt-oss-20b at their default sampling.
- Every verdict for every run is in [results/comparison.md](results/comparison.md).

![Accuracy against cost per 1,000 releases, log scale; arrows show each open model's move from prompt v1 to v2](results/accuracy_vs_cost.png)

### Findings

- **Cheap API models nearly match the best.** On prompt v1, Claude Haiku 5.5 missed 1
  figure and GPT-6 Luna 2, at $1.61 and $1.11 per 1,000 releases. The perfect models
  cost $21.40 (GPT-6.1 Sol) to $63.38 (Claude Opus 5.5).
- **Same price per token, different cost per release.** Claude Haiku 5.5 and GPT-6 Luna
  have the same token prices ($0.1 in, $0.5 out per million), yet Haiku costs 45% more
  per release. The gap is input tokens. Claude's tokenizer counts an average release as
  15,296 input tokens against GPT's 10,323, 48% more. Claude Sonnet 5.5 and GPT-6.1 Sol
  (both $2 and $10) differ by 59% per release, and so do their input tokens (16,386
  against 10,323, Sonnet's including 4 retried replies). Compare models on cost per
  document, not price per token.
- **80% of open-model errors were unit slips.** On prompt v1, 355 of the 444 errors
  across the five open-model set-ups were figures off by a power of ten, usually a
  table's "in millions" applied wrongly. The models found the right line and got the
  conversion wrong. Llama-3.1-8B alone had 137.
- **Prompt v2 cut open-model errors 65% and unit slips 90%.** Only the output format
  changed: revenue and net income come back as printed with their unit
  (`{"value": ..., "unit": "millions"}`) and code does the arithmetic. Errors fell from
  444 to 157 and unit slips from 355 to 34. It did not help the API models, which made
  no unit slips on v1: Haiku went from 292 to 290 correct (2 unit slips on v2) and
  GPT-6 Luna from 291 to 290.
- **Thinking on Qwen3-8B: +4 figures for 3.7x the GPU time.** On prompt v2, Qwen3-8B
  got 264 figures right with thinking and 260 without, at $1.42 against $0.38 per
  1,000 releases.
- **The Oracle net income trap.** Oracle's recent income statements show two bottom
  lines, "Net income" and "Net income available to common shareholders" (after
  preferred dividends). XBRL's `NetIncomeLoss` is the first. The prompt asks for net
  income attributable to the company and says nothing about preferred dividends.
  Every v1 miss by the cheap API models is this line (Haiku 1, GPT-6 Luna 2); the
  larger models got it right. On v2, Haiku's and Luna's misses are the same line again,
  apart from Haiku's 2 Netflix unit slips. A prompt fix is queued as its own version.

## Stage 2: fine-tuning Qwen3-8B

Can a small open model, fine-tuned on releases labelled automatically from XBRL,
match the API models on releases it never saw? Qwen3-8B was the best 8B model on prompt
v2 in stage 1: 260/293 (88.7%) without thinking, as used here (264/293 with thinking,
for 3.7x the GPU time). Every test result here is from
[results/test_results.md](results/test_results.md), which also holds the checks, the
per-field tables, every miss by the fine-tuned model and the deviations from the
protocol.

step-00025 is the fine-tuned model: the checkpoint saved after 25 of 125 training
steps, chosen on validation. How it was trained and tested, and the protocol fixed
before any test call, are in
[docs/method.md](docs/method.md#stage-2-fine-tuning-qwen3-8b).

### Test results

| Model | Runs on | Company test (662 figures) | Time test (1,740 figures) | Cost / 1,000 releases, company / time test |
| --- | --- | --- | --- | --- |
| step-00025 (Qwen3-8B + LoRA) | 1× H100 NVL | 657 (99.2%) [98.0, 100.0] | 1,699 (97.6%) [96.6, 98.6] | $2.66 (about $0.56 without the freeze) / $0.59 |
| Qwen3-8B base | 1× H100 NVL | 590 (89.1%) [83.6, 94.2] | 1,516 (87.1%) [84.7, 89.5] | $0.54 / $0.55 |
| GPT-6.1 Sol | OpenAI API | 662 (100.0%) [100.0, 100.0] | 1,733 (99.6%) [99.1, 99.9] | $23.78 / $24.11 |
| Claude Haiku 5.5 | Anthropic API | 662 (100.0%) [100.0, 100.0] | 1,730 (99.4%) [98.9, 99.8] | $1.85 / $1.86 |
| GPT-6 Luna | OpenAI API | 654 (98.8%) [96.8, 100.0] | 1,731 (99.5%) [99.0, 99.9] | $1.23 / $1.24 |

- **Accuracy:** correct figures, with 95% intervals from a bootstrap over companies.
  The time test's 317 releases with graded figures come from 315 companies, so there
  the bootstrap is in effect over releases.
- **Cost:** GPU runs at the price billed ($2.538 per hour for the company test's
  session, $2.589 for the time test's) times the run's wall-clock time; API runs at list
  token prices.

![Accuracy against cost per 1,000 releases on both test sets, with 95% intervals; the company test's fine-tuned point is joined to its cost without the instance freeze](results/test_accuracy_vs_cost.png)

- **Primary result: +10.1 points over the base model on the company test** (+10.12, 95%
  interval +5.08 to +15.58): 73 figures differ, 70 fixed by training and 3 broken,
  from 16 companies.
- **On the time test, step-00025 trails all three API models**, by 1.78 to 1.95 points,
  with 95% intervals that exclude 0. Without the releases whose filing reports
  preferred dividends it still trails them, by 0.79 to 0.85 points.
- **On the company test it made 5 errors where GPT-6.1 Sol and Claude Haiku 5.5 made
  none** (−0.76 points, interval −1.95 to 0.00), and it is level with GPT-6 Luna
  (+0.45, interval −1.41 to +2.67).
- **Its case is cost, not accuracy.** It is about 10 points better than its base model
  and costs $0.59 per 1,000 releases on the time test, against $1.24 for GPT-6 Luna,
  $1.86 for Claude Haiku 5.5 and $24.11 for GPT-6.1 Sol. On the company test its
  wall-time cost at the price billed is $2.66 ($2.91 at the price the run recorded, the
  protocol's letter), because the GPU instance froze for 441 s during the run; without
  the freeze it is about $0.56. It doesn't beat the API models on accuracy.

### Failure modes (descriptive, not pre-registered)

- **The common shareholders' line.** 29 of step-00025's 41 time-test misses, from 16
  companies, are net income read from a line naming common shareholders, stockholders,
  shares or stock: income after preferred dividends or participating securities, where
  the answer key's `NetIncomeLoss` comes before them. 20 are in releases whose filing
  reports preferred dividends, and 9 are not: HPE, KDP and LHX print preferred-stock
  lines the XBRL check missed, and DOC and TDG report income after participating
  securities. So the preferred-dividend sensitivity understates this failure. The
  group includes 11 of the 14 time-test figures training broke (the base model had
  them right). On the company test it is 3 of the 5 misses, all Boeing's.
- **The quarter copied into year to date.** In second- or third-quarter releases whose
  income statement has quarter columns only, with the year to date printed elsewhere,
  step-00025 repeated the quarter: Weyerhaeuser twice on the company test (its year
  to date is in an Adjusted EBITDA reconciliation) and Twilio once on the time test
  (its cash flow statement).

## Stage 3: serving the fine-tuned model

How fast and how cheaply can step-00025 be served, and what do merging and quantizing
it cost in accuracy? Every number here is from
[results/serving_results.md](results/serving_results.md), which also has every load
level, the memory figures and the session's overhead.
How the four variants were built and measured is in
[docs/method.md](docs/method.md#stage-3-serving-the-fine-tuned-model).

| Variant | Weights | Validation (293 figures) | Time test (1,740 figures) | Latency, 1 request | Best throughput (32 in flight) | p95 latency there | Cost / 1,000 releases |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adapter (bf16 + LoRA) | 15.4 GiB | 287 (98.0%) | 1,700 (97.7%) | 1.73 s | 4,491 / h | 41.1 s | $0.76 ($0.22) |
| merged (bf16) | 15.3 GiB | 287 (98.0%) | 1,698 (97.6%) | 1.43 s | 4,945 / h | 37.1 s | $0.69 ($0.20) |
| fp8 | 9.1 GiB | 285 (97.3%) | 1,698 (97.6%) | 1.04 s | 6,143 / h | 28.4 s | $0.56 ($0.16) |
| int4-awq | 5.8 GiB | 280 (95.6%) | 1,699 (97.6%) | 1.27 s | 4,938 / h | 36.4 s | $0.69 ($0.20) |

- **Weights:** the GPU memory they take, from vLLM's start-up log.
- **Latency, 1 request:** median end-to-end latency with one request in flight.
- **Best throughput:** releases per hour at the level with the most, which is 32 in
  flight for every variant; 64 is no faster and nearly doubles the latency.
- **Cost:** the GPU's price for the makespan at that level, per 1,000 releases, at the
  $3.429 per hour paid ($1 per hour in brackets). It leaves out setup, model building
  and idle time.

![Releases per hour against p95 latency for the four variants, from 1 to 64 requests in flight](results/serving_throughput_latency.png)

- **FP8 serves fastest at every load.** At 32 in flight it reads 6,143 releases per
  hour, 1.37 times the adapter's and 1.24 times the merged model's, and one request
  takes 1.04 s against the adapter's 1.73 s. It got 2 fewer validation figures right
  than the adapter, both ExxonMobil's revenue line, and is within 2 figures of it on
  the time test.
- **Merging costs no accuracy and adds 10% throughput.** The merged model's validation
  predictions equal the adapter's in all 360 figures. On the time test 99.5% of its
  figures are the adapter's, about as close as the adapter is to stage 2's run of the
  same checkpoint (99.7%). It serves 10% more releases per hour at 32 in flight and 21%
  more with one request.
- **4-bit weights help a single request, not throughput.** int4-awq's weights take 5.8
  GiB of GPU memory against the merged model's 15.3, which leaves 14% more KV cache,
  and one request is 11% faster. Under load it is no faster (4,938 against 4,945
  releases per hour): with prompts of about 13,000 tokens, most of the GPU's work is
  reading the prompt, which runs in 16-bit arithmetic whatever the weights' size. It
  got 7 fewer validation figures right than the adapter, 6 of them ExxonMobil's revenue
  line (which also changed between stage 2's checkpoints), and it is level on the time
  test (10 figures broken, 9 fixed).
- **Cheaper than the API models when the GPU is kept busy.** FP8 at 32 in flight costs
  $0.56 per 1,000 releases at the price paid, against $1.24 for GPT-6 Luna, $1.86 for
  Claude Haiku 5.5 and $24.11 for GPT-6.1 Sol on the time test. Stage 2's accuracy gap
  remains: 97.6% against their 99.4% to 99.6%.
- **Every request succeeded:** all 3,808 load-test requests and every accuracy call.
  fp8 and int4-awq each returned one reply that failed the format check twice (a unit
  of "dollars", on FirstEnergy's second-quarter 2026 release); that release has no
  answer key, so accuracy is unaffected.
- **The session** ran 2 h 8 min ($7.30): 9 minutes to install and download, 34 minutes
  to build the int4-awq model, 34 s to merge, and 64 to 172 s per server start.

## Limitations

Stage 1's benchmark:

- **Small sample:** 293 graded figures from 10 companies.
- **No held-out set:** prompt v2 was designed on these same releases (stage 2's test
  sets are held out).

Stage 2:

- **No Q3 2026 releases in the time test:** its cutoff was set on 2026-11-07, before all
  of their 10-Qs, which give the answer key, were filed (the last are due in
  mid-November). The protocol had said the cutoff would be set when they were added:
  a deviation.
- **Answer-key gaps:** 124 of the 1,916 figures the time test's releases should report
  (6.5%) have no XBRL answer, including every figure of 11 of its 23 utilities; the
  company test is missing 28 of 728 (3.8%).
- **One non-earnings release in the company test:** Crown Castle's divestiture and
  outlook announcement; none of its answers is printed, so it adds no graded figure.
- **37 of the 40 companies drawn:** AEP, FDXF and VYLR have no linked release.
- **One untuned training run,** whose chosen checkpoint is the first one saved.
- **Survivorship:** the universe is the index's current members only.
- **Abstention isn't scored:** neither Qwen3-8B model ever answered null, while the API
  models left 31-50% of the not_in_input figures empty: XBRL answers the grader can't
  find printed, which a release sometimes reports in another form. Accuracy leaves
  those figures out, and no training label was null.

Stage 3:

- **One session on one GPU:** one run per variant and level, on one rented virtual
  machine; no repeat runs measure how much throughput varies.
- **One workload:** the same 128 time-test prompts at every level, in a closed loop.
  Other prompt lengths or arrival patterns would give other numbers.
- **A small comparison set:** the variants are compared on validation's 293 figures,
  which also chose the checkpoint. 6 of int4-awq's 7 extra misses there are one
  company's revenue line, and the larger time test shows no difference.
- **Defaults only:** vLLM's defaults apart from the context and prefix caching, with
  no tuning (batch limits, chunked prefill, an FP8 KV cache), and one AWQ calibration.

Every stage:

- **Fourth-quarter EPS isn't graded:** XBRL has no fourth-quarter value, and EPS can't
  be derived by subtraction.
- **Sampling:** runs without temperature 0 vary from run to run, and there is one run
  per model and split (the API models' sampling isn't fixed); no repeat runs measure
  that variation.
- **GPU cost:** counts only each run's wall-clock time, not model loading, setup or idle
  time.

## Possible extensions

Not started.

- **A second time test** on the Q3 2026 releases, frozen and planned before any call
  on it.
- **Repeat runs** of Qwen3-8B with thinking and gpt-oss-20b, to measure how much
  scores vary between runs.
- **A rule-based table reader** as a baseline without an LLM.
- **A fix for the common shareholders' line** (the training-label rule, or the prompt
  naming the line), judged on validation only. A new model would need new test data.
