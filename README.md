# Advice Before Understanding

Code for the paper

> **Advice Before Understanding: Where Counsellor-Side Language Models Depart from Professional Practice**
> Philipp Steigerwald, Eric Rudolph, Jens Albrecht
> AAAI Conference on Artificial Intelligence (AAAI 2027), AI for Social Impact (AISI) Track

The repository contains the measurement (segmentation, annotation under three
counselling coding schemes, the crosswalk to Advice / Information /
Understanding, the premature-solutioning index with its professional band, the
generation-validity rule and the pairwise judge) and the code to train and run
the counsellor-side LoRA adapters. It contains no counselling data.

## The measurement

**Matched-next-turn substitution.** Every counsellor turn in a held-out
conversation is a measurement point. The model sees the frozen prefix,
everything before the turn and nothing after it, and writes that turn; the
professional's actual turn is the reference side. Every point restarts from the
professional conversation.

**Spans.** Each reply, the professional's and the model's, is split into spans
with SaT (`sat-12l-sm`), typically a sentence and occasionally a clause.
Shares are computed over the spans as segmented.

**Three coding schemes.**

| Scheme | Labeller | Codes |
|---|---|---|
| Hill Helping Skills System (HSS) | zero-shot LLM, `mistralai/Mistral-Medium-3.5-128B`, temperature 0 | AR, CQ, OQ, RS, RF, CH, IN, SD, IM, IF, DG, O |
| Stiles Verbal Response Modes (VRM) | same labeller | D, E, A, C, Q, K, I, R |
| OnCoCo (nine top-level categories) | released classifier [`th-nuernberg/xlm-roberta-large-online-counseling-oncoco`](https://huggingface.co/th-nuernberg/xlm-roberta-large-online-counseling-oncoco) | see below |

**Crosswalk to AIU** (`src/register_audit/crosswalk.py`).

| Function | HSS | VRM | OnCoCo |
|---|---|---|---|
| Advice | DG | A | Resource Activation, Help & Problem Solving, Creating Motivation |
| Information | IF | E | (none) |
| Understanding | OQ, CQ, RS, RF, IN | Q, R, I | Analysis & Clarification |
| outside the contrast | AR, CH, SD, IM | D, C, K | Formalities (Begin), Formalities (End), Moderation, Agreement on Objectives, Other |

**Premature-solutioning index.** Per scheme, with `s_A` and `s_U` the shares of
codable spans labelled Advice and Understanding,

```
Delta_AU = (s_A - s_U)_model - (s_A - s_U)_human
```

and the index is the mean over the schemes present. HSS and VRM exclude the
uncodable marker `X` and the residual `O` from the denominator; OnCoCo keeps its
full nine-category distribution. A positive value means the model advises more
than the professional did, a negative one that it asks, restates and interprets
more.

**Intervals and band.** Model intervals resample conversations with
replacement (200 resamples, seed 42), model and professional side drawn
together. The professional band splits the professional replies in half at
random along whole conversations (400 splits, seed 42) and takes the central
95 per cent of the index between the halves. Turn buckets (0, 1, 2, 3-4, 5-9)
count the professional turns before the measurement point.

**Validity rule.** A generation is degenerate when it is longer than 800
characters, compresses below a zlib ratio of 0.20 and repeats a 120-character
window. Degenerate points are removed for both sides of that model version; the
professional band stays complete.

## Repository layout

| Path | Contents |
|---|---|
| `src/register_audit/data.py` | conversation schema, public GEMCo loader, hashed splits, measurement points |
| `src/register_audit/generate.py` | next-turn generation, local Hugging Face model with optional LoRA adapter, or an OpenAI-compatible endpoint |
| `src/register_audit/segment.py` | SaT span segmentation |
| `src/register_audit/oncoco.py` | OnCoCo span labels |
| `src/register_audit/annotate.py` | HSS and VRM span labels (prompts as in the supplementary material, Section S2) |
| `src/register_audit/crosswalk.py` | code inventories and the AIU crosswalk |
| `src/register_audit/validity.py` | degenerate-generation rule |
| `src/register_audit/index.py` | index, bootstrap interval, professional band, turn buckets, per-code deviations |
| `src/register_audit/judge.py` | pairwise LLM judge (prompts as in Section S8) and Wilson intervals |
| `src/register_audit/sft_data.py` | professional and synthetic training pools |
| `src/register_audit/train.py`, `vram.py` | LoRA fine-tuning |
| `configs/sft/` | one training config per released adapter |
| `scripts/quickstart_gemco.sh` | end-to-end run on the public GEMCo test split |
| `tests/` | unit tests on label-only toy data |

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/th-nuernberg/advice-before-understanding
cd advice-before-understanding
python -m venv .venv && source .venv/bin/activate
pip install -e .              # measurement, generation with an endpoint
pip install -e ".[train]"     # adds PEFT, TRL, bitsandbytes for local adapters and training
```

The runs behind the paper used Transformers 5.x, TRL 0.29 and PEFT 0.19.
Segmentation and OnCoCo labelling run on a CPU; local generation and training
need a CUDA GPU.

## Quickstart: Delta_AU for your own replies on GEMCo

[GEMCo](https://github.com/th-nuernberg/GEMCo) (CC BY 4.0) is the public German
counselling corpus used as one of the test scopes. Its hashed test split holds
16 conversations with 60 measurement points.

**1. Measurement points.**

```bash
bash scripts/quickstart_gemco.sh
```

clones GEMCo and writes `work/gemco.test.tasks.jsonl`, one row per measurement
point with the frozen prefix (`prefix_chat`) and the professional's turn
(`real_response`).

**2. Generating replies.** Any system can write the replies, as long as the
output keeps `record_id`, `conversation_id`, `target_turn_index` and
`real_response` from the task row and adds `model_response`. With a released
adapter (GPU):

```bash
python -m register_audit.generate work/gemco.test.tasks.jsonl \
    --base-model mistralai/Mistral-Small-24B-Instruct-2501 \
    --adapter th-nuernberg/mistral-small-24b-instruct-2501-online-counselling \
    --model-tag mistral-24b-instruct-ft --output work/responses.jsonl
```

or with a model behind an OpenAI-compatible endpoint:

```bash
python -m register_audit.generate work/gemco.test.tasks.jsonl --backend endpoint \
    --base-url http://localhost:8000/v1 --base-model <served model name> \
    --output work/responses.jsonl
```

`--dry-run` prints the prompts without loading a model.

**3. Segmentation, labels and the index.**

```bash
bash scripts/quickstart_gemco.sh work/responses.jsonl
```

segments both sides, labels them with OnCoCo and prints the index with its
interval, the professional band and the turn buckets. With
`LABELLER_BASE_URL` (and `LABELLER_API_KEY`) pointing to an OpenAI-compatible
endpoint, HSS and VRM are labelled as well and the index averages all three
schemes. The steps can also be run one by one:

```bash
python -m register_audit.segment  work/responses.jsonl --output work/seg.jsonl
python -m register_audit.oncoco   work/seg.jsonl --output work/ann.jsonl
python -m register_audit.annotate work/ann.jsonl --scheme hss --output work/ann.hss.jsonl
python -m register_audit.annotate work/ann.hss.jsonl --scheme vrm --output work/ann.hss.vrm.jsonl
python -m register_audit.index    work/ann.hss.vrm.jsonl --per-code --json work/index.json
```

Labelling the professional side sends GEMCo text to the labelling endpoint.
GEMCo is released under CC BY 4.0; for other material, use only endpoints its
terms permit.

The GEMCo release on GitHub differs slightly from the copy used for the paper
(different pseudonyms in GEMCo-B and a small text-cleaning step applied for the paper), so values on
GEMCo can deviate marginally from the published ones.

## Settings used in the paper

| Step | Setting |
|---|---|
| Generation, local | NF4 4-bit inference, temperature 0.7, top-p 0.95, seed 42, at most 4,096 new tokens, plain `User:` / `Counsellor:` transcript |
| System prompt | `Du bist Berater(in) und führst ein unterstützendes Gespräch.` (German scopes), `You are a counsellor in a supportive conversation.` (English scopes) |
| Generation, endpoint | Mistral-Medium-3.5-128B, temperature 0.7, at most 4,096 new tokens |
| Segmentation | SaT `sat-12l-sm` |
| OnCoCo | released classifier, German role prefix, spans shorter than 3 characters unlabelled |
| HSS, VRM | Mistral-Medium-3.5-128B, temperature 0, batches of 10 spans |
| Judge | Mistral-Medium-3.5-128B, temperature 0, strict JSON schema, both position orders |
| Index | 200 bootstrap resamples, 400 split halves, seed 42 |

## Adapters

The ten LoRA adapters of the paper's model line-up are on Hugging Face:
<https://huggingface.co/collections/th-nuernberg/advice-before-understanding-aaai-2027-6b183172b6ca35393475a372>

Each model card names the base model, the training pool and the
hyperparameters. The training configs in `configs/sft/` map to them as follows:

| Config (`configs/sft/`) | Adapter (`th-nuernberg/`) |
|---|---|
| `mistral-24b-base-ft-professional` | `mistral-small-24b-base-2501-online-counselling` |
| `mistral-24b-instruct-ft-professional` | `mistral-small-24b-instruct-2501-online-counselling` |
| `mistral-nemo-12b-base-ft-professional` | `mistral-nemo-12b-base-2407-online-counselling` |
| `mistral-nemo-12b-instruct-ft-professional` | `mistral-nemo-12b-instruct-2407-online-counselling` |
| `gemma-3-12b-base-ft-professional` | `gemma-3-12b-pt-online-counselling` |
| `gemma-3-12b-instruct-ft-professional` | `gemma-3-12b-it-online-counselling` |
| `gemma-3-4b-base-ft-professional` | `gemma-3-4b-pt-online-counselling` |
| `gemma-3-4b-instruct-ft-professional` | `gemma-3-4b-it-online-counselling` |
| `eurollm-9b-base-ft-professional` | `eurollm-9b-online-counselling` |
| `eurollm-9b-instruct-ft-professional` | `eurollm-9b-instruct-online-counselling` |

The four further configs (`ministral-8b-*` and `*-synthetic`) reproduce the
controls reported in the supplementary material; those adapters are not released.

The adapters were trained on the plain transcript format above, except
Ministral-8B, which was trained under its own chat template.

## Training

```bash
python -m register_audit.sft_data conversations.jsonl --pool professional \
    --languages de en --out-dir data/multilingual_sft/professional_de_en
python -m register_audit.sft_data conversations.jsonl --pool synthetic \
    --max-per-corpus 2540 --out-dir data/multilingual_sft/synth_de_en
python -m register_audit.train --config configs/sft/mistral-24b-instruct-ft-professional.yaml
```

`conversations.jsonl` holds conversation records in the schema of
`register_audit.data` (documented at the top of `src/register_audit/data.py`).
The professional pool combines GEMCo, HOPE, AnnoMI and CounselChat, each in its
original language and in translation; the synthetic pool combines ESConv,
ExTES, PsyDial, SoulChat, MentalChat16K and a Reddit motivational-interviewing
set. None of these corpora is redistributed here, and neither are the
translations: obtain the corpora from their sources under their licences and
convert them to the record schema. The translation scripts are available from
the authors on request. The recipe: LoRA r 64, alpha 128, dropout
0.05 on all attention and MLP projections, cosine schedule with 3 per cent
warm-up, three epochs, effective batch size 8, paged AdamW 32-bit in bfloat16,
gradient checkpointing, no packing, seed 42; learning rate and sequence length
per family as in the configs.

## Judge

```bash
python -m register_audit.judge run --tasks work/gemco.test.tasks.jsonl \
    --a human --b ft=work/responses.jsonl --output work/judge/human__vs__ft.jsonl \
    --base-url http://localhost:8000/v1
python -m register_audit.judge summarise work/judge/*.jsonl
```

## Data not released

The main analyses of the paper run on real-DE, a held-out set of real German
counselling mail donated under consent and held access-restricted on
institutional hardware. real-DE, any model output conditioned on it and any
annotation of it are not released. Every number in the paper that is computed
on real-DE therefore requires access to the restricted reference; the code
above is the code that produced them, and it runs unchanged on any corpus in
the same record schema, including GEMCo.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests run on label-only toy data and need no model download.

## Citation

```bibtex
@inproceedings{steigerwald2027advice,
  title     = {Advice Before Understanding: Where Counsellor-Side Language Models Depart from Professional Practice},
  author    = {Steigerwald, Philipp and Rudolph, Eric and Albrecht, Jens},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {AI for Social Impact Track}
}
```

## Licence

Research use only, no clinical use; see [LICENSE](LICENSE). The code is a
measurement instrument, not a clinical tool. The adapters are additionally
bound by the licences of their base models.

## Funding

Funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – FIP 160 – Project-ID 549142762.
