# From Conversation to Record: An Agentic LLM Approach Benchmarked Against NLI

Bachelor thesis project (Vrije Universiteit Amsterdam, in collaboration with the
**Care2Report** program). It proposes and evaluates a **validation layer** that
flags potential **omissions** and **incorrect statements** in AI-generated
clinical SOAP notes *before* a clinician approves them for the EHR.

Two detectors are compared on the **PriMock57** dataset of annotated GP
consultations:

1. **Agentic LLM workflow** - a LangGraph pipeline of four nodes
   (Executor -> Evaluator -> Reflector -> Critical Finder).
2. **NLI baseline** - sentence-level entailment checking with
   `PubMedBERT-MNLI-MedNLI`, run in both a forward (incorrectness/hallucination)
   and an inverse (omission) pass.

Both detectors consume the **same extracted fact list** so that any performance
difference is attributable to method architecture, not to different inputs.

> **Headline results** (see thesis Tables 2-3): the agent detects omissions
> significantly better than NLI (McNemar, one-directional disagreement) and its
> incorrect-statement flags are ~2x more precise (Fisher's exact test).

---

## Pipeline overview

```
   PriMock57 transcripts
            |
            v
   +-------------------------------------------------+
   | 1. FACT EXTRACTION  (shared, LLM)               |
   |    fact_extraction/clinical_fact_extraction.py  |
   |    -> results_indiviudal_facts_v2/*.txt         |
   +-------------------------------------------------+
            |
            |  identical fact list (fed to both detectors)
            +---------------------------+
            v                           v
   +------------------------+   +----------------------------+
   | 2a. AGENTIC METHOD     |   | 2b. NLI BASELINE           |
   | agentic_ai/            |   | nli/nli_method_v2.py       |
   |  agentic_ai_method     |   |  PubMedBERT-MNLI-MedNLI    |
   |  (LangGraph, 4 nodes)  |   |  forward + inverse passes  |
   +------------------------+   +----------------------------+
            |                           |
            v                           v
       agentic/*.json            nli/*_omissions.json
                                 nli/*_incorrect.json
            |                           |
            +---------------------------+
            v
   +-------------------------------------------------------+
   | 3. SCORING vs GOLD  (local-only, not in repo)         |
   |    pooled gold (gold_annotations/) - 3-level recall   |
   |    - precision - McNemar - Fisher - verified-genuine  |
   +-------------------------------------------------------+
```

`NOTESET` in `fact_extraction/clinical_fact_extraction.py` selects which note set
the run targets: `"model_8"`, `"model_5"` (PriMock57 / Moramarco et al. notes), or
`"c2r"` (Care2Report-generated notes).

---

## Repository layout

| Path | What it is |
|------|------------|
| `fact_extraction/` | **Shared** atomic-fact extraction from transcripts (LLM). Outputs `results_indiviudal_facts_v2/`. `noise_filter.py` + `noise_phrases.txt` strip small talk. |
| `agentic_ai/agentic_ai_method.py` | The LangGraph agent (Executor / Evaluator / Reflector / Critical Finder). `clinical_abbreviations_gp.txt` is the shorthand list. |
| `nli/nli_method_v2.py` | The 5-block NLI detector. `gp_shorthand.py` expands SOAP shorthand (`3/7` -> `3 days`). |
| `gold_annotations/` | Raw 5-evaluator labels (`gold_labels_model_*.csv`), pooling script (`pooled_gold_labels.py`, >=2-evaluator support, `all-MiniLM-L6-v2`), and pooled output. |
| `ai_reports/primock/` | PriMock57 model notes (`model_8/`, `model_5/`) + `export_model_notes.py`. |
| `ai_reports/c2r/` | Care2Report notes (`raw/`, `cleaned/`) + `generate_notes.py` (van Zandvoort prompting). |
| `analysis/` | Scoring + figures (3-level recall, precision, significance tests, plots). Kept **local to the author**, not published in this repo. |
| `c2r_results/`, `primock57_results/` | Detector outputs (`agentic/`, `nli/`). |
| `primock57/` | The upstream [PriMock57 dataset](https://github.com/babylonhealth/primock57) (a nested clone). Joined transcripts live in `primock57/output/joined_transcripts/`. |

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # if a trained pipeline is needed

# 3. Configure secrets: create a `.env` file in the repo root with:
#      NEBULA_API_KEY=your-nebula-key
#      ANTHROPIC_API_KEY=your-anthropic-key   (only for C2R note generation)
#    `.env` is gitignored and must never be committed.
```

The LLM calls use the **VU "Nebula"** OpenAI-compatible gateway
(`https://nebula.cs.vu.nl/api/`, model `FAST.gpt-oss:120b`), which requires a VU
`NEBULA_API_KEY`. Access was granted for this project on 2 June 2026; off-campus
use may require the VU VPN.

---

## Running the pipeline

Run from the repository root. Set `NOTESET` in
`fact_extraction/clinical_fact_extraction.py` before each run.

```bash
# 1. Extract facts (once per note set; cached to results_indiviudal_facts_v2/)
python -m fact_extraction.clinical_fact_extraction

# 2a. Agentic detector
python agentic_ai/agentic_ai_method.py

# 2b. NLI detector
python nli/nli_method_v2.py

# 3. Pool the gold annotations
python gold_annotations/pooled_gold_labels.py

# 4. Score detectors vs gold (3-level recall, precision, McNemar / Fisher,
#    verified-genuine rate) and generate the thesis figures.
#    The scoring + plotting scripts are kept local to the author and are not
#    part of this public repository.
```

Detector outputs are written to `c2r_results/{agentic,nli}/` and
`primock57_results/{agentic,nli}/model_{8,5}/`, matching the folders in this repo.

---

## Data & licensing

- **PriMock57** is (c) Babylon Health, released under its own licence - see the
  nested `primock57/` repo. It is mock (not real-patient) data.
- AI-generated notes for consultations exist for 1-55; transcripts 56-57 are
  reserved as two-shot prompt examples.

## Citation

If you use this work, please cite the thesis and the PriMock57, PubMedBERT-MNLI-MedNLI
(Deka et al., 2023), SummaC, and FactCC papers referenced in the report.
