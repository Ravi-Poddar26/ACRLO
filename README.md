# ACRLO — Generic AI-Powered TRL Assessment Engine

An offline-first, evidence-driven Assessment Package built for the **APCTT Hackathon 2026** (Team ACRLO). It reads scientific and engineering PDF reports for a target technology and evaluates every checklist criterion (`met` / `not met` / `insufficient evidence`) with page-level verbatim citations and a defensible Technology Readiness Level (**TRL 1–9**), or safely abstains when evidence is insufficient.

## Architecture & Pipeline

1. **Page-Aware PDF Extraction**: Extracts text per page using `pypdf` (optionally `pypdfium2`), with OCR fallback via `pypdfium2` + `pytesseract` for image-only PDFs. Filters out front matter, table of contents, reference lists, captions, and bare TRL assertions. Every `supporting_span` is a verbatim substring of the cited page.
2. **Abbreviation-Aware Chunking**: Builds overlapping two-sentence windows while preserving original document IDs and 1-based page numbers.
3. **Hybrid Retrieval**: Combines sparse **TF-IDF** (1–2 n-grams) and dense **`all-MiniLM-L6-v2`** embeddings, fused via **Reciprocal Rank Fusion (RRF)** with criterion-aware query expansion.
4. **Target-Aware NLI Verification**: Uses **`deberta-v3-base-zeroshot-v2.0-c`** to score both **entailment** and **contradiction** against cleaned, target- and environment-aware hypotheses. Supports `not met` detection when contradiction is high.
5. **Sequential TRL Ladder Decision**: Enforces ladder continuity across levels 1–9 (preventing unsupported intermediate jumps and blocker violations), with calibrated thresholds (`nli_threshold = 0.70`, `high_level_bonus = 0.04` for TRL 7–9).
6. **Contract & Time-Budget Safety**: Checks `context.remaining_ms()` to avoid timeouts and guarantees a schema-valid JSON response.

## Models

Catalogue models loaded offline from `APCTT_MODEL_STORE` (`HF_HUB_OFFLINE=1`):
- `sentence-transformers/all-MiniLM-L6-v2`
- `MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c`

Configured for **CUDA (`cuda:0`)** with automatic CPU fallback.

## Settings (`submission.json` -> `settings`)

| Setting | Default | Description |
|---|---|---|
| `nli_threshold` | `0.70` | Minimum entailment score to mark a criterion `met` |
| `high_level_bonus` | `0.04` | Additional threshold bump for TRL 7–9 |
| `candidates_per_criterion` | `12` | Top RRF-ranked passages evaluated per criterion |
| `hypothesis_mode` | `target` | Target-aware hypothesis formatting |
| `extractor` | `pypdf` | PDF text extractor (`pypdf` or `pypdfium2`) |
| `ocr_enabled` / `ocr_dpi` | `true` / `200` | Optional OCR fallback for scanned PDFs |

## Project Structure

```text
ACRLO/
├── participant_module/
│   ├── adapter.py               # Core TRL assessment pipeline (v0.2.0)
│   ├── LICENSE                  # MIT License
│   └── THIRD_PARTY_NOTICES.md
├── submission.json              # Model, compute, and threshold config
├── declaration.json             # APCTT package declaration
└── README.md
```

## Licence

MIT. Third-party components are listed in [participant_module/THIRD_PARTY_NOTICES.md](participant_module/THIRD_PARTY_NOTICES.md).
