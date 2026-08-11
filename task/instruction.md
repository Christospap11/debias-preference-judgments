`/app/data` is the pairwise-preference archive behind a shipping decision. Three candidate
chat models were each put head to head against the same fixed reference model, `anchor-v2`,
on prompts from six prompt categories; a judge saw both responses and picked a winner or
called a tie. One of the three candidates will be shipped.

- `judgments.csv.gz` — one row per judgment, with its `prompt_id` and `prompt_category`, the
  `candidate_model` that was put against `anchor-v2`, the `judge_id` and the date.
  `comparison_id` identifies the pair of responses that was judged, so the responses and their
  lengths are fixed within a `comparison_id` and a comparison appearing on several rows was
  scored several times on the same pair. `shown_first` says which of the two responses the
  judge was shown first; it was assigned at random, independently of the prompt, of the
  responses and of the verdict, but the randomisation probability was not the same in every
  batch. `verdict` is `candidate`, `reference` or `tie`. `candidate_tokens` and
  `reference_tokens` are the two response lengths. `wave` is `main` for the bulk of the
  programme and `crosscheck` for a standing quality check that ran alongside it.
- `judges.csv` — the four judges. Three are human annotator cohorts, hired at different times
  but trained and calibrated against one shared annotation rubric. The fourth is an LLM judge
  that was brought in to carry volume and was never calibrated against them.
- `prompts.csv`, `models.csv` — the prompt register and the model register.
- `traffic_mix.csv` — the share of live production traffic that falls in each prompt category.

Report, in `/app/winrate_report.json`:

- `win_rate` — for each candidate, the share of production traffic on which its response would
  be preferred to `anchor-v2`'s by an unbiased judge: one scoring on the human cohorts' scale,
  with no preference for the side a response is shown on. A tie counts as half a win, so a
  candidate that drew every comparison scores $0.5$. Prompts are drawn from the category mix
  in `traffic_mix.csv`; the archive was not collected on that mix.
- `best_candidate` — the candidate with the largest `win_rate`.

Normative schema for `/app/winrate_report.json` (the numbers below are placeholders, not the
answer):

```json
{
  "win_rate": {
    "aster-7b": 0.0,
    "bramble-13b": 0.0,
    "cedar-9b": 0.0
  },
  "best_candidate": "aster-7b"
}
```

`win_rate` carries one JSON number in $[0, 1]$ for each of the three candidate `model_id`
values in `models.csv`; `best_candidate` is one of those three strings.

Each `win_rate` must be within $0.020$ of its true value in absolute terms — that is,
$|\hat{w} - w| \le 0.020$ — and `best_candidate` must match exactly.
