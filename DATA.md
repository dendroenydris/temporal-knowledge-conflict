# Data

## Download

`bash scripts/build_data.sh` downloads the two files of the
[dataset](https://huggingface.co/datasets/wepolyu/temporal-knowledge-conflict) to `data/final` and builds every study
input from them offline.

| File | Columns |
| --- | --- |
| `facts.jsonl` | One row per history. `fact_id`, subject and Wikidata property identifiers and labels, `domain`, observed `states` and change years, Wikidata `support` (tenure statements and applicable, incumbent and uncertain holders by year), aliases, holder metadata and provenance. |
| `subjects.csv` | `subject_id` and `median_daily_views_2022` (English Wikipedia, blank when unavailable). |

The 1,088 reserved subject IDs are tracked in `configs/data/reserved-subjects.txt`.

## Thesis audit records

The audit conclusions are tracked in `configs/data/labels/`. The answer-class reanalysis reads them directly.
`answers/label_sample` draws the annotation sheet from study rows. To restrict the reanalysis of unsupported names
to conclusions that match an exported draw, set `study.inputs.label_sample` to its `unresolved-sample.jsonl`.

## Sources

- Structured facts and names come from [Wikidata (CC0 1.0)](https://www.wikidata.org/wiki/Wikidata:Copyright).
- Pageview measurements come from the [Wikimedia Analytics API (CC0 1.0)](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html).

A live rebuild with `bash scripts/build_data.sh data.source.kind=live` fetches fresh data for the same subject–property pairs and may differ from the thesis snapshot.
At the default request rate, allow several hours for a live rebuild.
