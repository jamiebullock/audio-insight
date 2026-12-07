# discovery-log

Daily log of newly created GitHub repositories that match the audio-insight discovery seeds (`collector/rules/taxonomy.yaml` on `main`). Written by the `Daily discovery log` workflow; never edited by hand.

- `YYYY/MM/YYYY-MM-DD.jsonl.gz`: one JSON object per repository found by searching for repos created in the two UTC days before the run date. Fields: `id`, `node_id`, `full_name`, `created_at`, `description`, `topics`, `language`, `stars`, `size`, `seeds` (matching seed ids), `seen_at`.
- `YYYY/MM/YYYY-MM-DD.meta.json`: the run's window, rules version, seed ids, request count, and any incomplete or truncated searches.

Each repository is normally seen on two consecutive days. The log exists so that repositories deleted later, including within days of creation, can still be counted.
