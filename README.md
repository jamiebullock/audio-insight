# audio-insight

A static site that measures open-source audio and music software on GitHub: how many new projects appear each month in each category (DAWs, audio editors, compressors, EQs and others), how much traction they get, and how long they stay active.

Work in progress. The site will be published at https://jamiebullock.github.io/audio-insight/.

## Layout

- `collector/`: Python package that discovers, enriches and classifies repositories through the GitHub API.
- `collector/rules/taxonomy.yaml`: discovery seeds and classification rules (versioned).
- `site/`: Vite + TypeScript front end.
- `discovery-log` branch: a daily log of newly created repositories matching the discovery seeds, kept so that later deletions can be measured.

## Development

```sh
cd collector
uv sync
uv run pytest

cd ../site
npm ci
npm run build
```

Running the collector needs a GitHub token in `GH_TOKEN`, e.g. `GH_TOKEN="$(gh auth token)" uv run collector daylog --out /tmp/log`.

## Licence

zlib. See `LICENSE`.
