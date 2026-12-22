# Recommender service

The service turns the benchmark's blend into something a store could call. A nightly job scores every known player, and a small API looks the results up. It has been run on the synthetic fixture only. It has no live users and has not been load tested.

```mermaid
flowchart LR
    A[Interactions before the cutoff] --> B[Fit ALS, recent popularity, item similarity]
    B --> C[Blend and rank unseen games]
    C --> D{Checks pass?}
    D -- yes --> E[(SQLite file, swapped in)]
    D -- no --> F[Job fails, old file stays]
    E --> G[API]
```

## Why it works this way

| Decision | Reason |
| --- | --- |
| Score overnight, not per request | Reviews arrive slowly, so daily scores are fresh enough. Each request is then one lookup. |
| Popularity list for new players | Two thirds of accounts have one review, too little for personal scores. The job scores players with two or more. |
| Fixed model settings | They were chosen on validation data in the study. The nightly job does not tune anything. |
| One learned weight set, not one per history group | Per-group weights lost in the latest test quarter, so the simpler version is the safer choice. |
| Swap the file only after checks pass | A failed run leaves the last good results in place. |

## Checks and monitoring

The job stops before publishing if:

- fewer players than `min_players` were scored
- a player has the same game twice
- a player is shown a game already in their history
- fewer games than `min_coverage` are ever recommended

`GET /health` returns 503 when nothing is published or the results are older than 36 hours. Point an uptime monitor at it. It does not measure recommendation quality: that needs click and purchase logs, which this project does not have.

## Run the demo

```bash
docker build -t steam-recommender .
docker run --rm -v recs:/data steam-recommender python -m src.recsys.batch_score --config configs/recsys/service_docker_demo.yaml
docker run --rm -p 8000:8000 -v recs:/data steam-recommender
```

```bash
curl localhost:8000/recommendations/new-player?k=5   # source: popular
curl localhost:8000/health
```

## Run it on the real data

Download the raw files as described in the [data card](RECSYS_DATA_CARD.md), then:

```bash
pip install -e ".[service]"
python -m src.recsys.batch_score --config configs/recsys/service.yaml
uvicorn src.recsys.service:app
```

To run it nightly at 02:00 with cron:

```
0 2 * * * cd /path/to/repo && .venv/bin/python -m src.recsys.batch_score --config configs/recsys/service.yaml
```

The public dataset is a fixed snapshot, so repeat runs give the same recommendations. A live store would load new interactions before each run.

## What is missing for real use

- live interaction data and an experiment to measure the effect
- sign-in and rate limits on the API
- a shared database if more than one API server is needed
- tracking of coverage and click rate over time
