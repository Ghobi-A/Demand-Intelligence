# Recommender service: the same image runs the nightly job and the API.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[service]"
COPY configs/recsys ./configs/recsys
COPY tests/fixtures/recsys ./tests/fixtures/recsys
RUN useradd --create-home app && mkdir -p /data && chown app /data
USER app
ENV RECSYS_DB=/data/recommendations.sqlite
EXPOSE 8000
CMD ["uvicorn", "src.recsys.service:app", "--host", "0.0.0.0", "--port", "8000"]
