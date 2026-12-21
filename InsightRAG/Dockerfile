FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 INSIGHTRAG_HOME=/data

COPY pyproject.toml README.md ./
COPY insightrag ./insightrag
RUN pip install --no-cache-dir .

COPY app ./app
COPY eval ./eval

EXPOSE 8000 8501
# Default: the API. docker-compose also starts the Streamlit UI from this image.
CMD ["uvicorn", "insightrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
