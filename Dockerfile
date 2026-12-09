FROM python:3.12-slim

# Tectonic gives real LaTeX-typeset PDFs inside the container.
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libfontconfig1 \
    && curl -fsSL https://drop-sh.fullyjustified.net | sh && mv tectonic /usr/local/bin/ \
    && apt-get purge -y curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY app.py ./

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
