FROM python:3.12-slim

# Tectonic gives real LaTeX-typeset PDFs inside the container.
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libfontconfig1 \
    && curl -fsSL https://drop-sh.fullyjustified.net | sh && mv tectonic /usr/local/bin/ \
    && apt-get purge -y curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Pass the key at runtime (docker run --env-file .env ...); it is never baked into the image.
ENV DOCUPILOT_DATA_DIR=/data
VOLUME /data
EXPOSE 8000
CMD ["docupilot", "serve", "--host", "0.0.0.0", "--port", "8000"]
