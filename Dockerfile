FROM python:3.12-slim

# Tectonic gives real LaTeX-typeset PDFs inside the container.
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libfontconfig1 \
    && curl -fsSL https://drop-sh.fullyjustified.net | sh && mv tectonic /usr/local/bin/ \
    && apt-get purge -y curl && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

# Hosting platforms such as Hugging Face Spaces run the container as uid 1000.
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    DOCUPILOT_DATA_DIR=/home/user/data \
    DOCUPILOT_PUBLIC=1 \
    PORT=7860

WORKDIR /home/user/app
COPY --chown=user pyproject.toml README.md ./
COPY --chown=user src ./src
RUN pip install --no-cache-dir --user .

# Download the embedding model and the LaTeX packages now, not on a visitor's first review.
COPY --chown=user deploy/warmup.py ./deploy/warmup.py
RUN python deploy/warmup.py

# The Groq key is supplied at runtime (a platform secret, or docker run -e GROQ_API_KEY=...);
# it is never baked into the image.
EXPOSE 7860
CMD ["sh", "-c", "exec docupilot serve --host 0.0.0.0 --port ${PORT}"]
