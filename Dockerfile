# Container for Hugging Face Spaces (Docker SDK) or any Docker host.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run as a non-root user with uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
# CPU-only PyTorch keeps the image ~1.5 GB smaller
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

ENV TULU_PUBLIC=1 HOST=0.0.0.0 PORT=7860 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2
EXPOSE 7860
CMD ["python", "app.py"]
