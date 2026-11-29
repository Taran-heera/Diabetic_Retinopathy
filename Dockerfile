FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=7860

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /tmp/backend-requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r /tmp/backend-requirements.txt

COPY backend ./backend
COPY dr_pipeline ./dr_pipeline
COPY configs ./configs
COPY drNet_resnet18.pt ./drNet_resnet18.pt
# Calibrated RetinaGrade-B3 deployment (weights + model card); the API prefers it over the legacy model.
COPY models/retinagrade_b3.pt models/retinagrade_b3_card.json ./models/

# The SQLite store lives in /app/data; hosts such as Hugging Face run as a non-root user.
RUN mkdir -p /app/data && chmod -R 777 /app/data

EXPOSE 7860

# Render injects $PORT; Hugging Face Spaces uses 7860.
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT}"]
