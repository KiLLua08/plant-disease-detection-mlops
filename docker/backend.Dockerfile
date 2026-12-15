# syntax=docker/dockerfile:1
# Backend image template. Not built or run yet (see README roadmap, phase M8).
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY configs ./configs
COPY src ./src
COPY backend ./backend

EXPOSE 8000

# The FastAPI app is not implemented yet. Once backend/app/main.py exposes
# `app`, replace the placeholder below with:
#   CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
CMD ["python", "-c", "print('backend image scaffold: FastAPI app not implemented yet')"]