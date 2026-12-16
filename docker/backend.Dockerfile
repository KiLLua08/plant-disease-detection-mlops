# syntax=docker/dockerfile:1
# FastAPI backend image.
#
# The ML stack is installed explicitly instead of via requirements.txt: MLflow
# and DVC are development/tracking tools and would only bloat the serving image.
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# CPU-only torch is enough: the API runs inference (ONNX Runtime) and Grad-CAM.
RUN pip install --no-cache-dir \
        "torch>=2.4" "torchvision>=0.19" \
        --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
        "numpy>=1.26,<3" \
        "pillow>=10.3" \
        "pyyaml>=6.0" \
        "fastapi>=0.111" \
        "uvicorn[standard]>=0.30" \
        "pydantic>=2.7" \
        "python-multipart>=0.0.9" \
        "onnx>=1.16" \
        "onnxruntime>=1.19"

COPY configs ./configs
COPY src ./src
COPY backend ./backend

# Model artifacts are mounted at runtime (docker-compose volumes), never baked in.
RUN mkdir -p models/exported models/checkpoints

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
