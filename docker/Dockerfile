# Imagen del runner oficial: solo el worker, numpy y onnxruntime.
#   docker build -t modelgolf-runner:1 -f docker/Dockerfile .
FROM python:3.12-slim
RUN pip install --no-cache-dir "numpy==2.5.5" "onnxruntime==1.32.0"
COPY src/modelgolf/worker.py /worker.py
RUN useradd --no-create-home --uid 10001 golf
USER golf
ENTRYPOINT ["python", "-I", "/worker.py"]
