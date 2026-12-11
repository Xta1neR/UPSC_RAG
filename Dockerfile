FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 UPSC_CLOUD=1 TZ=Asia/Kolkata UPSC_TZ=Asia/Kolkata \
    UPSC_DATA_DIR=/data UPSC_VECTORS=numpy UPSC_EMBED_BACKEND=fastembed UPSC_RERANK=0 \
    UPSC_EMBED_CACHE=/app/models PORT=7860
WORKDIR /app
COPY requirements-cloud.txt .
RUN pip install -r requirements-cloud.txt
# bake the (small) query-embedding model into the image so cold starts are fast
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/models')"
COPY . .
RUN mkdir -p /data /app/static/icons && chmod -R 777 /data /app/models /app/static/icons
EXPOSE 7860
CMD ["python", "server.py"]
