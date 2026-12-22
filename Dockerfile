FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CIC_RUNTIME=/app/runtime
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu && pip install --no-cache-dir numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 joblib==1.5.3 PyYAML==6.0.3 fastapi==0.141.1 uvicorn==0.52.1
COPY src src
COPY artifacts artifacts
COPY data/processed/preprocessor.json data/processed/preprocessor.json
RUN useradd --system --uid 10001 app && mkdir runtime && chown app runtime
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=10)"
CMD ["python","-m","uvicorn","src.api:app","--host","0.0.0.0","--port","8000"]
