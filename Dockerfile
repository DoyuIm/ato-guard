FROM python:3.11-slim

# xgboost가 쓰는 OpenMP 런타임
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY atoguard ./atoguard
COPY dashboard.py ./
COPY reports ./reports

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000 8501
# 기본은 API. 대시보드는 docker-compose의 command로 바꿔 띄운다.
CMD ["uvicorn", "atoguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
