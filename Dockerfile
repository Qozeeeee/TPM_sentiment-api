FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app

# Copy requirements dulu biar caching jalan
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# GANTI INI: Copy SEMUA file (termasuk app_streamlit.py dan folder app) ke dalam container
COPY . .

EXPOSE 8080
EXPOSE 8501

# Command default (bisa ditimpa oleh docker-compose nanti)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]