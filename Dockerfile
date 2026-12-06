FROM python:3.12-slim-trixie

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# settings come from docker-compose (env_file + environment), not from a .env inside the image
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
