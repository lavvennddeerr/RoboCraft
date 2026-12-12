FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# All dependencies ship as prebuilt wheels for Python 3.13 on Linux, so no compiler is needed.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# The connected smartwatch simulator. Inside the container it must listen on 0.0.0.0 so the
# published port reaches it; publish it only on the host's 127.0.0.1 (see docker-compose.yml).
EXPOSE 8765
CMD ["python", "-m", "ai_agent.simulator", "--host", "0.0.0.0", "--port", "8765"]

# Run the tests instead:
#   docker run --rm live-guard-ai python -m unittest discover -s tests -t .
