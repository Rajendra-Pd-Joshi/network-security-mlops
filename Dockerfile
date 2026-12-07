FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# uv installs the project dependencies, the AWS CLI is used for the S3 sync
RUN pip install --no-cache-dir uv awscli

# install dependencies first, so this step is cached until pyproject.toml or uv.lock change
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# use the virtual environment that uv created
ENV PATH="/app/.venv/bin:$PATH"

# project code
COPY . .

ENV TRAINING_BUCKET_NAME=networksecurity-pipeline

EXPOSE 8000

# pull the latest final model from S3, then start the app on all interfaces
CMD ["sh", "-c", "aws s3 sync s3://${TRAINING_BUCKET_NAME}/final_model ./final_model; uvicorn app:app --host 0.0.0.0 --port 8000"]