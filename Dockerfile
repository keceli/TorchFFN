FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY torchffn ./torchffn
COPY examples ./examples
RUN python -m pip install --no-cache-dir torch==2.5.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir ".[dev,all]"

CMD ["python", "examples/basic_usage.py"]
