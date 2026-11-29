FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-research.txt ./
RUN pip install --no-cache-dir -r requirements-research.txt
COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY tests ./tests
COPY scripts ./scripts
COPY results/cohort60_validation/cohort_summary.json ./results/cohort60_validation/cohort_summary.json
RUN pip install --no-deps .
EXPOSE 8501
CMD ["streamlit", "run", "app/demo.py", "--server.address=0.0.0.0", "--server.headless=true"]
