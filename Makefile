.PHONY: install train evaluate test lint format app docker-build docker-run clean

# Install all dependencies
install:
	pip install -r requirements.txt

# Train model - saves to models/cancellation_model.joblib
# Place INNHotelsGroup.csv in data/raw/ first (see data/README.md)
train:
	python -m src.train

# Evaluate on the held-out test set - updates reports/metrics.json
# Run AFTER make train
evaluate:
	python -m src.evaluation

# Run the test suite
test:
	pytest tests/ -v --tb=short

# Lint with ruff
lint:
	ruff check src/ app/ tests/

# Auto-format with black
format:
	black src/ app/ tests/

# Launch the Streamlit app
# Run AFTER make train
app:
	streamlit run app/streamlit_app.py

# Build the Docker image (run AFTER make train so models/ is populated)
docker-build:
	docker build -t hotel-cancellation .

# Run the Streamlit app inside Docker on http://localhost:8501
docker-run:
	docker run --rm -p 8501:8501 hotel-cancellation

# Remove Python cache files and notebook checkpoints
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
