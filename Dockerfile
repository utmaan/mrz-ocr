# Use official Python 3.12 slim image to keep the container size small
FROM python:3.12-slim

# Prevent Python from writing .pyc artifacts and force logs to flush instantly
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set container working directory
WORKDIR /app

# Install standard build essentials (opencv-python-headless doesn't need libGL, making it very light)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file first to explicitly cache the heavy pip installations
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the EasyOCR Deep Learning PyTorch models during the build phase!
# If we don't do this, the very first user HTTP request will hang while it downloads ~20MB of weights.
RUN python -c "import easyocr; easyocr.Reader(['en'])"

# Copy the rest of your application code directly into the container
COPY . .

# Expose the port Uvicorn binds to
EXPOSE 8000

# Fire up the FastAPI microservice engine
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
