# 1. Use an official, lightweight Python runtime as the base image
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy just the requirements file first to leverage Docker's caching mechanism
COPY requirements.txt .

# 4. Install the exact dependencies needed for the pipeline
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the rest of the application code into the container
COPY src/ ./src/
COPY api.py .

# 6. Expose the port that FastAPI runs on
EXPOSE 8000

# 7. Command to run the application using Uvicorn when the container starts
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]