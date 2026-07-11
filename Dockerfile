# Playwright needs a specific set of system libraries (libnss3, libatk, libgbm, etc.)
# that a plain "Python" Render service does NOT come with. The official Playwright
# base image already has Chromium + all those libs preinstalled, so we build on top
# of it instead of fighting apt-get dependency lists by hand.
FROM mcr.microsoft.com/playwright/python:v1.47.0-jammy

# Stream Python stdout/stderr straight to the Render logs instead of buffering
# it - without this, print()s and tracebacks may never show up in the dashboard.
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Browser binaries are already baked into this base image, but this line is kept
# as a safety net in case the base image version drifts from the pinned
# playwright==1.47.0 in requirements.txt.
RUN playwright install --with-deps chromium

COPY . .

# Render sets $PORT itself; app.py already reads it via os.environ.get("PORT", 7860)
EXPOSE 7860

CMD ["python", "app.py"]