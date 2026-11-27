import os

# Render dynamically assigns $PORT (typically 10000). Default to 10000 if not set.
port = os.environ.get("PORT", "10000")
bind = f"0.0.0.0:{port}"

# Free-tier resource optimization (Strict 512MB RAM limit on Render)
workers = 1
threads = 2
worker_class = "sync"
timeout = 180
keepalive = 5

# Automatically recycle worker every 100 requests to permanently prevent memory leaks
max_requests = 100
max_requests_jitter = 10

# Direct standard output logging
accesslog = "-"
errorlog = "-"
loglevel = "info"
