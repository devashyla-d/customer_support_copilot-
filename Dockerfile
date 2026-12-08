FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=secret,id=custom_ca \
    if [ -f /run/secrets/custom_ca ]; then \
        cat /etc/ssl/certs/ca-certificates.crt /run/secrets/custom_ca > /tmp/build-ca.pem; \
        export PIP_CERT=/tmp/build-ca.pem; \
    fi \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
    && rm -f /tmp/build-ca.pem

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
