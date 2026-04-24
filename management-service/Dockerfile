FROM python:3.11-slim

WORKDIR /app

# Docker *client* (official static binary) + Compose v2 plugin — reliable PATH vs apt docker.io
ARG DOCKER_STATIC_VERSION=27.4.1
ARG DOCKER_COMPOSE_VERSION=2.32.4
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc python3-dev curl procps ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ARCH=$(uname -m) \
    && case "$ARCH" in \
         x86_64) DARCH=x86_64 ;; \
         aarch64) DARCH=aarch64 ;; \
         *) DARCH=x86_64 ;; \
       esac \
    && curl -fsSL "https://download.docker.com/linux/static/stable/${DARCH}/docker-${DOCKER_STATIC_VERSION}.tgz" \
        | tar xz -C /tmp \
    && mv /tmp/docker/docker /usr/local/bin/docker \
    && chmod +x /usr/local/bin/docker \
    && rm -rf /tmp/docker \
    && mkdir -p /usr/local/lib/docker/cli-plugins \
    && curl -fsSL "https://github.com/docker/compose/releases/download/v${DOCKER_COMPOSE_VERSION}/docker-compose-linux-${DARCH}" \
        -o /usr/local/lib/docker/cli-plugins/docker-compose \
    && chmod +x /usr/local/lib/docker/cli-plugins/docker-compose \
    && /usr/local/bin/docker --version \
    && /usr/local/bin/docker compose version

ENV PATH="/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin:/sbin:/bin"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 9000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -sf http://localhost:9000/health || exit 1

CMD ["python3", "app.py"]
