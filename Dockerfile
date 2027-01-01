# PQ-FedIDS image for the server and the clients (Person B, Step 10).

# --- 1. Build liboqs, the post-quantum library ---
FROM python:3.11-slim AS liboqs
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates cmake curl gcc libc6-dev ninja-build
WORKDIR /build
RUN curl -fsSL -o liboqs.tar.gz https://github.com/open-quantum-safe/liboqs/archive/refs/tags/0.17.0.tar.gz \
    && echo "1f80061524a1db057e18197492cb5dc7aeea6210d24050fb314e2c94c22e11e7  liboqs.tar.gz" | sha256sum -c \
    && tar xzf liboqs.tar.gz \
    && cmake -G Ninja -S liboqs-0.17.0 -B out -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DOQS_USE_OPENSSL=OFF -DOQS_DIST_BUILD=ON -DOQS_BUILD_ONLY_LIB=ON -DCMAKE_INSTALL_PREFIX=/opt/oqs \
        -DCMAKE_INSTALL_LIBDIR=lib -DOQS_MINIMAL_BUILD="KEM_ml_kem_768;SIG_ml_dsa_65" \
    && ninja -C out install

# --- 2. The image itself ---
FROM python:3.11-slim
COPY --from=liboqs /opt/oqs /opt/oqs
ENV OQS_INSTALL_PATH=/opt/oqs FLWR_TELEMETRY_ENABLED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
WORKDIR /app
COPY demo/requirements.txt demo/
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r demo/requirements.txt
COPY pyproject.toml ./
COPY src src
COPY configs configs
COPY demo demo
# Editable, so that the code finds /app/configs and /app/data.
RUN pip install --no-cache-dir --no-deps -e . \
    && useradd --create-home app \
    && mkdir -p /keys/server /keys/client0 /keys/client1 /keys/client2 /home/app/.flwr \
    && cp demo/flower_config.toml /home/app/.flwr/config.toml \
    && chown -R app /keys /home/app/.flwr
USER app
