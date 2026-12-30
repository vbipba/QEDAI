# =============================================================================
# QEDAI – Multi-stage Dockerfile
#
# Stage 1 (lean-builder): Install Elan + Lean 4 toolchain + fetch Mathlib cache
# Stage 2 (app):          Python 3.11 runtime + copy Lean install + run services
#
# Services started by entrypoint.sh:
#   • python backend/main.py   → FastAPI on :7860
#   • python frontend/qed_engine_app.py → Gradio UI on :8080
# =============================================================================

# ── Stage 1: Lean toolchain + Mathlib cache ───────────────────────────────────
FROM ubuntu:22.04 AS lean-builder

# Lean 4 toolchain version (must match lean-toolchain file)
ARG LEAN_TOOLCHAIN=leanprover/lean4:v4.30.0-rc2

ENV DEBIAN_FRONTEND=noninteractive
ENV ELAN_HOME=/root/.elan
ENV PATH="${ELAN_HOME}/bin:${PATH}"

# System packages needed to build/run Lean
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        git \
        ca-certificates \
        build-essential \
        libgmp-dev \
        unzip \
        zstd \
        tar \
    && rm -rf /var/lib/apt/lists/*

# Install Elan (Lean version manager) – non-interactive
RUN curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
    | sh -s -- --default-toolchain none -y

# Install the exact toolchain pinned in lean-toolchain
RUN elan toolchain install "${LEAN_TOOLCHAIN}" \
    && elan default "${LEAN_TOOLCHAIN}"

# Verify lean and lake are available
RUN lean --version && lake --version

# ── Set up the Lean project so lake exe cache get works ──────────────────────
WORKDIR /lean-project

# Ensure .lake dir exists so the copy in Stage 2 won't fail even if lake update fails
RUN mkdir -p .lake

# Copy only the lake project files (not Python source)
COPY lakefile.lean      ./
COPY lean-toolchain     ./
COPY lake-manifest.json ./

# Prevent the Docker build argument from drifting from the repository pin.
RUN test "$(cat lean-toolchain)" = "${LEAN_TOOLCHAIN}"

# Update lake packages (resolves Mathlib + transitive deps from manifest)
# Then fetch the pre-built .olean cache from the Mathlib CDN
RUN lake update \
    && lake exe cache get


# ── Stage 2: Python application runtime ───────────────────────────────────────
FROM python:3.11-slim AS app

ARG QEDAI_GIT_COMMIT=unknown

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV QEDAI_GIT_COMMIT=${QEDAI_GIT_COMMIT}

# ---- System dependencies ----
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        git \
        ca-certificates \
        build-essential \
        libgmp-dev \
        libgomp1 \
        supervisor \
        zstd \
        tar \
    && rm -rf /var/lib/apt/lists/*

# ---- Copy Elan + Lean toolchain from builder stage -------------------------
ENV ELAN_HOME=/root/.elan
ENV PATH="${ELAN_HOME}/bin:${PATH}"

COPY --from=lean-builder /root/.elan /root/.elan

# ---- Copy the pre-resolved Lean project (.lake dir with Mathlib cache) ------
WORKDIR /app
COPY --from=lean-builder /lean-project/.lake /app/.lake
COPY --from=lean-builder /lean-project/lake-manifest.json /app/

# ---- Python dependencies ----------------------------------------------------
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---- Application source -----------------------------------------------------
COPY . .

# Override lean-toolchain to use the same toolchain installed in builder
# (avoids elan trying to download again at runtime)
RUN lean --version && lake --version

# Fail the image build unless the actual QEDAI Lean/Mathlib trust boundary is
# usable. Docker must never publish an app that silently strips failed imports.
RUN lake env lean tests/lean/sera_mathlib_smoke.lean

# ---- Runtime directories ----------------------------------------------------
RUN mkdir -p /app/logs /app/data

# ---- Ports ------------------------------------------------------------------
# 7860 → FastAPI backend (python backend/main.py)
# 8080 → Gradio UI     (python frontend/qed_engine_app.py)
EXPOSE 7860 8080

# ---- Supervisor config to run both processes --------------------------------
RUN mkdir -p /etc/supervisor/conf.d
COPY docker/supervisord.conf /etc/supervisor/conf.d/qedai.conf

# ---- Entrypoint -------------------------------------------------------------
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]

# One-shot benchmark target. Benchmark-only Arrow dependencies do not inflate
# the ordinary API/UI runtime image.
FROM app AS benchmark

COPY requirements-benchmark.txt ./
RUN pip install --no-cache-dir -r requirements-benchmark.txt

ENTRYPOINT ["python", "-m", "benchmarks.minif2f"]
CMD ["--help"]

# Keep the ordinary application as Dockerfile's default final target.
FROM app AS runtime
