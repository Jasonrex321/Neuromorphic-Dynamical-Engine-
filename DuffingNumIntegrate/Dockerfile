# Dependencies precede UI copies so documentation/UI edits do not reinstall Julia.
FROM julia:1.12.6-bookworm@sha256:0d9424d38430320596424b22a7d03add630ea24313e139eaff5b521093f74f17 AS julia-runtime
FROM python:3.13.9-slim-bookworm@sha256:b685a4fa58bb19d1814d78a1ec0f0208f351452724f78b20212c984d6e124a34 AS python-runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DUFFING_HOST=0.0.0.0 DUFFING_PORT=8765
WORKDIR /app
COPY engine/DuffingReference/requirements-readback.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && useradd --create-home --uid 1000 duffing \
    && mkdir -p /app/data /app/outputs /app/cache/references && chown -R duffing:duffing /app
EXPOSE 8765
HEALTHCHECK --interval=5s --timeout=3s --start-period=15s --retries=6 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health',timeout=2)"]
CMD ["python","app/web_server.py"]

FROM python-runtime AS app
COPY --chown=duffing:duffing app /app/app
COPY --chown=duffing:duffing engine /app/engine
COPY --chown=duffing:duffing docs /app/docs
COPY --chown=duffing:duffing ["READ ME FIRST.html", "/app/READ ME FIRST.html"]
COPY --chown=duffing:duffing README.md /app/README.md
USER duffing

FROM python-runtime AS solver-dependencies
COPY --from=julia-runtime /usr/local/julia /usr/local/julia
ENV PATH=/usr/local/julia/bin:$PATH DUFFING_JULIA=/usr/local/julia/bin/julia JULIA_DEPOT_PATH=/opt/julia-depot JULIA_PKG_PRECOMPILE_AUTO=0 JULIA_NUM_PRECOMPILE_TASKS=2 JULIA_CPU_TARGET=generic
COPY --chown=duffing:duffing engine /app/engine
# An optional named-context override can reuse this project's existing Linux
# dependency image. A normal fresh build uses the official Julia stage above.
RUN --mount=type=bind,from=julia-runtime,target=/julia-bootstrap \
    mkdir -p /opt/julia-depot \
    && if [ -d /julia-bootstrap/opt/julia-depot/packages ]; then cp -a /julia-bootstrap/opt/julia-depot/. /opt/julia-depot/; fi \
    && chown -R duffing:duffing /opt/julia-depot
USER duffing
RUN sha256sum engine/DuffingReference/Manifest.toml > /tmp/frozen-manifest.sha256 \
    && julia --startup-file=no --threads=1 --math-mode=ieee --check-bounds=yes --project=engine/DuffingReference -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' \
    && sha256sum -c /tmp/frozen-manifest.sha256

FROM solver-dependencies AS solver
COPY --chown=duffing:duffing app /app/app
COPY --chown=duffing:duffing docs /app/docs
COPY --chown=duffing:duffing ["READ ME FIRST.html", "/app/READ ME FIRST.html"]
COPY --chown=duffing:duffing README.md /app/README.md
