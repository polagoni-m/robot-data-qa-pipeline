# Slim runtime image: OS libraries + Python 3.12 only.
# The project environment (venv built with `make venv`) and the repository are bind-mounted at the
# same absolute paths as on the host, so the image stays small (~250 MB) and is identical for
# Docker Compose services and the kind Job.
FROM ubuntu:24.04

ARG UID=1000
ARG GID=1000
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv libgl1 libglib2.0-0 ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && (getent group ${GID} || groupadd -g ${GID} rdqa) \
 && (id -u ${UID} >/dev/null 2>&1 || useradd -m -u ${UID} -g ${GID} rdqa)

USER ${UID}:${GID}
ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/mpl \
    YOLO_CONFIG_DIR=/tmp/yolo
