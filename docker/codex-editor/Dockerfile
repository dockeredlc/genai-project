# TA-WSP editor sandbox: the OpenAI Codex CLI plus the stdio MCP proxy that relays workspace tool calls to the
# training process, and nothing else (no repository, data, results or credentials are baked in or mounted).
#
# Build:  tawsp codex build          (assembles the context: this file, entrypoint.sh, src/tawsp/editor/mcp_proxy.py)
# Login:  tawsp codex login          (ChatGPT device login; tokens stay in the named volume mounted at /codex-home)
#
# CODEX_VERSION pins the CLI; the image tag in configs/*.json (editor.codex_image) must end with the same version.
ARG NODE_IMAGE=node:22-bookworm-slim
FROM ${NODE_IMAGE}

ARG CODEX_VERSION=0.171.0
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && npm install -g "@openai/codex@${CODEX_VERSION}" \
 && npm cache clean --force \
 && useradd --create-home --uid 10001 editor \
 && mkdir -p /codex-home /work /opt/tawsp \
 && chown editor:editor /codex-home /work

COPY mcp_proxy.py entrypoint.sh /opt/tawsp/
RUN chmod 0555 /opt/tawsp/entrypoint.sh && chmod 0444 /opt/tawsp/mcp_proxy.py

USER editor
ENV CODEX_HOME=/codex-home \
    HOME=/home/editor \
    NO_UPDATE_NOTIFIER=1 \
    CODEX_DISABLE_UPDATE_CHECK=1
WORKDIR /work
LABEL org.opencontainers.image.title="tawsp-codex-editor" \
      tawsp.codex_version="${CODEX_VERSION}"
ENTRYPOINT ["/opt/tawsp/entrypoint.sh"]
