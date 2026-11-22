#!/bin/sh
# Entry point of the TA-WSP editor container.
#
#   round <codex exec options>   one editing round: `codex exec` with the workspace MCP server "wsp", whose
#                                proxy reaches the training process at $TAWSP_WS_ADDR with $TAWSP_WS_TOKEN.
#                                Both arrive as `docker run -e NAME` (values never on the host command line).
#   <anything else>              passed to `codex` unchanged (login --device-auth, login status, logout, --version)
set -eu
if [ "${1:-}" = "round" ]; then
  shift
  : "${TAWSP_WS_TOKEN:?TAWSP_WS_TOKEN is not set}"
  : "${TAWSP_WS_ADDR:?TAWSP_WS_ADDR is not set}"
  exec codex exec \
    -c "mcp_servers.wsp.env={TAWSP_WS_TOKEN=\"${TAWSP_WS_TOKEN}\",TAWSP_WS_ADDR=\"${TAWSP_WS_ADDR}\"}" \
    "$@"
fi
exec codex "$@"
