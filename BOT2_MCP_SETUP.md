# BOT 2 — ChatGPT MCP connection (separate deployment)

This branch is intended for a **separate Streamlit Community Cloud app** that runs
`BOT_2.py`. Do not switch the existing BOT 1 / combined app to this branch:
the Streamlit Agent API is a server-wide feature for the deployed app, not a
single page, so isolating BOT 2 avoids exposing the other pages through MCP.

## Deploy the separate BOT 2 app

1. In Streamlit Community Cloud, create a new app from this repository.
2. Select branch: `bot2-agent-mcp`.
3. Set the app entrypoint to `BOT_2.py`.
4. Deploy and wait for the app to finish starting.
5. Confirm the page opens and research still runs only after pressing the button.

The configuration in `.streamlit/config.toml` enables Streamlit's experimental
Agent API/MCP endpoint for this deployment.

## MCP endpoint

Append this path to the new BOT 2 app's root URL:

`/_stcore/agent/mcp`

The endpoint on the existing combined app is intentionally **not** enabled.

## Security and behavior

- Streamlit's built-in Agent API is anonymous unless protected by an external
  authentication proxy. Anyone who can reach this public app can invoke the
  MCP endpoint and interact with the app as a browser user.
- BOT 2 is a historical research tool, not a broker or order execution system.
  Nevertheless, an external caller could trigger data collection/research and
  consume provider quotas. Share the endpoint only with a trusted connector.
- Keep credentials and provider secrets in Streamlit's Secrets settings; never
  commit them to this repository or paste them into ChatGPT.
- The Agent API is experimental and Streamlit may change its configuration or
  protocol.

Official docs: https://docs.streamlit.io/develop/concepts/configuration/agent-api-mcp
