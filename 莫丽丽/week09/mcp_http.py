"""Optional local Streamable HTTP endpoint for a second MCP client."""
from contextlib import asynccontextmanager

import uvicorn
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.routing import Mount

from award_agent.mcp_server import server

security = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=["127.0.0.1:8766", "localhost:8766"],
    allowed_origins=["http://127.0.0.1:8766", "http://localhost:8766"],
)
manager = StreamableHTTPSessionManager(app=server, stateless=True, json_response=True,
                                       security_settings=security)


@asynccontextmanager
async def lifespan(app):
    async with manager.run():
        yield


app = Starlette(routes=[Mount("/mcp", app=manager.handle_request)], lifespan=lifespan)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8766)
