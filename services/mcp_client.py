"""MCP 2.x STDIO clients for RentMate's local MCP servers."""

from __future__ import annotations

from contextlib import AsyncExitStack
from pathlib import Path
import sys
from typing import Any, Mapping

from mcp.client import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_MODULE = "mcp_servers.rental_data"
KNOWLEDGE_SERVER_MODULE = "mcp_servers.rental_knowledge"


class MCPToolCallError(RuntimeError):
    """Raised when the MCP server reports a failed tool call."""


class _MCPStdioClient:
    """Own one STDIO transport and initialized ClientSession lifecycle."""

    server_module = SERVER_MODULE

    def __init__(
        self,
        *,
        command: str | None = None,
        server_env: Mapping[str, str] | None = None,
    ) -> None:
        self.command = command or sys.executable
        self.server_env = dict(server_env) if server_env is not None else None
        self._stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        self.initialize_result: Any = None

    async def __aenter__(self) -> "_MCPStdioClient":
        stack = AsyncExitStack()
        await stack.__aenter__()
        self._stack = stack
        try:
            params = StdioServerParameters(
                command=self.command,
                args=["-B", "-m", self.server_module],
                cwd=PROJECT_ROOT,
                env=self.server_env,
            )
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            self.session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            self.initialize_result = await self.session.initialize()
            return self
        except BaseException:
            await stack.aclose()
            self._stack = None
            self.session = None
            raise

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool | None:
        stack, self._stack = self._stack, None
        self.session = None
        if stack is None:
            return None
        return await stack.__aexit__(exc_type, exc, tb)

    def _require_session(self) -> ClientSession:
        if self.session is None:
            raise RuntimeError("MCP client is not connected; use it inside 'async with'.")
        return self.session

    async def list_tools(self) -> list[Any]:
        result = await self._require_session().list_tools()
        return result.tools

    async def list_resources(self) -> list[Any]:
        result = await self._require_session().list_resources()
        return result.resources

    async def list_resource_templates(self) -> list[Any]:
        result = await self._require_session().list_resource_templates()
        return result.resource_templates

    async def read_resource(self, uri: str) -> list[Any]:
        result = await self._require_session().read_resource(uri)
        return result.contents

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._require_session().call_tool(name, arguments)
        if result.is_error:
            details = "\n".join(
                getattr(content, "text", "")
                for content in result.content
                if getattr(content, "text", None)
            )
            raise MCPToolCallError(details or f"MCP tool {name!r} failed")
        if not isinstance(result.structured_content, dict):
            raise MCPToolCallError(f"MCP tool {name!r} did not return structured content")
        return result.structured_content

    async def list_listings(self, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        return await self.call_tool("list_listings", {"limit": limit, "offset": offset})

    async def get_listing(self, listing_id: int) -> dict[str, Any]:
        return await self.call_tool("get_listing", {"listing_id": listing_id})


class RentalDataMCPClient(_MCPStdioClient):
    """STDIO client for the Rental Data MCP Server."""

    server_module = SERVER_MODULE


class RentalKnowledgeMCPClient(_MCPStdioClient):
    """STDIO client for the Rental Knowledge MCP Server."""

    server_module = KNOWLEDGE_SERVER_MODULE

    async def search_knowledge(self, query: str, topic: str | None = None) -> dict[str, Any]:
        return await self.call_tool("search_knowledge", {"query": query, "topic": topic})

    async def get_knowledge_document(self, document_id: str) -> dict[str, Any]:
        return await self.call_tool("get_knowledge_document", {"document_id": document_id})

    async def list_knowledge_topics(self) -> dict[str, Any]:
        return await self.call_tool("list_knowledge_topics", {})


class RentMateMCPClient:
    """Open and close both MCP server sessions as one client lifecycle."""

    def __init__(
        self,
        *,
        command: str | None = None,
        server_env: Mapping[str, str] | None = None,
    ) -> None:
        self.data = RentalDataMCPClient(command=command, server_env=server_env)
        self.knowledge = RentalKnowledgeMCPClient(command=command, server_env=server_env)
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> "RentMateMCPClient":
        stack = AsyncExitStack()
        await stack.__aenter__()
        self._stack = stack
        try:
            await stack.enter_async_context(self.data)
            await stack.enter_async_context(self.knowledge)
            return self
        except BaseException:
            await stack.aclose()
            self._stack = None
            raise

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool | None:
        stack, self._stack = self._stack, None
        if stack is None:
            return None
        return await stack.__aexit__(exc_type, exc, tb)
