from mcp.server.fastmcp import FastMCP
mcp=FastMCP("MathServer")

@mcp.tool(name="add")
def add(a: int, b: int) -> int:
    """添加两个整数。"""
    return a + b

if __name__ == "__main__":
    mcp.run(transport="stdio")