# src/tools/python_tool.py
from langchain_core.tools import tool

@tool
def python_exec_tool(code: str) -> str:
    """
    Execute Python code. The user should define a variable named `result`.
    """
    local_env = {}
    try:
        exec(code, {}, local_env)
        if "result" in local_env:
            return repr(local_env["result"])
        return "Code executed. No variable named 'result'."
    except Exception as e:
        return f"Error executing code: {e}"
