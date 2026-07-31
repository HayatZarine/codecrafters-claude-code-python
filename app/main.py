import argparse
import json
import os
import sys
import subprocess

from openai import OpenAI



API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

MAX_TURNS = 10

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    }
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute",
                    }
                },
            },
        },
    },
]


def run_tool(name, arguments):
    """Execute a tool call and return its result as a string for the model."""
    file_path = arguments.get("file_path")

    if name == "Read":
        try:
            with open(file_path, "r") as f:
                return f.read()
        except Exception as e:
            print(f"Error reading file {file_path}: {e}", file=sys.stderr)
            return f"Error reading file {file_path}: {e}"

    if name == "Write":
        content = arguments.get("content", "")
        try:
            parent = os.path.dirname(file_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(file_path, "w") as f:
                f.write(content)
            return f"Wrote {len(content)} bytes to {file_path}"
        except Exception as e:
            print(f"Error writing file {file_path}: {e}", file=sys.stderr)
            return f"Error writing file {file_path}: {e}"
    elif name == "Bash":
        command = arguments.get("command")
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        return "stdout: " + result.stdout + "\nstderr: " + result.stderr

    return f"Error: unknown tool {name}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    messages = [{"role": "user", "content": args.p}]

    for _ in range(MAX_TURNS):
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            max_tokens=4096,
            tools=TOOLS,
        )

        if not chat.choices:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message
        tool_calls = message.tool_calls or []

        if not tool_calls:
            print(message.content)
            return

        messages.append(message.model_dump(exclude_none=True))

        for call in tool_calls:
            result = run_tool(call.function.name, json.loads(call.function.arguments))
            messages.append(
                {
                    "role": "tool",
                    "content": result,
                    "tool_call_id": call.id,
                }
            )

    raise RuntimeError(f"no final response after {MAX_TURNS} turns")


if __name__ == "__main__":
    main()
