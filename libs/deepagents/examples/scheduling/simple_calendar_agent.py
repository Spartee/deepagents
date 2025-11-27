"""Simple Calendar Assistant using Arcade tools.

This example shows how to create a basic scheduling assistant that can:
- View your calendar events
- Create new meetings
- Find free time slots

Uses the simple Tavily-style pattern - just add tools directly.

Prerequisites:
    pip install deepagents[arcade]
    export ARCADE_API_KEY="your_api_key"
    export ANTHROPIC_API_KEY="your_api_key"

Usage:
    python simple_calendar_agent.py
"""

import os
from datetime import datetime

from deepagents import create_deep_agent, list_arcade_tools, use_arcade_tool


def get_system_prompt() -> str:
    """Generate system prompt with current date context."""
    now = datetime.now()
    date_context = f"""## Current Date & Time
- Today is: {now.strftime("%A, %B %d, %Y")}
- Current time: {now.strftime("%I:%M %p %Z").strip()}
- When users ask about "this week", "tomorrow", etc., calculate dates relative to today.
"""

    return f"""You are a helpful calendar assistant.

{date_context}

## Available Tools

You have two Arcade tools:
- `list_arcade_tools(toolkit)` - List available tools. Call with toolkit="GoogleCalendar"
- `use_arcade_tool(tool_name, inputs)` - Execute a tool

## Usage Pattern

1. First call `list_arcade_tools("GoogleCalendar")` to see available tools and their inputs
2. Note the FULL tool name (e.g., "GoogleCalendar.ListEvents")
3. Call `use_arcade_tool("GoogleCalendar.ListEvents", {{...}})` with correct inputs

## Important Rules

- Use FULL tool names: "GoogleCalendar.ListEvents", NOT "ListEvents"
- Check the "inputs" field from list_arcade_tools for required parameters
- For ListEvents, you MUST provide min_end_datetime and max_start_datetime in ISO 8601 format
- Common tools: ListEvents, CreateEvent, DeleteEvent, FindTimeSlotsWhenEveryoneIsFree

## Date/Time Formatting

When calling calendar tools, use ISO 8601 format with timezone:
- Example: "2025-01-15T09:00:00-08:00" (with timezone offset)
- Or: "2025-01-15T17:00:00Z" (UTC)

## Authorization

If a tool returns `auth_required: true`, tell the user to:
1. Visit the `auth_url` in their browser
2. Complete Google OAuth authorization
3. Try again
"""


def main() -> None:
    """Run the calendar assistant."""
    # Check for required environment variables
    if not os.environ.get("ARCADE_API_KEY"):
        # Will fall back to ~/.arcade/credentials.yaml
        pass

    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        print("Error: ANTHROPIC_API_KEY or OPENAI_API_KEY is required")
        return

    now = datetime.now()
    print("Calendar Assistant")
    print("=" * 50)
    print(f"Today is {now.strftime('%A, %B %d, %Y')}")
    print()
    print("I can help you manage your Google Calendar.")
    print("Try asking:")
    print("  - Show my calendar for this week")
    print("  - Schedule a meeting tomorrow at 2pm")
    print("  - Find time for a 30-minute call")
    print("=" * 50)
    print()

    # Create the agent with Arcade tools directly (like Tavily)
    agent = create_deep_agent(
        tools=[use_arcade_tool, list_arcade_tools],
        system_prompt=get_system_prompt(),
    )

    # Interactive loop
    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            # Invoke the agent
            result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})

            # Print the response
            if "messages" in result and result["messages"]:
                last_message = result["messages"][-1]
                if hasattr(last_message, "content"):
                    print(f"\nAssistant: {last_message.content}\n")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
