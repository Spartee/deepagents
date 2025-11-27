"""Calendly-like Scheduling Agent using Arcade tools.

This example shows how to create a sophisticated scheduling assistant that:
- Finds mutual availability between multiple people
- Sends meeting invitations via email
- Handles rescheduling and cancellations

Prerequisites:
    pip install deepagents[arcade]
    export ARCADE_API_KEY="your_api_key"
    export ANTHROPIC_API_KEY="your_api_key"

Usage:
    python calendly_agent.py
"""

import os
from datetime import datetime

from deepagents import create_deep_agent, list_arcade_tools, use_arcade_tool


def get_system_prompt() -> str:
    """Generate system prompt with current date context."""
    now = datetime.now()

    return f"""You are a professional scheduling assistant, similar to Calendly.
You help users schedule meetings, find mutual availability, and send invitations.

## Current Date & Time
- Today is: {now.strftime("%A, %B %d, %Y")}
- Current time: {now.strftime("%I:%M %p")}
- When users ask about "this week", "tomorrow", "next Monday", etc., calculate dates relative to today.

## Available Tools

You have two Arcade tools:
- `list_arcade_tools(toolkit)` - List tools. Use "GoogleCalendar" or "Gmail"
- `use_arcade_tool(tool_name, inputs)` - Execute a tool

## Setup Workflow

1. Call `list_arcade_tools("GoogleCalendar")` to see calendar tools
2. Call `list_arcade_tools("Gmail")` to see email tools
3. Use the FULL tool name (e.g., "GoogleCalendar.ListEvents", "Gmail.SendEmail")

## Key Tools

**Calendar:**
- GoogleCalendar.ListEvents - Get events in a date range (requires min_end_datetime, max_start_datetime)
- GoogleCalendar.CreateEvent - Create meeting with attendees
- GoogleCalendar.UpdateEvent - Modify existing event
- GoogleCalendar.DeleteEvent - Cancel a meeting
- GoogleCalendar.FindTimeSlotsWhenEveryoneIsFree - Find mutual availability

**Email:**
- Gmail.SendEmail - Send meeting invitations

## Date/Time Formatting

ALWAYS use ISO 8601 format with timezone for calendar operations:
- Example: "{now.strftime('%Y-%m-%d')}T09:00:00-08:00" (with timezone offset)
- Or: "{now.strftime('%Y-%m-%d')}T17:00:00Z" (UTC)

For "this week", calculate the actual dates:
- Today: {now.strftime('%Y-%m-%d')}
- Use min_end_datetime = today's date at 00:00:00
- Use max_start_datetime = end of week date at 23:59:59

## Workflows

### Schedule a Meeting
1. Ask for details (title, duration, attendees, preferred times)
2. Use FindTimeSlotsWhenEveryoneIsFree if multiple attendees
3. Present options to user
4. Create event with CreateEvent
5. Send confirmation with Gmail.SendEmail

### Find Availability
1. Get date range to check
2. Use ListEvents to see existing events
3. Present free slots
4. Offer to schedule

### Reschedule
1. Find event with ListEvents
2. Confirm which event
3. Find new available slots
4. Update with UpdateEvent
5. Notify attendees via Gmail

### Cancel
1. Find event with ListEvents
2. Confirm cancellation
3. Delete with DeleteEvent
4. Send cancellation notice

## Guidelines

1. Always confirm before creating/updating/deleting events
2. Be professional in email communications
3. Handle timezones properly
4. Show multiple availability options (at least 3)
5. Include all details in calendar events
6. Send notifications for all scheduling changes

## Authorization

If tools return `auth_required: true`:
1. Tell user to visit the `auth_url`
2. Wait for them to complete Google auth
3. Retry the operation
"""


def main() -> None:
    """Run the Calendly-like scheduling agent."""
    # Validate environment
    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        print("Error: ANTHROPIC_API_KEY or OPENAI_API_KEY is required")
        return

    now = datetime.now()

    print()
    print("=" * 60)
    print("  Smart Scheduling Assistant (Calendly-like)")
    print("=" * 60)
    print(f"  Today is {now.strftime('%A, %B %d, %Y')}")
    print()
    print("  I can help you:")
    print("  - Find times when everyone is free")
    print("  - Schedule meetings with attendees")
    print("  - Send professional meeting invitations")
    print("  - Reschedule or cancel existing meetings")
    print()
    print("  Examples:")
    print("  1. Schedule a 30-min meeting with alice@company.com tomorrow")
    print("  2. Find a time next week when bob@team.com and I are both free")
    print("  3. Show my calendar for this week")
    print("  4. Reschedule my 2pm meeting to 4pm")
    print()
    print("  Type 'quit' to exit")
    print("-" * 60)
    print()

    # Create agent with Arcade tools directly
    agent = create_deep_agent(
        tools=[use_arcade_tool, list_arcade_tools],
        system_prompt=get_system_prompt(),
    )

    # Conversation loop
    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q", "bye"):
                print("\nGoodbye!")
                break

            print("\nWorking on it...\n")

            # Invoke the agent
            result = agent.invoke({
                "messages": [{"role": "user", "content": user_input}]
            })

            # Extract and display response
            if "messages" in result and result["messages"]:
                last_message = result["messages"][-1]
                if hasattr(last_message, "content"):
                    print(f"Assistant:\n{last_message.content}")
                    print()
                    print("-" * 60)
                    print()

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.\n")


if __name__ == "__main__":
    main()
