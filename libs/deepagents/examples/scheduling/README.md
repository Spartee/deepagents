# Scheduling Examples with Arcade

These examples demonstrate how to build scheduling assistants using DeepAgents with Arcade.dev tools for Google Calendar and Gmail integration.

## Prerequisites

```bash
# Install deepagents with Arcade support
pip install deepagents[arcade]

# Set your API keys
export ARCADE_API_KEY="your_arcade_key"      # Get at https://arcade.dev
export ANTHROPIC_API_KEY="your_anthropic_key"  # Or OPENAI_API_KEY
```

## Examples

### 1. Simple Calendar Agent (`simple_calendar_agent.py`)

A basic calendar assistant that demonstrates:

- Viewing calendar events
- Creating meetings
- Finding free time slots

```bash
python simple_calendar_agent.py
```

**Best for**: Learning the basics of Arcade tool integration

### 2. Calendly-like Agent (`calendly_agent.py`)

A sophisticated scheduling assistant with:

- Multi-person availability finding
- Professional email invitations
- Meeting rescheduling and cancellation

```bash
python calendly_agent.py
```

**Best for**: Production-like scheduling workflows

## How It Works

### Tool Pattern (Tavily-style)

Add Arcade tools directly, just like Tavily:

```python
from deepagents import create_deep_agent, use_arcade_tool, list_arcade_tools

# Create agent with Arcade tools
agent = create_deep_agent(
    tools=[use_arcade_tool, list_arcade_tools],
    system_prompt="Help with scheduling."
)
```

The agent can use:

- `list_arcade_tools("GoogleCalendar")` - Discover available tools
- `use_arcade_tool("GoogleCalendar.ListEvents", {...})` - Execute a tool

### OAuth Authorization

The first time you use Calendar or Gmail tools:

1. The tool returns `auth_required: true` with an `auth_url`
2. Open the URL in your browser
3. Complete Google OAuth authorization
4. Retry the operation - it will now succeed

Authorization is remembered for future sessions.

## Available Arcade Tools

### Google Calendar

| Tool | Description |
|------|-------------|
| `GoogleCalendar.ListEvents` | Get events from a calendar |
| `GoogleCalendar.CreateEvent` | Create a new event |
| `GoogleCalendar.UpdateEvent` | Modify an existing event |
| `GoogleCalendar.DeleteEvent` | Delete an event |
| `GoogleCalendar.FindTimeSlotsWhenEveryoneIsFree` | Find mutual availability |
| `GoogleCalendar.ListCalendars` | List available calendars |
| `GoogleCalendar.WhoAmI` | Get user info |

### Gmail

| Tool | Description |
|------|-------------|
| `Gmail.SendEmail` | Send an email |
| `Gmail.ListEmails` | Read emails from inbox |
| `Gmail.WriteDraftEmail` | Create an email draft |
| `Gmail.WhoAmI` | Get account info |

## Customization

### Custom System Prompts

Add domain-specific instructions:

```python
from deepagents import create_deep_agent, use_arcade_tool, list_arcade_tools

agent = create_deep_agent(
    tools=[use_arcade_tool, list_arcade_tools],
    system_prompt="""You are a sales meeting coordinator.

    When scheduling:
    - Always include a Zoom link
    - Add 15 min buffer between meetings
    - Send calendar holds before confirming
    """
)
```

## Example Interactions

### View Calendar

```text
You: What meetings do I have tomorrow?
Assistant: Let me check your calendar for tomorrow...
[Lists events with times, titles, and attendees]
```

### Schedule Meeting

```text
You: Schedule a 30-minute call with alice@company.com next Tuesday at 2pm
Assistant: I'll create that meeting for you.
[Creates event, sends invitation]
Meeting scheduled: "Call with Alice" on Tuesday, Jan 21 at 2:00 PM
```

### Find Availability

```text
You: When are both bob@team.com and I free this week?
Assistant: Let me find times that work for both of you...
[Checks calendars, calculates availability]
Available slots:
  - Monday 10:00 AM - 11:30 AM
  - Wednesday 2:00 PM - 4:00 PM
  - Friday 9:00 AM - 12:00 PM
```

## Troubleshooting

### "ARCADE_API_KEY not set"

- Get your API key from <https://arcade.dev>
- Set it: `export ARCADE_API_KEY="your_key"`

### "Authorization required"

- Open the provided URL in your browser
- Complete Google OAuth sign-in
- Return and retry the operation

### "Tool not found"

- Use `list_arcade_tools("GoogleCalendar")` to see available tools
- Use the full tool name: `GoogleCalendar.ListEvents`, not `ListEvents`
