---
name: daily-brief
description: Assemble a morning brief — today's calendar, unread mail that needs a reply, and anything the team channel flagged overnight. Use when asked for a brief, a morning summary, "what's on today", or "what did I miss".
---

# Daily brief

A brief is three sections, in this order, and nothing else. If a section has
nothing in it, write "nothing" — do not pad it.

## 1. Today

Discover a calendar-listing tool and pull today's events in the person's
timezone. For each: start time, duration, title, and who else is on it. Flag any
event with no agenda in the description, because that usually needs one.

## 2. Needs a reply

Discover a mail-search tool. Look at unread mail from the last 24 hours. Include
only messages that are actually addressed to the person and appear to want a
response — skip newsletters, notifications, and CI mail. One line each: sender,
subject, and what they seem to want.

## 3. Overnight in the team channel

Discover a Slack history tool and read the team channel since yesterday evening.
Report only threads that mention the person directly or that look like a decision
was made. Skip deploy bots.

## How to gather it

Ask for all three in a single discovery call rather than three — the tasks are
related and one call is cheaper:

    arcade_select_tools(tasks=[
        "list my calendar events for today",
        "search my unread email from the last day",
        "read recent messages in a slack channel",
    ])

Then call the returned tools directly by name.

If a tool returns a sign-in URL, stop and surface it. Do not continue building
the brief around a missing section — say which section is blocked and why.

## Do not

- Reply to anything, or draft a reply unless asked.
- Guess at a meeting's purpose from its title alone.
- Include a section header with no content under it.
