# Jarvis Brain

A self-built brain with a memory for a Home Assistant voice assistant. It runs as a Home Assistant app and looks
like an Ollama server, so Home Assistant's built-in Ollama integration can talk to it. Claude gives the answers, and
Home Assistant runs its own Assist tools.

## What it does

- Controls everything that is exposed to Assist, and can search the web, read pages and run code.
- Remembers ordinary things by itself: once a night it reads the day's conversations and keeps what matters.
- Remembers sensitive things only when asked, and never stores passwords, PINs, bank details or ID numbers.
- "Forget that" removes it from the memory and from the stored conversations. "This stays between us" keeps nothing.
- Has a page in the Home Assistant sidebar to view, edit and delete every memory.
- Learns nothing while the guest mode switch is on.

## Install

1. Add this repository to the Home Assistant app store and install **Jarvis Brain**.
2. Fill in your own Claude API key in the app's configuration and start the app.
3. Create a toggle helper `input_boolean.jarvis_gastmodus` for guest mode.
4. Add the **Ollama** integration with the app's internal address on port 11434, choose the model `jarvis`, give it
   your own instructions, and select **Device control** under AI tools.

## Privacy

No keys, memories or conversations are kept in this repository. On your own machine, conversations are deleted after
30 days. They are sent to the Claude API to be answered and reviewed. The log holds timings and counts, never content.

## Development

```bash
pip install -r jarvis_brain/requirements.txt pytest
pytest
```
