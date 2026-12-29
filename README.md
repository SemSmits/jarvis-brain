# Jarvis Brain

A self-built brain for a Home Assistant voice assistant. It runs as a Home Assistant app and looks like an
Ollama server, so Home Assistant's built-in Ollama integration can talk to it. Answers come from Claude,
devices are controlled through Home Assistant's own Assist tools.

Status: speed test. Memory and character come later.

## Install

1. In Home Assistant, add the **Model Context Protocol Server** integration.
2. Add this repository to the app store and install **Jarvis Brain**.
3. Fill in your own Claude API key in the app's configuration and start the app.
4. Add the **Ollama** integration with the app's internal address on port 11434 and choose the model `jarvis`.

## Privacy

No keys, memories or conversations are kept in this repository. The app logs timings, never what was said.

## Development

```bash
pip install -r jarvis_brain/requirements.txt pytest
pytest
```
