# Sandbox image for the Prefixwise benchmark on Jetty (experiments/jetty/README.md).
#
# Based on the Dockerfile Jetty documents for a custom image
# (jetty.io/docs/ai-workloads/sandboxes, "Running on your own Docker image"): a Debian base with
# bash, curl and git, Node 22, the Claude Code CLI, python3 for Jetty's checks. On top of it:
#   - prefixwise==0.13.0 and pytest (Jetty's checks may only rely on what the image has)
#   - /opt/prefixwise/bin/claude, a wrapper ahead of npm's bin on PATH (claude-wrapper.sh)
#   - the opencode CLI, and /opt/prefixwise/bin/opencode, its wrapper (opencode-wrapper.sh, with
#     opencode_route.py), which runs opencode through the Prefixwise proxy (arms O_observe, O_fixes)
#   - /opt/prefixwise/pw_collect.py, which writes the Prefixwise report after the CLI exits
#
# Build and push it somewhere Jetty can pull without logging in (it takes no registry login):
#   docker build -t ghcr.io/<you>/prefixwise-jetty:0.13.0-1 experiments/jetty/image
#   docker push ghcr.io/<you>/prefixwise-jetty:0.13.0-1
# Use a version tag, not latest (Jetty's advice), and put it in arms.json.
#
# NOT YET RUN on Jetty. Whether Jetty starts the agent through this PATH is a question for Jetty
# (README, "Questions for Jetty"); the wrapper leaves evidence (wrapper.json) either way.

FROM python:3.12-slim-bookworm

# What Jetty and the agent installer rely on: bash, coreutils, curl, git.
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl git ca-certificates gnupg && \
    rm -rf /var/lib/apt/lists/*

# Node, so the agent CLI doesn't have to install it on every run.
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | sh - && \
    apt-get install -y nodejs && rm -rf /var/lib/apt/lists/*

# The agent CLI. Jetty installs its pinned version when this one differs; set this to that
# version (ask Jetty which) to skip the reinstall. Empty: the latest at build time.
ARG CLAUDE_CODE_VERSION=
RUN npm install -g "@anthropic-ai/claude-code${CLAUDE_CODE_VERSION:+@${CLAUDE_CODE_VERSION}}"
# opencode, pinned to the version its wrapper was checked against (Jetty may still install its own).
ARG OPENCODE_VERSION=1.19.6
RUN npm install -g "opencode-ai${OPENCODE_VERSION:+@${OPENCODE_VERSION}}"

# Prefixwise (no runtime dependencies) and pytest for the tests-pass check.
RUN pip install --no-cache-dir "prefixwise==0.13.0" "pytest==8.3.4"

# The wrapper and the collector. /opt/prefixwise/bin comes first on PATH, so if Jetty reinstalls
# the CLI with npm it lands in npm's bin, after the wrapper. How and where Jetty reinstalls it is
# not in the docs: to confirm with Jetty.
COPY pw_collect.py /opt/prefixwise/pw_collect.py
COPY claude-wrapper.sh /opt/prefixwise/bin/claude
COPY opencode-wrapper.sh /opt/prefixwise/bin/opencode
COPY opencode_route.py /opt/prefixwise/opencode_route.py
RUN chmod 0755 /opt/prefixwise/bin/claude /opt/prefixwise/bin/opencode /opt/prefixwise/pw_collect.py \
      /opt/prefixwise/opencode_route.py
ENV PATH="/opt/prefixwise/bin:${PATH}"

WORKDIR /app
