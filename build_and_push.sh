#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# build_and_push.sh — Build & push the AMD Hackathon Track 2 submission image
#
# Usage:
#   chmod +x build_and_push.sh
#   ./build_and_push.sh <registry/image:tag>
#
# Example (GitHub Container Registry):
#   ./build_and_push.sh ghcr.io/yourusername/amd-caption-agent:latest
#
# Example (Docker Hub):
#   ./build_and_push.sh yourdockerhubuser/amd-caption-agent:latest
# ──────────────────────────────────────────────────────────────────────────────

set -euo pipefail

IMAGE="${1:-}"

if [[ -z "$IMAGE" ]]; then
  echo "Usage: $0 <registry/image:tag>"
  echo "  e.g. $0 ghcr.io/yourusername/amd-caption-agent:latest"
  exit 1
fi

echo "========================================"
echo "Building image: $IMAGE"
echo "Platform:       linux/amd64 (required)"
echo "========================================"

# Build for linux/amd64 and push directly (requires docker buildx)
docker buildx build \
  --platform linux/amd64 \
  --tag "$IMAGE" \
  --push \
  .

echo ""
echo "✅ Done! Image pushed: $IMAGE"
echo ""
echo "Verify it's publicly pullable:"
echo "  docker pull $IMAGE"
echo ""
echo "Quick local smoke-test (needs sample input):"
echo "  docker run --rm \\"
echo "    -v \$(pwd)/input:/input \\"
echo "    -v \$(pwd)/output:/output \\"
echo "    $IMAGE"
