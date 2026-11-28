#!/usr/bin/env bash
# One-time (and re-runnable) host setup for the agents VM.
#
# Usage: sudo bash bootstrap.sh
# Idempotent: re-run after pulling changes to this directory.
#
# Installs base packages (git, jq, python3, gh, keyring/dbus for agy's
# sign-in), turns on unattended security upgrades, installs the Google
# Cloud Ops Agent and points it at ops-agent-config.yaml. Agent users are
# created separately by add-agent.sh.
set -euo pipefail

HERE=$(dirname "${BASH_SOURCE[0]}")
# shellcheck source=lib.sh
source "${HERE}/lib.sh"

PACKAGES=(git curl jq python3 ca-certificates unattended-upgrades
  dbus-user-session gnome-keyring libsecret-tools gh)
GH_KEYRING=/etc/apt/keyrings/githubcli-archive-keyring.gpg
OPS_AGENT_REPO_SCRIPT=https://dl.google.com/cloudagents/add-google-cloud-ops-agent-repo.sh

parse_args() {
  if [[ $# -ne 0 ]]; then
    log "usage: bootstrap.sh (no arguments)"
    exit 2
  fi
}

add_gh_apt_repo() {
  install -d -m 755 /etc/apt/keyrings
  curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg -o "${GH_KEYRING}"
  chmod 644 "${GH_KEYRING}"
  echo "deb [arch=$(dpkg --print-architecture) signed-by=${GH_KEYRING}] https://cli.github.com/packages stable main" \
    >/etc/apt/sources.list.d/github-cli.list
}

install_packages() {
  add_gh_apt_repo
  apt-get update -q
  DEBIAN_FRONTEND=noninteractive apt-get install -yq "${PACKAGES[@]}"
}

enable_unattended_upgrades() {
  cat >/etc/apt/apt.conf.d/20auto-upgrades <<'EOF'
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Unattended-Upgrade "1";
EOF
}

install_ops_agent() {
  if ! dpkg -s google-cloud-ops-agent >/dev/null 2>&1; then
    curl -fsSL "${OPS_AGENT_REPO_SCRIPT}" | bash -s -- --also-install
  fi
  install -m 644 "${HERE}/ops-agent-config.yaml" /etc/google-cloud-ops-agent/config.yaml
  systemctl restart google-cloud-ops-agent
}

main() {
  parse_args "$@"
  require_root || exit 1
  install_packages
  enable_unattended_upgrades
  install_ops_agent
  log "done. Next: sudo bash ${HERE}/add-agent.sh <agent-name>"
}

main "$@"
