#!/usr/bin/env bash
set -euo pipefail

HERE=$(dirname "${BASH_SOURCE[0]}")
# shellcheck source=lib.sh
source "${HERE}/lib.sh"

PACKAGES=(git curl jq python3 ca-certificates unattended-upgrades
  dbus-user-session gnome-keyring libsecret-tools gh)
GH_KEYRING=/etc/apt/keyrings/githubcli-archive-keyring.gpg
OPS_AGENT_REPO_SCRIPT=https://dl.google.com/cloudagents/add-google-cloud-ops-agent-repo.sh
SWAPFILE=/swapfile
SWAP_SIZE_MIB=2048
SWAP_SYSCTL_FILE=/etc/sysctl.d/99-agents-vm-swap.conf
SWAP_FSTAB_FILE=/etc/fstab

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

configure_swap() {
  if [[ ! -f ${SWAPFILE} ]]; then
    fallocate -l "${SWAP_SIZE_MIB}M" "${SWAPFILE}" \
      || dd if=/dev/zero of="${SWAPFILE}" bs=1M count="${SWAP_SIZE_MIB}" status=none
    chmod 600 "${SWAPFILE}"
    mkswap "${SWAPFILE}" >/dev/null
    log "allocated ${SWAP_SIZE_MIB} MiB swapfile at ${SWAPFILE}"
  fi
  chmod 600 "${SWAPFILE}"
  if ! swapon --show=NAME --noheadings | grep -Fqx "${SWAPFILE}"; then
    swapon "${SWAPFILE}"
  fi
  ensure_fstab_entry "${SWAP_FSTAB_FILE}" "$(swap_fstab_entry "${SWAPFILE}")"
  install -d -m 755 "$(dirname "${SWAP_SYSCTL_FILE}")"
  swap_sysctl_config >"${SWAP_SYSCTL_FILE}"
  chmod 644 "${SWAP_SYSCTL_FILE}"
  sysctl -w vm.swappiness=10 >/dev/null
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
  configure_swap
  install_ops_agent
  log "done. Next: sudo bash ${HERE}/add-agent.sh <agent-name>"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
