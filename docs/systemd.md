# systemd user service

[Documentation](README.md)

## Prerequisites

The user unit is [`systemd/lmrs.service`](../systemd/lmrs.service). It runs
under the account that invokes `systemctl --user`, using that account's home
directory and GPU access. It expects:

- Binary: `~/.local/bin/lmrs`
- Configuration: `~/.config/lmrs/config.toml`
- Downloaded models: `~/.local/share/lmrs/models`

Run the application interactively once to select a model and CPU/GPU backend
before enabling the service; see [Getting started](getting-started.md).
All runtime parameters, including the listen address and port, come from the
saved [configuration](configuration.md). Stop any manually started instance
using the same port before starting the service.

## Installation

Install from the repository on the machine that will run inference:

```bash
install -Dm755 target/release/lmrs "$HOME/.local/bin/lmrs"
install -Dm644 systemd/lmrs.service "$HOME/.config/systemd/user/lmrs.service"
systemctl --user daemon-reload
systemctl --user enable --now lmrs.service
```

The unit is skipped if the configuration does not exist. It restarts on failure
after five seconds, with at most three starts in five minutes. On stop, it sends
SIGTERM and allows up to 120 seconds for graceful shutdown before systemd
terminates any remaining service processes.

## Management and logs

```bash
systemctl --user status lmrs.service
journalctl --user -u lmrs.service -f
systemctl --user restart lmrs.service
systemctl --user stop lmrs.service
# After correcting a repeated startup failure:
systemctl --user reset-failed lmrs.service
systemctl --user start lmrs.service
```

`Type=exec` confirms process execution, not model readiness. Check the journal
for the listening message or query `/health` on the configured port. Standard
output and errors go to the user journal; retention is controlled by journald.

## Startup at boot

To start the enabled user service at boot without an interactive login, and
keep it running after logout, an administrator can enable lingering for the
service account (run this from that account's shell):

```bash
sudo loginctl enable-linger "$USER"
loginctl show-user "$USER" -p Linger
```

Installing or enabling this unit does not itself enable lingering.

For the old service name and configuration paths, see
[upgrading from 0.1.x](getting-started.md#upgrading-from-new-lmrs-01x).
