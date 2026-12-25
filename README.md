# runcrate-ray

External Ray autoscaler `NodeProvider` for [Runcrate](https://runcrate.ai), an AI cloud for on-demand NVIDIA and AMD GPU clusters.

`runcrate-ray` plugs into Ray's built-in `provider.type: external` mechanism so you can launch, autoscale, and tear down multi-node GPU Ray clusters on Runcrate with `ray up`, `ray exec`, `ray submit`, `ray dashboard`, and `ray down` on any Ray 2.x installation.

Full setup guide and API reference: [Runcrate Ray integration docs](https://www.runcrate.ai/docs/integrations/ray).

## Features

- **Drop-in Ray 2.x support:** Works with Ray Autoscaler V1 (Ray 2.9+) and Autoscaler V2 (`NodeProviderAdapter`, Ray 2.50+) via `provider.type: external` and `provider.module: runcrate_ray.RuncrateNodeProvider`.
- **Automatic GPU catalog selection & resource detection:** Resolves matching datacenter on-demand GPU instances from `GET /api/v1/instances/types` and auto-populates missing `CPU`, `GPU`, and Ray-canonical `accelerator_type:*` entries (NVIDIA and AMD Instinct) in `available_node_types`.
- **Automatic SSH key management & boot readiness:** Generates or uploads your local SSH key to Runcrate (`POST /api/v1/ssh-keys`) by SHA-256 fingerprint, waits for Runcrate VM setup completion and head secrets delivery before syncing files, ensures remote `rsync` for both upload and download, and handles custom `ssh_port` in both SSH and Docker command runners.
- **Multi-node NAT & firewall ready:** Injects `RUNCRATE_NODE_IP` for `--node-ip-address`, automatically manages Runcrate environment firewall rules for Ray control (`6379-6385`) and worker (`23000-23999`) ports scoped strictly to live cluster member IPs (never opening Ray ports to `0.0.0.0/0`), and cleans them up on `ray down`.
- **Cross-process cluster discovery:** Encodes cluster identity, node role, Ray user node type, and launch-config hash directly in Runcrate instance names so laptops and head-node autoscalers stay in sync without cross-cluster collisions.
- **Safe credential handling:** Refuses plaintext `provider.api_key` in YAML (so Ray never caches secrets world-readable under `/tmp`), strips API, machine (`/etc/runcrate`), and SSH key mounts from `~/ray_bootstrap_config.yaml`, and delivers `RC_RAY_API_KEY` exclusively to the head node via Runcrate's encrypted launch environment (and ephemeral `0600` `--env-file` in Docker mode).

## Installation

```bash
pip install runcrate-ray "ray[default]"
```

## Authentication

Create an API key in the [Runcrate dashboard](https://www.runcrate.ai/dashboard/api-keys), then configure it in either of two ways:

```bash
# Option 1: key file
mkdir -p ~/.runcrate
chmod 700 ~/.runcrate
printf '%s\n' 'rc_live_...' > ~/.runcrate/api_key
chmod 600 ~/.runcrate/api_key

# Option 2: environment variable
export RUNCRATE_API_KEY="rc_live_..."
```

On head node creation (when `sync_api_key: true`, the default), `runcrate-ray` sends your API key strictly to the head node via Runcrate's encrypted launch environment (`RC_RAY_API_KEY`) so the head-node autoscaler can launch and terminate workers without ever exposing credentials in `~/ray_bootstrap_config.yaml` or on worker nodes.

## Quickstart

Save `cluster.yaml` (see [examples/cluster-minimal.yaml](https://github.com/runcrateai/runcrate-ray/blob/main/examples/cluster-minimal.yaml) and [examples/cluster-full.yaml](https://github.com/runcrateai/runcrate-ray/blob/main/examples/cluster-full.yaml)).

> **Version, template & network notes:**
> - Pin `PYTHON_VERSION` and `RAY_VERSION` below to match your local Ray installation so workers on heterogeneous hosts always pass Ray's strict Python/Ray version check (or set `RAY_DEFAULT_PYTHON_VERSION_MATCH_LEVEL=minor` if minor-only matching is preferred).
> - The isolated `/opt/runcrate-ray-venv` recipe below is designed for the default `ubuntu-devbox` image. If you select a Runcrate ML template (`template: ubuntu-train` or `template: ubuntu-inference`) and want its preinstalled PyTorch/Transformers/vLLM packages, wait for `runcrate-python.service` (`if [ -f /etc/systemd/system/runcrate-python.service ]; then systemctl start runcrate-python.service; fi`) and install `ray[default]` + `runcrate-ray` into system `python3` (`uv pip install --python "$(command -v python3)" -q "ray[default]==$RAY_VERSION" runcrate-ray`, invoking `ray` directly in `head_start_ray_commands` / `worker_start_ray_commands`). Note that multi-node ML template clusters using system `python3` should pin homogeneous offers (or use a Docker image or pinned Python venv), because system `python3` minor versions can vary across Ubuntu releases.
> - Ray requires explicit top-level `file_mounts`, `cluster_synced_files`, `initialization_commands`, `setup_commands`, `head_setup_commands`, and `worker_setup_commands` keys for `provider.type: external` configs.
> - Multi-node clusters require non-port-mapped direct-IP VMs (`select_from_catalog: true` and `allow_port_mapped: false`, the defaults) with `CAP_NET_ADMIN` so `initialization_commands` can alias `$RUNCRATE_NODE_IP/32` onto `lo`. Port-mapped containers and tunnel-mode VMs are for single-node use only (`runcrate-ray` omits `RUNCRATE_NODE_IP` and excludes their shared host/gateway IPs from firewall rules automatically).
> - For defense-in-depth alongside IP-scoped firewall rules on public-IP clusters, Ray 2.50+ supports `auth_mode: token` via `~/.ray/auth_token` (preserved automatically by `runcrate-ray`).

```yaml
cluster_name: my-runcrate-ray

max_workers: 4
upscaling_speed: 1.0
idle_timeout_minutes: 5

provider:
  type: external
  module: runcrate_ray.RuncrateNodeProvider
  # Optional: omit to pick the lowest-cost region automatically
  # region: us-east
  manage_firewall: true

auth:
  ssh_user: root

head_node_type: ray_head

available_node_types:
  ray_head:
    resources: {}
    node_config:
      gpu_type: L40S
      gpu_count: 1
      max_hourly_rate: 1.50
  gpu_worker:
    min_workers: 0
    max_workers: 4
    resources: {}
    node_config:
      gpu_type: H100
      gpu_count: 1

file_mounts: {}
cluster_synced_files: []
file_mounts_sync_continuously: false

initialization_commands:
  # On 1:1 NAT VMs, alias the instance public IP onto lo so Ray agents can bind
  # and local GCS clients avoid NAT hairpinning.
  - >-
    if [ -n "${RUNCRATE_NODE_IP:-}" ] && command -v ip >/dev/null 2>&1 && ! ip -o addr show | grep -Fq " ${RUNCRATE_NODE_IP}/"; then
      ip addr replace "${RUNCRATE_NODE_IP}/32" dev lo ||
      echo "WARNING: could not alias ${RUNCRATE_NODE_IP}/32 onto lo (missing NET_ADMIN); falling back to local NIC IP" >&2;
    fi

setup_commands:
  # Pin Python and Ray versions in an isolated venv (for ubuntu-devbox) so heterogeneous hosts
  # always pass Ray's version check without colliding with Runcrate boot setup.
  - >-
    set -euo pipefail;
    export PATH="/root/.local/bin:$PATH";
    PYTHON_VERSION="${PYTHON_VERSION:-3.11.11}";
    RAY_VERSION="${RAY_VERSION:-2.61.0}";
    if command -v uv >/dev/null 2>&1; then
      [ -x /opt/runcrate-ray-venv/bin/python ] || uv venv --python "$PYTHON_VERSION" /opt/runcrate-ray-venv;
      uv pip install --python /opt/runcrate-ray-venv/bin/python -q "ray[default]==$RAY_VERSION" runcrate-ray;
    else
      [ -x /opt/runcrate-ray-venv/bin/python ] || python3 -m venv --system-site-packages /opt/runcrate-ray-venv;
      /opt/runcrate-ray-venv/bin/pip install -q "ray[default]==$RAY_VERSION" runcrate-ray;
    fi;
    ln -sf /opt/runcrate-ray-venv/bin/ray /usr/local/bin/ray;
    ln -sf /opt/runcrate-ray-venv/bin/python /usr/local/bin/python;
    printf 'export PATH="/opt/runcrate-ray-venv/bin:$PATH"\n' > /etc/profile.d/runcrate-ray-venv.sh

head_setup_commands: []
worker_setup_commands: []

head_start_ray_commands:
  - /opt/runcrate-ray-venv/bin/ray stop
  - >-
    NODE_IP="$(hostname -I | awk '{print $1}')";
    if [ -n "${RUNCRATE_NODE_IP:-}" ] && command -v ip >/dev/null 2>&1 && ip -o addr show | grep -Fq " ${RUNCRATE_NODE_IP}/"; then
      NODE_IP="$RUNCRATE_NODE_IP";
    fi;
    ulimit -n 65536;
    /opt/runcrate-ray-venv/bin/ray start --head
    --node-ip-address="$NODE_IP"
    --port=6379
    --node-manager-port=6380
    --object-manager-port=6381
    --dashboard-agent-grpc-port=6382
    --runtime-env-agent-port=6383
    --metrics-export-port=6384
    --dashboard-agent-listen-port=6385
    --min-worker-port=23000
    --max-worker-port=23999
    --dashboard-host=127.0.0.1
    --dashboard-port=8265
    --autoscaling-config=~/ray_bootstrap_config.yaml

worker_start_ray_commands:
  - /opt/runcrate-ray-venv/bin/ray stop
  - >-
    for _ in $(seq 1 60); do
      timeout 2 bash -c 'exec 3<>/dev/tcp/"$1"/6379' _ "$RAY_HEAD_IP" 2>/dev/null && break;
      sleep 1;
    done;
    NODE_IP="$(hostname -I | awk '{print $1}')";
    if [ -n "${RUNCRATE_NODE_IP:-}" ] && command -v ip >/dev/null 2>&1 && ip -o addr show | grep -Fq " ${RUNCRATE_NODE_IP}/"; then
      NODE_IP="$RUNCRATE_NODE_IP";
    fi;
    ulimit -n 65536;
    /opt/runcrate-ray-venv/bin/ray start
    --address="$RAY_HEAD_IP:6379"
    --node-ip-address="$NODE_IP"
    --node-manager-port=6380
    --object-manager-port=6381
    --dashboard-agent-grpc-port=6382
    --runtime-env-agent-port=6383
    --metrics-export-port=6384
    --dashboard-agent-listen-port=6385
    --min-worker-port=23000
    --max-worker-port=23999
```

Launch, inspect, submit, and tear down:

```bash
ray up -y cluster.yaml
ray exec cluster.yaml 'ray status'
ray submit cluster.yaml train.py
ray dashboard cluster.yaml   # tunnels 127.0.0.1:8265 over SSH
ray down -y cluster.yaml
```

## Configuration Reference

### `provider` fields

| Field | Default | Description |
| --- | --- | --- |
| `type` | `"external"` | Required by Ray for external node providers. |
| `module` | `"runcrate_ray.RuncrateNodeProvider"` | Python import path to the provider class. |
| `region` | unset (omit) | Optional default Runcrate region code (for example `us-east`). Omit to select across all regions; do not set `null`. |
| `api_url` | `"https://www.runcrate.ai/api/v1"` | Runcrate v1 API base URL (also reads `RUNCRATE_API_URL`). |
| `api_key_file` | `"~/.runcrate/api_key"` | Path to API key file (used if `RUNCRATE_API_KEY` is unset). |
| `ssh_key_id` | auto | Existing Runcrate SSH key ID (requires setting the matching `auth.ssh_private_key`). If omitted, `bootstrap_config` registers your local key automatically. |
| `manage_firewall` | `true` | Automatically maintain cluster-IP-scoped TCP rules for ports `6379-6385` and `23000-23999`. Requires workspace owner/admin role; falls back with a warning on 403. |
| `firewall_ports` | `[[6379, 6385], [23000, 23999]]` | Custom TCP port ranges to open between cluster members (Runcrate reserves `7681`, `10010`, `10011`, `25443`; `runcrate-ray` additionally forbids `22` so cluster rules never modify SSH access). |
| `firewall_extra_sources` | `[]` | Additional strict IPv4/IPv6 CIDR sources allowed on managed Ray firewall rules. |
| `max_hourly_rate` | unset (omit) | Optional hard USD/hr ceiling enforced across all launch modes (catalog selection, `eea_only`, and pinned slugs). |
| `select_from_catalog` | `true` | Rank live offers from `/api/v1/instances/types` before launching (stays active for `eea_only: true`; bypassed when `instance_type_id` is pinned). Setting `false` delegates offer selection to Runcrate and does not enforce client-side filters (`allow_port_mapped`, `allow_minimum_billed`, `cpu_cores`, `memory`, `storage`, though `storage` is still forwarded for resizable root disks). |
| `include_community` | `false` | Allow community hosts in addition to datacenter GPUs. |
| `include_spot` | `false` | Allow reclaimable spot instances. |
| `allow_port_mapped` | `false` | Allow container/port-mapped offers during catalog auto-selection (single-node clusters only; multi-node clusters require non-port-mapped VMs). |
| `allow_minimum_billed` | `false` | Allow offers with a minimum paid window during catalog auto-selection. |
| `eea_only` | `false` | Restrict launches to hosts registered in the European Economic Area (enforced in both catalog selection and server-side RIR checks). |
| `sync_api_key` | `true` | Propagate API credentials to the head node via Runcrate's encrypted launch environment so the autoscaler can scale workers. |
| `wait_for_runcrate_ready` | `true` | Gate Ray's SSH readiness probe on Runcrate VM setup completion and head secrets delivery. |
| `ensure_remote_rsync` | `true` | Automatically install `rsync` on minimal images before `ray rsync-up` / `ray rsync-down`. |
| `status_poll_interval` | `5.0` | Minimum seconds between `GET /instances/{id}/status` refreshes per node. |
| `api_timeout` | `30.0` | HTTP timeout (seconds) for standard read/control API calls. |
| `launch_timeout` | `125.0` | HTTP timeout (seconds) for `POST /instances` and `DELETE /instances/{id}`. |

### `node_config` fields (per entry in `available_node_types`)

| Field | Description |
| --- | --- |
| `gpu_type` | Target GPU model (for example `H100`, `H200`, `B200`, `L40S`, `A100_80G`, `RTXPro6000`, `MI300X`). Required unless `instance_type_id` is set. |
| `gpu_count` | Number of GPUs per node (`1`, `2`, `4`, or `8`). |
| `instance_type_id` | Exact offer slug from `GET /api/v1/instances/types` (skips automatic offer matching). |
| `region` | Per-node-type region override. |
| `ssh_key_id` | Per-node-type Runcrate SSH key ID override. |
| `max_hourly_rate` | Per-node-type hard USD/hr cap. |
| `expected_hourly_rate` | Reject launch with HTTP 409 if the live rate rises more than 2% above this value. |
| `cpu_cores`, `memory`, `storage` | Minimum CPU cores, memory (GB), and disk (GB) filters (`storage` is also forwarded for resizable root disks). |
| `storage_id` | Runcrate storage volume ID to attach at `/workspace` (attach only to a single-instance node type such as `ray_head`, since one live instance may claim a volume at a time). |
| `template` | Optional Runcrate template ID (for `ubuntu-train` / `ubuntu-inference`, wait on `runcrate-python.service` and install Ray into system `python3` instead of an isolated venv). |
| `env_vars` | Environment variables (`dict` or `[{"key": ..., "value": ...}]`) delivered encrypted at boot (keys starting with `RUNCRATE_` are reserved). |
| `startup_commands` | Optional shell commands run during instance boot. |
| `launch_script` | Optional custom boot script forwarded to Runcrate. |
| `max_runtime_minutes` | Hard runtime limit before automatic shutdown. |
| `idle_shutdown_minutes` | Idle GPU auto-shutdown threshold in minutes (recommended for worker nodes; avoid on `ray_head` when orchestrating detached worker jobs). |
| `auto_stop_action` | Action when runtime/idle limit fires (`terminate` or `pause`; `pause` requires `storage_id`). |

## Development

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
uv run pytest
uv run ruff check src tests
uv run mypy src
```

## License

MIT
