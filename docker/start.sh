#!/bin/bash
set -e  # Exit if any statement returns a non-zero status.

# Adapted from ai-toolkit / the runpod container-template start.sh.
# diffusion-pipe has no web UI, so this just sets up optional SSH (for RunPod-style
# pods) and then keeps the container alive so you can exec/ssh in and launch
# training manually with deepspeed.
# ref https://github.com/runpod/containers/blob/main/container-template/start.sh

# Set up SSH if a PUBLIC_KEY is provided (e.g. on RunPod).
setup_ssh() {
    if [[ $PUBLIC_KEY ]]; then
        echo "Setting up SSH..."
        mkdir -p ~/.ssh
        echo "$PUBLIC_KEY" >> ~/.ssh/authorized_keys
        chmod 700 -R ~/.ssh

        # DSA is intentionally omitted (removed/deprecated in modern OpenSSH).
        for keytype in rsa ecdsa ed25519; do
            if [ ! -f /etc/ssh/ssh_host_${keytype}_key ]; then
                ssh-keygen -t ${keytype} -f /etc/ssh/ssh_host_${keytype}_key -q -N ''
                echo "${keytype} key fingerprint:"
                ssh-keygen -lf /etc/ssh/ssh_host_${keytype}_key.pub
            fi
        done

        service ssh start

        echo "SSH host keys:"
        for key in /etc/ssh/*.pub; do
            echo "Key: $key"
            ssh-keygen -lf "$key"
        done
    fi
}

# Export env vars so they're available in non-login shells (e.g. SSH sessions).
export_env_vars() {
    echo "Exporting environment variables..."
    printenv | grep -E '^RUNPOD_|^PATH=|^_=' | awk -F = '{ print "export " $1 "=\"" $2 "\"" }' >> /etc/rp_environment
    echo 'source /etc/rp_environment' >> ~/.bashrc
}

echo "diffusion-pipe container started"

setup_ssh
export_env_vars

cat <<'EOF'

diffusion-pipe is ready. Example training launch:
  cd /app/diffusion-pipe
  NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 deepspeed --num_gpus=1 train.py --deepspeed \
      --config examples/main_example.toml

EOF

# Keep the container running for interactive/SSH use.
sleep infinity
