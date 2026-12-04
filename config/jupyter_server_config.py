import os

print("✅ SECURITY CHECK: Loading hardened config from repo/config...")

# 1. The Secret Key: Used by the server to decrypt incoming requests.
# NEVER commit this file to Git.
c.KernelManager.curve_server_secret = os.getenv(
    'JUPYTER_CURVE_SECRET_PATH',
    '/etc/jupyter/server.key'
)

# 2. The Public Key: Used by the orchestrator to encrypt requests.
c.KernelManager.curve_server_public_key = os.getenv(
    'JUPYTER_CURVE_PUBLIC_PATH',
    '/etc/jupyter/server.pub'
)
