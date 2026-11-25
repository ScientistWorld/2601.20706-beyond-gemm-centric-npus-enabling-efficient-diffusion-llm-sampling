#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# Nothing is fetched: the benchmark's logits are generated procedurally by
# eval/ (MXFP8-representable synthetic diffusion-LM logits), the machine model
# and the workload list (data/workloads.json, data/ISA.md) are tracked in git,
# and numpy is installed by environment/setup.sh.  The script only creates the
# gitignored download directory so the layout matches other environments.
set -e
cd /home/user
mkdir -p data/downloads
