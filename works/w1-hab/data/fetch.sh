
#!/usr/bin/env bash
# Download only reproducible public inputs. Run from any directory.
# Raw data stay untracked: see ../readme.md.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NHANES_DIR="${SCRIPT_DIR}/raw/nhanes"
mkdir -p "${NHANES_DIR}"

# NHANES 2017–March 2020 pre-pandemic cycle; every table is documented in
# data/PASSPORT.md and is joined only on SEQN.
BASE_URL="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"
FILES=(P_DEMO P_BMX P_BPXO P_SLQ P_DPQ P_PAQ P_DR1TOT)

for name in "${FILES[@]}"; do
  target="${NHANES_DIR}/${name}.xpt"
  if [[ -s "${target}" ]]; then
    printf 'already present: %s\n' "${target}"
  else
    printf 'download: %s\n' "${name}"
    curl --fail --location --silent --show-error \
      "${BASE_URL}/${name}.xpt" --output "${target}"
  fi
done

printf 'NHANES inputs are in %s\n' "${NHANES_DIR}"
