#!/usr/bin/env bash
# fetch.sh — Загрузка данных для темы 1 (w1-hab)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NHANES_DIR="${SCRIPT_DIR}/raw/nhanes"
mkdir -p "${NHANES_DIR}"

BASE_URL="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"
FILES=("P_DEMO" "P_BMX" "P_BPXO" "P_SLQ" "P_DPQ" "P_PAQ" "P_DR1TOT")

echo "=== Загрузка датасетов NHANES (CDC 2017-2020) ==="
for f in "${FILES[@]}"; do
    TARGET="${NHANES_DIR}/${f}.xpt"
    if [ ! -f "${TARGET}" ] || [ ! -s "${TARGET}" ]; then
        echo "Загрузка ${f}.xpt..."
        curl -k -s -f -L "${BASE_URL}/${f}.xpt" -o "${TARGET}"
        echo "  Сохранено: ${f}.xpt"
    else
        echo "  Уже существует: ${f}.xpt"
    fi
done

echo "Все файлы NHANES успешно загружены."
