#!/usr/bin/env bash
# One band-structure calculation per array task, one task per subdirectory of
# PARENT_DIR. Set --array=1-<number of subdirectories>, then submit with:
#   sbatch band_structure_slurm.sh /path/to/your/structures/folder [STRUCTURE_FILENAME] [OUTPUT_FILENAME]
#SBATCH --job-name=band-structure
#SBATCH --array=1-100
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --account=your_account
#SBATCH --partition=your_partition
set -euo pipefail

# Under sbatch the script runs from a spool copy: point this to the folder
# holding band_structure_single_task.py if SLURM_SUBMIT_DIR is not it.
SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}

PARENT_DIR=${1:?Usage: $0 PARENT_DIR [STRUCTURE_FILENAME] [OUTPUT_FILENAME]}
STRUCTURE_FILENAME=${2:-POSCAR}
OUTPUT_FILENAME=${3:-band_data.h5}

mapfile -t CASE_DIRS < <(find "$PARENT_DIR" -mindepth 1 -maxdepth 1 -type d | sort)

if [[ ${#CASE_DIRS[@]} -eq 0 ]]; then
  echo "No case directories found under: $PARENT_DIR" >&2
  exit 1
fi

if [[ -z ${SLURM_ARRAY_TASK_ID:-} ]]; then
  echo "SLURM_ARRAY_TASK_ID is not set. Submit this script as a Slurm array job." >&2
  exit 1
fi

TASK_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
if (( TASK_INDEX < 0 || TASK_INDEX >= ${#CASE_DIRS[@]} )); then
  echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID is out of range for ${#CASE_DIRS[@]} case directories." >&2
  exit 1
fi

CASE_DIR=${CASE_DIRS[$TASK_INDEX]}

# Models trained on Delta H = H - H0: add "--add-h0" below, so that each case's
# hamiltonian0.h5 is added to its hamiltonian.h5.
python "$SCRIPT_DIR/band_structure_single_task.py" "$CASE_DIR" \
  --structure-filename "$STRUCTURE_FILENAME" \
  --output-filename "$OUTPUT_FILENAME"
