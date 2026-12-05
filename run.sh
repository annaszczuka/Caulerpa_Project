#!/bin/bash
set -e

# Initialize Conda
source "$(conda info --base)/etc/profile.d/conda.sh"

# Activate environment
conda activate caulerpa

# Verify environment
echo "Active Conda environment: $CONDA_DEFAULT_ENV"

if [ "$CONDA_DEFAULT_ENV" != "caulerpa" ]; then
    echo "ERROR: Conda environment activation failed."
    exit 1
fi

# Navigate to project directory
cd /home/morph/Projects/leaf_project

# Verify PyTorch and CUDA
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"

# Run V5 training
#python train.py \
#    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
#    --version 5 \
#    --output-dir frozen_v5_model

#python train.py \
#    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
#    --version 6 \
#    --output-dir frozen_v6_model

#python train.py \
#    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
#    --version 6 \
#    --augmentation basic \
#    --output-dir frozen_v7a_basic_aug
#
#python train.py \
#    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
#    --version 6 \
#    --augmentation morphology \
#    --output-dir frozen_v7b_morphology_aug

#python train.py \
#    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
#    --version 6 \
#    --augmentation basic \
#    --output-dir frozen_v7a_basic_aug
#
#python train.py \
#    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
#    --version 6 \
#    --augmentation morphology \
#    --output-dir frozen_v7b_morphology_aug


#
#python train.py \
#    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
#    --version 6 \
#    --augmentation basic \
#    --crop-probability 0.0 \
#    --output-dir frozen_basic_v6

#python train.py \
#    --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset \
#    --version 6 \
#    --augmentation morphology \
#    --crop-probability 0.5 \
#    --output-dir frozen_morphology_new_version_v6

#!/bin/bash

#set -e
#
#DATA="/home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset"
#
#VERSION=6
#
#run_experiment() {
#    EXPERIMENT=$1
#
#    OUTPUT_DIR="frozen_v${VERSION}_crop_experiment_${EXPERIMENT}"
#
#    echo "=========================================="
#    echo "Running Experiment ${EXPERIMENT}"
#    echo "Model: V${VERSION}"
#    echo "Output: ${OUTPUT_DIR}"
#    echo "=========================================="
#
#    python train.py \
#        --data-root "$DATA" \
#        --version "$VERSION" \
#        --augmentation morphology \
#        --experiment "$EXPERIMENT" \
#        --output-dir "$OUTPUT_DIR"
#
#    echo "Finished Experiment ${EXPERIMENT}"
#}
#
#run_experiment A
#run_experiment B
#run_experiment C
#
#echo "All crop experiments completed!"

#!/bin/bash
set -e

DATA="/home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset"

VERSION=6

run_experiment() {
    EXPERIMENT=$1

    OUTPUT_DIR="frozen_v${VERSION}_crop_experiment_${EXPERIMENT}_again"

    echo "=========================================="
    echo "Running Experiment ${EXPERIMENT}"
    echo "Model: V${VERSION}"
    echo "Output: ${OUTPUT_DIR}"
    echo "=========================================="

    python train.py \
        --data-root "$DATA" \
        --version "$VERSION" \
        --augmentation morphology \
        --experiment "$EXPERIMENT" \
        --output-dir "$OUTPUT_DIR"

    echo "Finished Experiment ${EXPERIMENT}"
}

python train.py --data-root /home/morph/Projects/leaf_project/data/WELLS_ACTUAL_DATA/coco_newdataset     --version 3     --augmentation morphology     --experiment A0     --output-dir frozen_v3_crop_experiment_A0_again


#run_experiment A0
#run_experiment D
#run_experiment E
#run_experiment F
#run_experiment G
#
#echo "=========================================="
#echo "All crop experiments completed!"
#echo "=========================================="
