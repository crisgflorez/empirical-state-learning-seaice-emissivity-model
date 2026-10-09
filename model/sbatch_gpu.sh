#!/bin/bash

###################################
# change here to submit the job
###################################
#SBATCH --qos=ng #gf
#SBATCH --time=28:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=8GB
#SBATCH --gpus=1
#SBATCH --job-name=seaice_gpu25epochs
#SBATCH -o /perm/dnk8355/paper2026/outputs_training/sbatchlogs/seaice_gpu_exp2_METOPBandC_25epochs_save_corrected.out
#SBATCH -e /perm/dnk8355/paper2026/outputs_training/sbatchlogs/seaice_gpu_exp2_METOPBandC_25epochs_save_corrected.err

module load python3/may23

sourcePath=/home/dnk8355/EUMETSAT_fellowship/empirical-state-learning-seaice-emissivity-model/model
pyScript=seaice_training.py

echo "starting ${pyScript} ...."
python3 ${sourcePath}/${pyScript} \
  --data /perm/dnk8355/paper2026/netcdf_1april2024_31march2026 \
  --sensors METOP-B METOP-C \
  --output /perm/dnk8355/paper2026/outputs_training/exp2_METOPBandC_save_corrected \
  --tag 1april2024_31march2026_bg_emis07_with_losses_adjusted_obs_errors_bg_biasice0_ocean0_bg_bias_err1_7neurons_update_false_sic0_002_newimplementation_in_emisNN_with_angle_and_zenith_25epochs_sbatch_python3_10 \
  --nepochs 25 \
  --initial_seaice 'ifs_seaice_initials_METOP-B_&_METOP-C_1apr2024_31march2026_without_land_without_nans.nc' \
  --initial_tsfc 'ifs_tsfc_METOP-B_&_METOP-C_1apr2024_31march2026_dailyx_without_land.nc' \
  --reproducible \
  --zenith_as_predictor\
  # --trainonly 
  # --pretrained_model #activate only if i want to use a pretrained model

