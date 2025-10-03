"""
Motion_correction_nifti_DWI_data.py
====================================
This module performs groupwise registrations between b values on nifti DWI data.
"""
# %%
# Load and write
import os
import time
import nibabel as nib
from DWI_groupwise_registration import iter_b_value_trace_registration
from DWI_local_rigid_alignment import DWIRegistration

# %%
# Set input data directory and filenames
start = time.time()
direction = 'axial'
dataset = 'Lever_RawData103'
projectfile = os.getcwd()
datafile = os.path.join('C:\\project\\dwi-motion-compensation-master\\Test_data', direction, dataset)
root = os.path.join(projectfile, direction, dataset)  # Leave to process test data or change to your data directory

img_data = 'DWI_FB1.nii'  # Filename of raw data
roi_data = 'DWI_semiauto_del.nii.gz'

imDWI_nifti = nib.load(os.path.join(datafile, img_data))
imROI_nifti = nib.load(os.path.join(datafile, roi_data))

imDWI = imDWI_nifti.get_fdata()
imROI = imROI_nifti.get_fdata()

# Create output dir
output_dir = os.path.join(root, "raw_motion_corrected_out/", "nra", "")
os.makedirs(output_dir, exist_ok=True)

# %% Register
# Non-rigid
dwi_registered, transforms = iter_b_value_trace_registration(imDWI, imROI, use_mask = False)

# # Rigid Alignment
# processor = DWIRegistration(use_xy_shift = True, score_type = 'sum_of_grad')
# dwi_registered, match_result = processor.process_4d_dwi_lra(imDWI, imROI)

# Timer
end = time.time()
elapsed = end - start
print(f"Total time elapsed: {elapsed:.2f} seconds")

minutes = int(elapsed // 60)
seconds = elapsed % 60
timer_path = os.path.join(output_dir, "elapsed_time.txt")
with open(timer_path, 'a') as f:  # 'w' overwrites, 'a' appends
    f.write(f"{minutes} minutes {seconds:2f} seconds\n")

# Save trace as nifti
output_img = nib.Nifti1Image(dwi_registered, imDWI_nifti.affine, imDWI_nifti.header)
filepath = os.path.join(output_dir, 'Registered_trace.nii')
nib.save(output_img, filepath)
print("done")