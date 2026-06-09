import os
import math
import numpy as np
import matplotlib.pyplot as plt
import pydicom
import cv2
from scipy.stats import zscore, pearsonr

from args_parser import parse_args

## ====================================================================
## ====================== Loading and Parameters ======================
## ====================================================================

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data')
dicom_fp = os.path.join(DATA_PATH, 'DICOM')

args = parse_args()

# Grid layout of slices within each image
nSliceRows = 5
nSliceCols = 6
n_slices = nSliceRows * nSliceCols  # Total number of slices per image (30)

# Experiment stimulus order
exp_order = [1, 3, 1, 2, 3, 2, 1, 1, 1, 3, 2, 1, 3, 3, 1, 2, 1, 2, 3, 2, 2, 3, 3, 2]




## ====================================================================
## ================ Q1A: Data Observation & Organization ==============
## ====================================================================

# Load DICOM file list and metadata
filenames = sorted([f for f in os.listdir(dicom_fp) if f.endswith('.dcm')])
dicom_info = pydicom.dcmread(os.path.join(dicom_fp, filenames[0]))  # metadata

TR = float(dicom_info.RepetitionTime) / 1000.0


## ====================================================================
## ======================= Q1B: Video View ============================
## ====================================================================



## ====================================================================
## ======================= Q1C: Cuts View =============================
## ====================================================================



## ====================================================================
## =========== Q2: Correlation with the Stimuli (Binary) ==============
## ====================================================================

binary_stim_vectors = []  # list of 3 arrays, one per condition


# --- Define the analysis function (reused for both binary and HRF vectors in Q3) ---

def analyze_stimulus_vector(stim_vectors, vector_type):
    """
    Compute and plot correlation analysis for each experimental condition.

    Parameters
    ----------
    stim_vectors : list of 3 arrays (length 180), one per condition
    vector_type  : str, 'binary vector' or 'HRF vector'
    """
    pass

analyze_stimulus_vector(binary_stim_vectors, 'binary vector')

## ====================================================================
## ============================= Q3: HRF ==============================
## ====================================================================

def hrf(t, tau, n):
    return None


hrf_kernel = np.array([hrf(t, args.tau, args.n) for t in np.arange(0, args.stim_len * 2, TR)])

hrf_stim_vectors = [] # list of 3 arrays, one per condition


analyze_stimulus_vector(hrf_stim_vectors, 'HRF vector')
