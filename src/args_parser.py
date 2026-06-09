import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Args for ex4: Functional Magnetic Resonance Imaging (fMRI)',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('--dicom_fp',
                        type=str,
                        default='',  # TODO: change to the data's RELATIVE PATH
                        help='Path to the DICOM data folder')

    parser.add_argument('--plot_trial_no',
                        type=int,
                        default=0,
                        help='Timepoint (sample index) to use for cuts view')

    parser.add_argument('--axial_slice_no',
                        type=int,
                        default=15,
                        help='Axial slice index for cuts view')

    parser.add_argument('--sagittal_slice_no',
                        type=int,
                        default=37,
                        help='Column index for sagittal cut')

    parser.add_argument('--coronal_slice_no',
                        type=int,
                        default=45,
                        help='Row index for coronal cut')

    parser.add_argument('--movie_fps',
                        type=int,
                        default=20,
                        help='Frames per second for the axial slice movie')

    parser.add_argument('--hem_delay',
                        type=float,
                        default=4.0,
                        help='Hemodynamic delay [sec]')

    parser.add_argument('--start_len',
                        type=float,
                        default=10.0,
                        help='Rest duration at the start of the experiment [sec]')

    parser.add_argument('--stim_len',
                        type=float,
                        default=14.0,
                        help='Total length of each trial [sec]')

    parser.add_argument('--stim_on_len',
                        type=float,
                        default=8.0,
                        help='Stimulation duration within each trial [sec]')

    # HRF parameters
    parser.add_argument('--tau',
                        type=float,
                        default=0.5,
                        help='Time constant tau for the gamma-HRF kernel')

    parser.add_argument('--n',
                        type=int,
                        default=3,
                        help='Shape parameter n for the gamma-HRF kernel (3 or 4)')

    # Correlation threshold
    parser.add_argument('--corr_thresh',
                        type=float,
                        default=0.3,
                        help='Correlation threshold TH for painting voxels in the correlation figure')

    return parser.parse_args()
