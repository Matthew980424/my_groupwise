import os.path
import numpy as np
from collections import defaultdict
from numpy import ndarray, dtype, float64
from typing import List, Any
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mutual_info_score
from scipy.ndimage import sobel, gaussian_filter
from scipy.stats import entropy, chi2, median_abs_deviation

class DWIRegistration:
    """
    4D DWI Registration using Local-Rigid Alignment (LRA) method from:
    Ragheb et al. "The Accuracy of ADC Measurements in Liver Is Improved by a Tailored and
    Computationally Efficient Local-Rigid Registration Algorithm" (PLOS ONE 2015)
    """

    def __init__(self, use_xy_shift: bool, score_type: str, max_shift: int = 3, adjacent_slices: int = 2):
        """
               Initialize the registration processor.

               Args:
                   use_xy_shift: Whether to use xyz shift or only z shift
                   ref_mode: Reference mode. 'groupwise' for groupwise registered reference; 'unfixed' for unfixed reference; 'fixed' for fixed reference
                   max_shift: Maximum expected pixel shift (default 3 as in paper)
                   adjacent_slices: Number of adjacent slices to consider (default 2 as in paper)
               """
        self.max_shift = max_shift
        self.adjacent_slices = adjacent_slices
        self.use_xy_shift = use_xy_shift
        self.score_type = score_type
        self.ref_slices = None  # Reference slices
        self.ref_slices_before_avg = []  # Groupwise Registration Results
        self.z_loc = adjacent_slices  # Determine the location of reference slices, to exclude xy shift of ref slice

    def compute_gradient_patch(self, image, roi, dy=0, dx=0):
        """Extract a patch of gradient magnitudes from a given (x, y) in the image."""
        gx = sobel(image, axis=0)
        gy = sobel(image, axis=1)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        shifted_grad = np.roll(grad_mag, (dy, dx), axis=(0, 1))
        patch = shifted_grad * roi
        return patch


    def compute_magnitude_patch(self, image, roi, dy=0, dx=0):
        """Extract a patch of magnitudes from a given (x, y) in the image."""
        shifted_img = np.roll(image, (dy, dx), axis=(0, 1))
        patch = shifted_img * roi
        return patch


    def non_local_means(self, patch1, patch2, sigma=10.0, eps=1e-8):
        """Compute the chi-squared cost for two patches using the statistical formulation."""
        A = np.sum(patch1 ** 2)
        B = np.sum(patch2 ** 2)
        C = np.sum(patch1 * patch2)

        if A < eps or B < eps:
            return np.inf, 0.0  # avoid division by zero

        gamma = np.sqrt(B / A)
        chi2_val = (gamma ** 2 * A + B - 2 * gamma * C) / (sigma ** 2 * (1 + gamma ** 2))
        p_value = chi2.sf(chi2_val, df=patch1.size - 1)
        score = chi2_val if self.score_type == 'chi2_cost' else p_value
        return score  # chi2_val, p_value


    def sum_of_gradient(self, ref_patch: np.ndarray, target_patch: np.ndarray) -> float:
        """Compute matching cost between patches (Eqs 1-6 in paper)."""
        I = ref_patch.flatten()
        J = target_patch.flatten()
        C = np.sum(I * J)
        return C


    def correlation_coefficient(self, img1, img2):
        """
        Computes the normalized correlation coefficient between two 2D images.

        Parameters:
            img1 (np.ndarray): First image (2D array).
            img2 (np.ndarray): Second image (2D array).

        Returns:
            float: Normalized correlation coefficient.
        """
        # Ensure input arrays have the same shape
        if img1.shape != img2.shape:
            raise ValueError("Input images must have the same dimensions")

        # Flatten the images to 1D arrays
        img1_flat = img1.flatten()
        img2_flat = img2.flatten()

        # Subtract mean
        img1_mean = img1_flat - np.mean(img1_flat)
        img2_mean = img2_flat - np.mean(img2_flat)

        # Compute normalized correlation coefficient
        numerator = np.sum(img1_mean * img2_mean)
        denominator = np.sqrt(np.sum(img1_mean ** 2) * np.sum(img2_mean ** 2))

        # Avoid division by zero
        if denominator == 0:
            return 0.0

        return numerator / denominator


    def structural_similarity(self, image1: np.ndarray, image2: np.ndarray) -> float:
        # Convert to float64
        image1 = image1.astype(np.float64)
        image2 = image2.astype(np.float64)

        # Normalize intensity values
        image1 = (image1 - image1.min()) / (image1.max() - image1.min())
        image2 = (image2 - image2.min()) / (image2.max() - image2.min())

        # Calculate SSIM
        similarity_index, _ = ssim(image1, image2, full=True, data_range=image2.max() - image2.min())
        return similarity_index


    def mutual_information(self, image1: np.ndarray, image2: np.ndarray, bins=256) -> float:
        """
        Calculate Normalized Mutual Information (NMI) between two 2D images.

        Parameters:
            image1 (ndarray): First 2D image.
            image2 (ndarray): Second 2D image.
            bins (int): Number of bins for histogram (default: 256 for 8-bit images).

        Returns:
            float: NMI value between 0 (no mutual info) and 1 (perfect alignment).
        """
        # Flatten the images to 1D arrays
        hist_2d, _, _ = np.histogram2d(
            image1.ravel(),
            image2.ravel(),
            bins=bins
        )

        # Calculate joint and marginal probabilities
        pxy = hist_2d / np.sum(hist_2d)  # Joint probability
        px = np.sum(pxy, axis=1)  # Marginal probability for image1
        py = np.sum(pxy, axis=0)  # Marginal probability for image2

        # Calculate Mutual Information (MI)
        mi = mutual_info_score(None, None, contingency=hist_2d)

        # Calculate Entropies
        hx = entropy(px)
        hy = entropy(py)

        # Normalized Mutual Information (NMI)
        nmi = 2 * mi / (hx + hy)

        return nmi

    def compute_patch_match_scores(self, reference_image: ndarray, target_volume: List[np.ndarray], mask,
                                   use_xy_shift=True, score_type='sum_of_grad') -> List[tuple]:
        """
        Compare reference patches against corresponding target patches and return best match.

        Args:
            reference_image: Reference 2D slice in shape (Y,X)
            target_volume: List of repeated acquisitions for corresponding slice and adjacent slices
            sigma: constant in calculating chi2_cost
            filter_sigma: Gaussian filter sigma

        Returns:
            List of tuples: [(dz, dy, dx, score), ...] or [(dz, score), ...] for top n matches
        """
        max_shift = self.max_shift
        num_slices = np.shape(target_volume)[0]
        scores_out = []

        # Compute all reference patches upfront
        ref_patch = self.compute_gradient_patch(reference_image, mask)

        if use_xy_shift:
            for dz in range(num_slices):
                scores = []
                for dy in range(-max_shift, max_shift + 1):
                    for dx in range(-max_shift, max_shift + 1):
                        target_image = target_volume[dz]

                        # Compute matching score
                        if score_type == "cc":
                            tgt_patch = self.compute_gradient_patch(target_image, mask, dy, dx)
                            score = self.correlation_coefficient(ref_patch, tgt_patch)  # Compute matching score
                        elif score_type == "ssim":
                            tgt_patch = self.compute_gradient_patch(target_image, mask, dy, dx)
                            score = self.structural_similarity(ref_patch, tgt_patch)
                        elif score_type == "nmi":
                            tgt_patch = self.compute_gradient_patch(target_image, mask, dy, dx)
                            score = self.mutual_information(ref_patch, tgt_patch)
                        elif score_type == "chi2_cost":
                            tgt_patch = self.compute_gradient_patch(target_image, mask, dy, dx)
                            score = self.non_local_means(ref_patch, tgt_patch)
                        elif score_type == "sum_of_grad":
                            tgt_patch = self.compute_gradient_patch(target_image, mask, dy, dx)
                            score = self.sum_of_gradient(ref_patch, tgt_patch)
                        else:
                            raise ValueError("sort_mode must be in {'cc', 'ssim', 'nmi', 'chi2_cost', 'sum_of_grad'}")

                        scores.append((dz, dy, dx, score))

                scores.sort(key=lambda x: x[3], reverse=(self.score_type != 'chi2_cost'))
                scores_out.append(scores[0])  # Use the best match xy shift
        else:
            for dz in range(num_slices):
                target_image = target_volume[dz]

                # Compute matching score
                if score_type == "cc":
                    tgt_patch = self.compute_gradient_patch(target_image, mask)
                    score = self.correlation_coefficient(ref_patch, tgt_patch)  # Compute matching score
                elif score_type == "ssim":
                    tgt_patch = self.compute_gradient_patch(target_image, mask)
                    score = self.structural_similarity(ref_patch, tgt_patch)
                elif score_type == "nmi":
                    tgt_patch = self.compute_gradient_patch(target_image, mask)
                    score = self.mutual_information(ref_patch, tgt_patch)
                elif score_type == "chi2_cost":
                    tgt_patch = self.compute_gradient_patch(target_image, mask)
                    score = self.non_local_means(ref_patch, tgt_patch)
                elif score_type == "sum_of_grad":
                    tgt_patch = self.compute_gradient_patch(target_image, mask)
                    score = self.sum_of_gradient(ref_patch, tgt_patch)
                else:
                    raise ValueError("sort_mode must be in {'cc', 'ssim', 'nmi', 'chi2_cost', 'sum_of_grad'}")

                scores_out.append((dz, score))

        return scores_out  # [:num_averages]

    def local_rigid_alignment(self, reference_slice: np.ndarray, repeats_slices: List[np.ndarray], mask):
        """
        Align repeated acquisitions for a single slice position.

        Args:
            reference_slice: Reference slice (from lowest b-value)
            repeats_slices: List of the specified slice and adjacent slices, [slice][X,Y]
            mask_2D: 2D mask

        Returns:
            List of aligned repeats
        """

        if mask.all() == 0:
            scores = [(0,0,0,0) if self.use_xy_shift else (0,0)]
        else:
            scores = self.compute_patch_match_scores(reference_slice, repeats_slices, mask, score_type='sum_of_grad')

        # Sort scores (lowest first for chi2_cost, highest first for others)
        if self.use_xy_shift:
            scores.sort(key=lambda x: x[3], reverse=(self.score_type != 'chi2_cost'))

            dz, dy, dx, score = scores[0]
            repeat = repeats_slices[dz]
            aligned = np.roll(repeat, (dy, dx), axis=(0, 1))
        else:
            scores.sort(key=lambda x: x[1], reverse=(self.score_type != 'chi2_cost'))

            dz, score = scores[0]
            aligned = repeats_slices[dz]

        return scores, aligned

    def correct_dz_scores(self, scores, z: int):
        """
        Correct dz values from range(0, 2 * zRange + 1) to range(-zRange, zRange + 1).
        Note the shifts in the first and last few slices

        Parameters:
        - z: slice number

        Return:
        - corrected_scores: list of tuples
        """

        if len(scores) > 0:
            tuple_len = len(scores[0])
        else:
            return []

        z_range = self.adjacent_slices

        if tuple_len == 4: # matching result with xy shift
            if z < z_range + 1:
                corrected_scores = [(dz - z, dy, dx, score) for (dz, dy, dx, score) in scores]
            else:
                corrected_scores = [(dz - z_range, dy, dx, score) for (dz, dy, dx, score) in scores]
        elif tuple_len == 2: # matching result with xy shift
            if z < z_range + 1:
                corrected_scores = [(dz - z, score) for (dz, score) in scores]
            else:
                corrected_scores = [(dz - z_range, score) for (dz, score) in scores]
        else:
            raise ValueError('Check tuple length. Should be 4 or 2.')

        return corrected_scores

    def process_4d_dwi_lra(self, dwi_data: np.ndarray, mask: np.ndarray):
        """
        Process 4D DWI data [Y,X,Z,B] using Ragheb's LRA method (DOI:10.1371/journal.pone.0132554).

        Args:
            dwi_data: 4D numpy array containing DWI data
            mask: 3D numpy array containing mask of DWI data

        Returns:
            4D Trace map
        """
        dimX, dimY, dimZ, dimB = dwi_data.shape
        adjacent_slices = self.adjacent_slices

        # Initialize output arrays
        trace_lra = np.zeros((dimX, dimY, dimZ, dimB))
        match_result = defaultdict(lambda: {'scores': [], 'aligned_dwi': []})

        # Process each slice and direction
        ref_slices =  dwi_data[:, :, :, 0]
        for z in tqdm(range(dimZ), desc="Processing slices"):
            # Get reference slice (lowest b-value)
            ref_slice = ref_slices[:, :, z]

            # Determine the location of ref slice
            if z in range(adjacent_slices + 1):
                self.z_loc = z
            else:
                self.z_loc = adjacent_slices

            for b in range(dimB):
                # Process each b-value
                if b == 0:
                    trace_lra[:, :, z, b] = ref_slice
                else:
                    reps_slices = []
                    mask_2d = mask[:, :, z]
                    # Get all repeats for this b-value and direction
                    for s in range(-self.adjacent_slices, self.adjacent_slices + 1):
                        if s + z in range(dimZ):
                            reps_slices.append(dwi_data[:, :, z + s, b])

                    # Align repeats to reference
                    scores, aligned_lra = self.local_rigid_alignment(ref_slice, reps_slices, mask_2d)

                    # Store match results information
                    key = (b, z)
                    scores = self.correct_dz_scores(scores, z)
                    match_result[key]['scores'].extend(scores)
                    match_result[key]['aligned_dwi'] = aligned_lra

                    trace_lra[:, :, z, b] = aligned_lra

        return trace_lra, match_result