import numpy as np
import SimpleITK as sitk

def iter_b_value_trace_registration(trace_img, roi, use_mask = True):
    """
    Register higher b-values to b0

    Args:
        trace_img: NDARRAY trace volumes on each b value
        roi: NDARRAY roi volumes on each b value
        use_mask: use roi mask or register on whole volume

    returns:
        Registered DWI volume (ndarray) and transformation parameters (list)
    """

    dims = trace_img.shape
    registered = np.zeros(dims)
    transforms = []

    if dims != roi.shape:
        ValueError("Image and ROI dimensions do not match")

    num_b_values = dims[3]
    # Reference Volume
    fixed_vol = trace_img[:, :, :, 0]
    fixed_sitk = sitk.GetImageFromArray(fixed_vol)
    registered[:, :, :, 0] = fixed_vol

    for b in range(1,num_b_values):
        # Moving Volume
        moving_vol = trace_img[:,:,:,b]
        moving_sitk = sitk.GetImageFromArray(moving_vol)

        # Perform registration using Elastix
        transform = register_elastix(fixed_sitk, moving_sitk, roi, use_mask)
        transforms.append(transform)

        # Apply transformation
        registered[:, :, :, b] = sitk.GetArrayFromImage(apply_transform_sitk(moving_sitk, transform))

    return registered, transforms


def register_elastix(fixed_image, moving_image, roi, mask = True):
    # Check if images are identical
    fixed_array = sitk.GetArrayFromImage(fixed_image)
    moving_array = sitk.GetArrayFromImage(moving_image)

    if np.array_equal(fixed_array, moving_array):
        # Return identity transform in proper format
        identity_transform = sitk.ParameterMap()
        identity_transform["Transform"] = ["IdentityTransform"]
        identity_transform["FixedImageDimension"] = ["3"]
        identity_transform["MovingImageDimension"] = ["3"]
        return identity_transform

    # Setup Elastix
    elastixImageFilter = sitk.ElastixImageFilter()
    elastixImageFilter.SetFixedImage(fixed_image)
    elastixImageFilter.SetMovingImage(moving_image)

    # parameterMapVector = sitk.VectorOfParameterMap()
    # parameterMapVector.append(sitk.GetDefaultParameterMap("affine"))
    parameterMap = sitk.GetDefaultParameterMap('bspline', numberOfResolutions=2, finalGridSpacingInPhysicalUnits=64.0)
    parameterMap["MaximumNumberOfIterations"] = ["2000"]
    parameterMap["NumberOfSpatialSamples"] = ["3000"]
    parameterMap["NewSamplesEveryIteration"] = ["true"]
    parameterMap["Metric"] = ["AdvancedMattesMutualInformation"]
    parameterMap["ASGDParameterEstimationMethod"] = ["DisplacementDistribution"]
    # parameterMap["Optimizer"] = ["AdaptiveStochasticGradientDescent"]
    parameterMap["SP_alpha"] = ["0.6"]
    parameterMap["SP_A"] = ["50"]
    # parameterMap["FixedImageDimension"] = ["3"]
    # parameterMap["MovingImageDimension"] = ["3"]
    # parameterMapVector.append(parameterMap)
    # elastixImageFilter.SetParameterMap(parameterMapVector)

    if mask:
        # Create left side mask
        # fixed_mask = create_roi_mask(fixed_image, roi)
        mask_image = sitk.GetImageFromArray(roi)
        mask_image.CopyInformation(fixed_image)
        fixed_mask = sitk.Cast(mask_image, sitk.sitkUInt8)
        elastixImageFilter.SetFixedMask(fixed_mask)
        parameterMap["UseMask"] = ["true"]
        parameterMap["ErodeMask"] = ["false"]  # Keep original mask boundaries

    elastixImageFilter.SetParameterMap(parameterMap)
    elastixImageFilter.Execute()
    return elastixImageFilter.GetTransformParameterMap()[-1]

# def create_roi_mask(image, roi, transition_width=5):
#     """Create a mask for the left portion of an image"""
#     [x1, y1, w, h] = roi
#
#     array = sitk.GetArrayFromImage(image)
#     mask = np.zeros_like(array, dtype=np.float32)
#     width = array.shape[0]  # # [dimY, dimX, dimZ]
#     height = array.shape[1]
#
#     # Create smooth transition
#     for x in range(x1-transition_width, x1):
#         if 0 <= x < width:
#             mask[x,y1:y1+h,:] = (x - (x1-transition_width))/transition_width
#     for x in range(x1+w, x1+w+transition_width):
#         if 0 <= x < width:
#             mask[x,y1:y1+h,:] = (x1+w+transition_width-x)/transition_width
#     for y in range(y1-transition_width, y1):
#         if 0 <= y < height:
#             mask[x1:x1+w,y,:] = (y - (y1 - transition_width)) / transition_width
#     for y in range(y1+h, y1+h+transition_width):
#         if 0 <= y < height:
#             mask[x1:x1+w,y,:] = (y1+h+transition_width-y)/transition_width
#
#     # Set definite regions
#     mask[x1:x1 + w, y1:y1 + h,:] = 1
#
#     mask_image = sitk.GetImageFromArray(mask)
#     mask_image.CopyInformation(image)
#     return sitk.Cast(mask_image, sitk.sitkUInt8)

def apply_transform_sitk(moving_image, transform):
    """
    Apply transformation to moving image using SimpleITK.

    Args:
        moving_image: Image to transform, nifti image
        transform: Transform parameters, ParameterMap from Elastix or SimpleITK transform object
        reference_image: Reference image for output space

    Returns:
        Transformed image
    """
    transformix = sitk.TransformixImageFilter()
    transformix.SetTransformParameterMap(transform)
    transformix.SetMovingImage(moving_image)

    transformix.ComputeDeformationFieldOn()
    transformix.Execute()
    # def_field = transformix.GetDeformationField()
    # def_field_array = sitk.GetArrayFromImage(def_field)
    return transformix.GetResultImage() #def_field_array