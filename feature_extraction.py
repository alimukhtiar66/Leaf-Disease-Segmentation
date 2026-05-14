def glcm_features(gray_patch):

    gray_patch = (gray_patch / (256 // GLCM_LEVELS)).astype(np.uint8)
    max_level = gray_patch.max() + 1
    glcm = np.zeros((max_level, max_level), dtype=np.float32)

    # Build co-occurrence matrix
    for i in range(gray_patch.shape[0]-1):
        for j in range(gray_patch.shape[1]-1):
            glcm[gray_patch[i,j], gray_patch[i+1,j+1]] += 1

    glcm = glcm / (glcm.sum() + 1e-6)  # Normalize
    contrast = sum((i-j)**2 * glcm[i,j] for i in range(max_level) for j in range(max_level))
    homogeneity = sum(glcm[i,j]/(1+abs(i-j)) for i in range(max_level) for j in range(max_level))
    energy = np.sqrt((glcm**2).sum())

    return [contrast, homogeneity, energy]

def extract_patch_features(image_patch, mask_patch=None):
    gray = cv2.cvtColor(image_patch, cv2.COLOR_BGR2GRAY)
    texture = glcm_features(gray)

    hsv = cv2.cvtColor(image_patch, cv2.COLOR_BGR2HSV)
    h_mean = hsv[:,:,0].mean()
    s_mean = hsv[:,:,1].mean()
    v_mean = hsv[:,:,2].mean()

    features = texture + [h_mean, s_mean, v_mean]

    label = None
    if mask_patch is not None:
        label = 1 if mask_patch.mean() > 30 else 0

    return features, label