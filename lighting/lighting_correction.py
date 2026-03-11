import numpy as np


def luminance(region):

    if region.size == 0:
        return 1

    B = region[:,:,0]
    G = region[:,:,1]
    R = region[:,:,2]

    return (0.299*R + 0.587*G + 0.114*B).mean()


def apply_gamma(img, gamma):

    gamma = max(0.5, min(gamma, 2.0))   # clamp gamma

    img = img.astype(float)/255.0
    img = np.power(img, gamma)
    img = (img*255).astype(np.uint8)

    return img


def lighting_adjust(frame, garment):

    if garment is None:
        return garment

    h, w = frame.shape[:2]

    # approximate face region
    face_region = frame[int(h*0.1):int(h*0.3), int(w*0.4):int(w*0.6)]

    L_face = luminance(face_region)
    L_cloth = luminance(garment[:,:,:3])

    if L_cloth <= 1:
        return garment

    gamma = np.log(L_face + 1) / np.log(L_cloth + 1)

    garment[:,:,:3] = apply_gamma(garment[:,:,:3], gamma)

    return garment