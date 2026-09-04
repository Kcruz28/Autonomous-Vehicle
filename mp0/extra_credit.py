import cv2
import numpy as np
import os

def main():
    img2_path = 'data/extra_credit/cam2.png'
    img3_path = 'data/extra_credit/cam3.png'
    
    imgL = cv2.imread(img2_path)
    imgR = cv2.imread(img3_path)
    
    if imgL is None or imgR is None:
        return
        
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)
    

    pattern_size = (11, 7)
    retL, cornersL = cv2.findChessboardCorners(grayL, pattern_size, None)
    retR, cornersR = cv2.findChessboardCorners(grayR, pattern_size, None)
    
    if not retL or not retR:
        return
        

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
    cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
    
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    
    objpoints = [objp]
    imgpointsL = [cornersL]
    imgpointsR = [cornersR]

    img_shape = grayL.shape[::-1]
    
    guess_mat = np.eye(3, dtype=np.float32)
    guess_mat[0, 2] = img_shape[0] / 2.0  
    guess_mat[1, 2] = img_shape[1] / 2.0  
    guess_mat[0, 0] = 1000.0  
    guess_mat[1, 1] = 1000.0  
    calib_flags = (cv2.CALIB_USE_INTRINSIC_GUESS | 
                   cv2.CALIB_FIX_PRINCIPAL_POINT | 
                   cv2.CALIB_FIX_ASPECT_RATIO | 
                   cv2.CALIB_ZERO_TANGENT_DIST | 
                   cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    
    retL, mtxL, distL, rvecsL, tvecsL = cv2.calibrateCamera(
        objpoints, imgpointsL, img_shape, guess_mat, None, flags=calib_flags)
    
    retR, mtxR, distR, rvecsR, tvecsR = cv2.calibrateCamera(
        objpoints, imgpointsR, img_shape, guess_mat, None, flags=calib_flags)

    
    retS, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpointsL, imgpointsR,
        mtxL, distL, mtxR, distR,
        img_shape, criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)

    
    undistL = cv2.undistort(imgL, mtxL, distL, None, mtxL)
    undistR = cv2.undistort(imgR, mtxR, distR, None, mtxR)
    
    os.makedirs('output', exist_ok=True)
    cv2.imwrite('output/extra_credit_undist_cam2.png', undistL)
    cv2.imwrite('output/extra_credit_undist_cam3.png', undistR)

    with open('output/extra_credit_calibration.txt', 'w') as f:
        f.write("[ Camera 2 (Left) ]\n")
        f.write(f"Intrinsics (fx, fy, cx, cy):\n{mtxL}\n")
        f.write(f"Distortion: {distL.ravel()}\n")
        f.write(f"Extrinsics (tvec): {tvecsL[0].ravel()}\n\n")
        f.write("[ Camera 3 (Right) ]\n")
        f.write(f"Intrinsics (fx, fy, cx, cy):\n{mtxR}\n")
        f.write(f"Distortion: {distR.ravel()}\n")
        f.write(f"Extrinsics (tvec): {tvecsR[0].ravel()}\n\n")
        f.write("--- Stereo Calibration ---\n")
        f.write(f"Rotation between cameras (R):\n{R}\n")
        f.write(f"Translation between cameras (T):\n{T.ravel()}\n")

    
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        mtxL, distL, mtxR, distR, img_shape, R, T, alpha=1)
        
    map1x, map1y = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, img_shape, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, img_shape, cv2.CV_32FC1)
    
    rectL = cv2.remap(grayL, map1x, map1y, cv2.INTER_LINEAR)
    rectR = cv2.remap(grayR, map2x, map2y, cv2.INTER_LINEAR)
    
    window_size = 5
    min_disp = 16
    num_disp = 112 - min_disp
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=window_size,
        P1=8 * 3 * window_size ** 2,
        P2=32 * 3 * window_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32
    )

    disparity = stereo.compute(rectL, rectR).astype(np.float32) / 16.0
    disp_vis = cv2.normalize(disparity, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
    cv2.imwrite('output/extra_credit_disparity.png', disp_color)


if __name__ == '__main__':
    main()
