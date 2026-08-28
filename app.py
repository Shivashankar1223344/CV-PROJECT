import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

st.set_page_config(page_title="OpenCV Image Studio", layout="wide")
st.title("OpenCV Image Processing App")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

def read_image(file):
    img = Image.open(file)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def get_cascade(filename):
    import os, subprocess
    candidates = []
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(script_dir, 'cascades', filename))
    try:
        candidates.append(cv2.data.haarcascades + filename)
    except AttributeError:
        pass
    try:
        candidates.append(os.path.join(os.path.dirname(cv2.__file__), 'data', filename))
    except Exception:
        pass
    for base in ['/usr/share/opencv4', '/usr/share/opencv', '/usr/local/share/opencv4']:
        candidates.append(os.path.join(base, 'haarcascades', filename))
    for path in candidates:
        if os.path.exists(path):
            return path
    try:
        result = subprocess.run(['find', '/', '-name', filename, '-type', 'f'],
                                capture_output=True, text=True, timeout=10)
        found = [l.strip() for l in result.stdout.splitlines() if l.strip()]
        if found:
            return found[0]
    except Exception:
        pass
    return None

operations = [
    "Original Image",
    "Grayscale",
    "RGBA Channels",
    "Color Space: RGB to HSV",
    "Color Space: RGB to LAB",
    "Color Space: RGB to YCrCb",
    "Resize",
    "Crop",
    "Rotate",
    "Flip",
    "Gaussian Blur",
    "Median Blur",
    "Sharpen",
    "Canny Edge Detection",
    "Binary Threshold",
    "Adaptive Threshold",
    "Bitwise AND",
    "Drawing Shapes",
    "Add Text",
    "Image Info (Dimensions & Channels)",
    "Pixel Values & Manipulation",
    "Image Data Types & Ranges",
    "Translation",
    "Affine Transformation",
    "Drawing Rectangle",
    "Drawing Polygon",
    "Bilateral Filter",
    "Sobel & Scharr Filters",
    "Laplacian Edge Detection",
    "Corner Detection (Harris)",
    "Bitwise OR",
    "Bitwise NOT",
    "Bitwise XOR",
    "Face, Eye & Smile Detection",
    "Augmentation: Color Jitter",
    "Augmentation: Random Crop",
    "Augmentation: Cutout",
]

selected_op = st.selectbox("Select an OpenCV Operation", operations)

if uploaded_file:
    original = read_image(uploaded_file)
    processed = original.copy()
    h, w = original.shape[:2]
    preview = original.copy()

    if selected_op == "Resize":
        new_w = st.sidebar.slider("Width", 50, w * 2, min(400, w))
        new_h = st.sidebar.slider("Height", 50, h * 2, min(400, h))
        processed = cv2.resize(original, (new_w, new_h))

    elif selected_op == "RGBA Channels":
        rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        r, g, b = cv2.split(rgb)
        alpha = np.ones_like(r) * 255
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(r, caption="Red Channel", use_container_width=True)
        with c2:
            st.image(g, caption="Green Channel", use_container_width=True)
        with c3:
            st.image(b, caption="Blue Channel", use_container_width=True)
        with c4:
            st.image(alpha, caption="Alpha Channel (255)", use_container_width=True)
        processed = cv2.cvtColor(original, cv2.COLOR_BGR2RGBA)

    elif selected_op == "Color Space: RGB to HSV":
        hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        with col2:
            st.image(h_ch, caption="Hue", use_container_width=True)
        with col3:
            st.image(s_ch, caption="Saturation", use_container_width=True)
        with col4:
            st.image(v_ch, caption="Value", use_container_width=True)
        processed = hsv

    elif selected_op == "Color Space: RGB to LAB":
        lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        with col2:
            st.image(l_ch, caption="L (Lightness)", use_container_width=True)
        with col3:
            st.image(a_ch, caption="A Channel", use_container_width=True)
        with col4:
            st.image(b_ch, caption="B Channel", use_container_width=True)
        processed = lab

    elif selected_op == "Color Space: RGB to YCrCb":
        ycrcb = cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        with col2:
            st.image(y_ch, caption="Y (Luma)", use_container_width=True)
        with col3:
            st.image(cr_ch, caption="Cr (Red Chroma)", use_container_width=True)
        with col4:
            st.image(cb_ch, caption="Cb (Blue Chroma)", use_container_width=True)
        processed = ycrcb

    elif selected_op == "Crop":
        x = st.sidebar.slider("X", 0, w - 10, 50)
        y = st.sidebar.slider("Y", 0, h - 10, 50)
        cw = st.sidebar.slider("Crop Width", 10, w - x, min(200, w - x))
        ch = st.sidebar.slider("Crop Height", 10, h - y, min(200, h - y))
        preview = original.copy()
        cv2.rectangle(preview, (x, y), (x + cw, y + ch), (0, 255, 0), 3)
        processed = original[y:y + ch, x:x + cw]

    elif selected_op == "Rotate":
        angle = st.sidebar.slider("Rotation Angle (degrees)", -180, 180, 0)
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        processed = cv2.warpAffine(original, matrix, (w, h))

    elif selected_op == "Flip":
        flip_type = st.sidebar.selectbox("Flip Type", ["Horizontal", "Vertical", "Both"])
        if flip_type == "Horizontal":
            processed = cv2.flip(original, 1)
        elif flip_type == "Vertical":
            processed = cv2.flip(original, 0)
        else:
            processed = cv2.flip(original, -1)

    elif selected_op == "Grayscale":
        processed = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    elif selected_op == "Gaussian Blur":
        ksize = st.sidebar.slider("Kernel Size (odd)", 1, 25, 9, step=2)
        processed = cv2.GaussianBlur(original, (ksize, ksize), 0)

    elif selected_op == "Median Blur":
        ksize = st.sidebar.slider("Kernel Size (odd)", 1, 25, 7, step=2)
        processed = cv2.medianBlur(original, ksize)

    elif selected_op == "Sharpen":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        processed = cv2.filter2D(original, -1, kernel)

    elif selected_op == "Canny Edge Detection":
        t1 = st.sidebar.slider("Threshold 1", 0, 300, 100)
        t2 = st.sidebar.slider("Threshold 2", 0, 300, 200)
        processed = cv2.Canny(original, t1, t2)

    elif selected_op == "Binary Threshold":
        thresh_val = st.sidebar.slider("Threshold Value", 0, 255, 127)
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        _, processed = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

    elif selected_op == "Adaptive Threshold":
        block_size = st.sidebar.slider("Block Size (odd)", 3, 51, 11, step=2)
        C = st.sidebar.slider("C (constant)", 0, 20, 2)
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        processed = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, C)

    elif selected_op == "Bitwise AND":
        processed = cv2.bitwise_and(original, original)

    elif selected_op == "Drawing Shapes":
        shape_type = st.sidebar.selectbox("Select Shape", ["Line", "Circle"])
        processed = original.copy()
        if shape_type == "Line":
            x1 = st.sidebar.slider("Start X", 0, w, 50)
            y1 = st.sidebar.slider("Start Y", 0, h, 50)
            x2 = st.sidebar.slider("End X", 0, w, w - 50)
            y2 = st.sidebar.slider("End Y", 0, h, h - 50)
            thickness = st.sidebar.slider("Thickness", 1, 10, 3)
            cv2.line(processed, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        elif shape_type == "Circle":
            cx = st.sidebar.slider("Center X", 0, w, w // 2)
            cy = st.sidebar.slider("Center Y", 0, h, h // 2)
            radius = st.sidebar.slider("Radius", 10, min(w, h) // 2, 50)
            thickness = st.sidebar.slider("Thickness", 1, 10, 3)
            cv2.circle(processed, (cx, cy), radius, (255, 0, 0), thickness)

    elif selected_op == "Add Text":
        processed = original.copy()
        text = st.sidebar.text_input("Enter Text", "Hello OpenCV")
        x = st.sidebar.slider("Text X", 0, w, 50)
        y = st.sidebar.slider("Text Y", 0, h, 50)
        font_scale = st.sidebar.slider("Font Size", 0.5, 3.0, 1.0)
        thickness = st.sidebar.slider("Thickness", 1, 5, 2)
        cv2.putText(processed, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    elif selected_op == "Image Info (Dimensions & Channels)":
        processed = original.copy()
        shape = original.shape
        num_channels = shape[2] if len(shape) == 3 else 1
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Height (px)", shape[0])
        col2.metric("Width (px)", shape[1])
        col3.metric("Channels", num_channels)
        col4.metric("Data Type", str(original.dtype))
        st.write(f"Full Shape: {shape}")
        st.write(f"Total Pixels: {shape[0] * shape[1]:,}")
        st.write(f"Min Pixel Value: {original.min()}")
        st.write(f"Max Pixel Value: {original.max()}")
        st.write(f"Mean Pixel Value: {original.mean():.2f}")
        st.write("OpenCV loads images in BGR order, not RGB.")

    elif selected_op == "Pixel Values & Manipulation":
        px = st.sidebar.slider("Pixel X", 0, w - 1, w // 2)
        py = st.sidebar.slider("Pixel Y", 0, h - 1, h // 2)
        b_val, g_val, r_val = original[py, px]
        c1, c2, c3 = st.columns(3)
        c1.metric("Blue", int(b_val))
        c2.metric("Green", int(g_val))
        c3.metric("Red", int(r_val))
        region_size = st.sidebar.slider("Highlight Region Size", 5, 50, 15)
        processed = original.copy()
        x1 = max(0, px - region_size)
        y1 = max(0, py - region_size)
        x2 = min(w, px + region_size)
        y2 = min(h, py + region_size)
        processed[y1:y2, x1:x2] = [0, 0, 255]
        cv2.rectangle(processed, (x1, y1), (x2, y2), (0, 255, 255), 2)
        swatch = np.zeros((80, 200, 3), dtype=np.uint8)
        swatch[:] = [b_val, g_val, r_val]
        st.image(cv2.cvtColor(swatch, cv2.COLOR_BGR2RGB), caption="Pixel Color", width=200)

    elif selected_op == "Image Data Types & Ranges":
        img_uint8 = original.copy()
        img_float32 = original.astype(np.float32) / 255.0
        img_float64 = original.astype(np.float64) / 255.0
        img_uint16 = original.astype(np.uint16) * 257
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("uint8 Range", "0 - 255")
        c2.metric("float32 Range", "0.0 - 1.0")
        c3.metric("float64 Range", "0.0 - 1.0")
        c4.metric("uint16 Range", "0 - 65535")
        st.table({
            "Type":     ["uint8", "float32", "float64", "uint16"],
            "dtype":    [str(img_uint8.dtype), str(img_float32.dtype), str(img_float64.dtype), str(img_uint16.dtype)],
            "Min":      [img_uint8.min(), f"{img_float32.min():.2f}", f"{img_float64.min():.2f}", img_uint16.min()],
            "Max":      [img_uint8.max(), f"{img_float32.max():.2f}", f"{img_float64.max():.2f}", img_uint16.max()],
            "Use Case": ["Standard images", "ML / deep learning", "High precision", "Medical / HDR"],
        })
        processed = img_uint8

    elif selected_op == "Translation":
        tx = st.sidebar.slider("Shift X (pixels)", -w // 2, w // 2, 50)
        ty = st.sidebar.slider("Shift Y (pixels)", -h // 2, h // 2, 50)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        processed = cv2.warpAffine(original, M, (w, h))

    elif selected_op == "Affine Transformation":
        scale = st.sidebar.slider("Shear Scale", 0.1, 0.9, 0.2)
        pts1 = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
        pts2 = np.float32([
            [w * scale * 0.1, h * scale * 0.1],
            [w - 1 - w * scale * 0.1, h * scale * 0.2],
            [w * scale * 0.3, h - 1 - h * scale * 0.1]
        ])
        M = cv2.getAffineTransform(pts1, pts2)
        processed = cv2.warpAffine(original, M, (w, h))
        preview = original.copy()
        for pt in pts1.astype(int):
            cv2.circle(preview, tuple(pt), 8, (0, 255, 0), -1)

    elif selected_op == "Drawing Rectangle":
        x1 = st.sidebar.slider("Top-left X", 0, w - 10, 50)
        y1 = st.sidebar.slider("Top-left Y", 0, h - 10, 50)
        x2 = st.sidebar.slider("Bottom-right X", x1 + 10, w, min(x1 + 200, w))
        y2 = st.sidebar.slider("Bottom-right Y", y1 + 10, h, min(y1 + 150, h))
        thickness = st.sidebar.slider("Thickness (-1 = filled)", -1, 10, 3)
        color_r = st.sidebar.slider("Color R", 0, 255, 0)
        color_g = st.sidebar.slider("Color G", 0, 255, 255)
        color_b = st.sidebar.slider("Color B", 0, 255, 0)
        processed = original.copy()
        cv2.rectangle(processed, (x1, y1), (x2, y2), (color_b, color_g, color_r), thickness)

    elif selected_op == "Drawing Polygon":
        shape_choice = st.sidebar.selectbox("Polygon Type", ["Triangle", "Pentagon", "Star"])
        processed = original.copy()
        cx, cy = w // 2, h // 2
        r = min(w, h) // 3
        if shape_choice == "Triangle":
            pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32).reshape((-1, 1, 2))
        elif shape_choice == "Pentagon":
            angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, 6)[:-1]
            pts = np.array([[int(cx + r * np.cos(a)), int(cy + r * np.sin(a))]
                            for a in angles], np.int32).reshape((-1, 1, 2))
        else:
            outer_r, inner_r = r, r // 2
            angles_outer = np.linspace(-np.pi / 2, 3 * np.pi / 2, 6)[:-1]
            angles_inner = angles_outer + np.pi / 5
            pts_list = []
            for ao, ai in zip(angles_outer, angles_inner):
                pts_list.append([int(cx + outer_r * np.cos(ao)), int(cy + outer_r * np.sin(ao))])
                pts_list.append([int(cx + inner_r * np.cos(ai)), int(cy + inner_r * np.sin(ai))])
            pts = np.array(pts_list, np.int32).reshape((-1, 1, 2))
        filled = st.sidebar.checkbox("Fill Polygon", False)
        thickness = st.sidebar.slider("Thickness", 1, 10, 3)
        if filled:
            cv2.fillPoly(processed, [pts], (0, 200, 255))
        else:
            cv2.polylines(processed, [pts], True, (0, 200, 255), thickness)

    elif selected_op == "Bilateral Filter":
        d = st.sidebar.slider("Diameter (d)", 1, 25, 9, step=2)
        sigma_color = st.sidebar.slider("Sigma Color", 10, 200, 75)
        sigma_space = st.sidebar.slider("Sigma Space", 10, 200, 75)
        processed = cv2.bilateralFilter(original, d, sigma_color, sigma_space)

    elif selected_op == "Sobel & Scharr Filters":
        filter_type = st.sidebar.selectbox("Filter", ["Sobel X", "Sobel Y", "Sobel Combined", "Scharr X", "Scharr Y"])
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        if filter_type == "Sobel X":
            processed = np.uint8(np.absolute(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)))
        elif filter_type == "Sobel Y":
            processed = np.uint8(np.absolute(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)))
        elif filter_type == "Sobel Combined":
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            processed = np.uint8(np.absolute(sx) + np.absolute(sy))
        elif filter_type == "Scharr X":
            processed = np.uint8(np.absolute(cv2.Scharr(gray, cv2.CV_64F, 1, 0)))
        elif filter_type == "Scharr Y":
            processed = np.uint8(np.absolute(cv2.Scharr(gray, cv2.CV_64F, 0, 1)))

    elif selected_op == "Laplacian Edge Detection":
        ksize = st.sidebar.slider("Kernel Size", 1, 31, 3, step=2)
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        processed = np.uint8(np.absolute(cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)))

    elif selected_op == "Corner Detection (Harris)":
        block_size = st.sidebar.slider("Block Size", 2, 10, 2)
        ksize = st.sidebar.slider("Sobel Kernel Size", 3, 7, 3, step=2)
        k = st.sidebar.slider("Harris Free Parameter k", 1, 10, 4) * 0.01
        threshold = st.sidebar.slider("Corner Threshold (%)", 1, 20, 1)
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dst = cv2.dilate(cv2.cornerHarris(gray, block_size, ksize, k), None)
        processed = original.copy()
        processed[dst > (threshold / 100) * dst.max()] = [0, 0, 255]

    elif selected_op == "Bitwise OR":
        mask = np.zeros_like(original)
        cv2.circle(mask, (w // 2, h // 2), min(w, h) // 3, (255, 255, 255), -1)
        processed = cv2.bitwise_or(original, mask)

    elif selected_op == "Bitwise NOT":
        processed = cv2.bitwise_not(original)

    elif selected_op == "Bitwise XOR":
        checkerboard_size = st.sidebar.slider("Checker Size", 10, 80, 40)
        mask = np.zeros_like(original)
        rows, cols = np.mgrid[0:h, 0:w]
        checker = ((rows // checkerboard_size) + (cols // checkerboard_size)) % 2
        mask[checker == 1] = [255, 255, 255]
        processed = cv2.bitwise_xor(original, mask)

    elif selected_op == "Face, Eye & Smile Detection":
        face_xml  = get_cascade('haarcascade_frontalface_default.xml')
        eye_xml   = get_cascade('haarcascade_eye.xml')
        smile_xml = get_cascade('haarcascade_smile.xml')

        if face_xml is None or eye_xml is None or smile_xml is None:
            st.error("Haar cascade XML files not found. Make sure opencv-contrib-python-headless is installed.")
        else:
            face_cascade  = cv2.CascadeClassifier(face_xml)
            eye_cascade   = cv2.CascadeClassifier(eye_xml)
            smile_cascade = cv2.CascadeClassifier(smile_xml)

            gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            processed = original.copy()

            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            face_count, eye_count, smile_count = 0, 0, 0

            if len(faces) > 0:
                for (fx, fy, fw, fh) in faces:
                    face_count += 1
                    cv2.rectangle(processed, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
                    cv2.putText(processed, "Face", (fx, fy - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    roi_gray  = gray[fy:fy + fh, fx:fx + fw]
                    roi_color = processed[fy:fy + fh, fx:fx + fw]

                    eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)
                    for (ex, ey, ew, eh) in eyes:
                        eye_count += 1
                        cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)
                        cv2.putText(roi_color, "Eye", (ex, ey - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)

                    smiles = smile_cascade.detectMultiScale(roi_gray, 1.7, 22)
                    for (sx, sy, sw, sh) in smiles:
                        smile_count += 1
                        cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), (0, 0, 255), 2)
                        cv2.putText(roi_color, "Smile", (sx, sy - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

                c1, c2, c3 = st.columns(3)
                c1.metric("Faces", face_count)
                c2.metric("Eyes", eye_count)
                c3.metric("Smiles", smile_count)
            else:
                st.warning("No faces detected. Upload a clear frontal portrait image")

    elif selected_op == "Augmentation: Color Jitter":
        brightness = st.sidebar.slider("Brightness Factor", 0.5, 2.0, 1.0, step=0.05)
        contrast   = st.sidebar.slider("Contrast Factor", 0.5, 2.0, 1.0, step=0.05)
        saturation = st.sidebar.slider("Saturation Factor", 0.0, 3.0, 1.0, step=0.1)
        hue_shift  = st.sidebar.slider("Hue Shift", -90, 90, 0)
        processed = cv2.convertScaleAbs(original, alpha=contrast, beta=int((brightness - 1) * 127))
        hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
        processed = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    elif selected_op == "Augmentation: Random Crop":
        crop_pct = st.sidebar.slider("Crop Size (%)", 30, 90, 70)
        cx_pct   = st.sidebar.slider("Crop Center X (%)", 10, 90, 50)
        cy_pct   = st.sidebar.slider("Crop Center Y (%)", 10, 90, 50)
        cw = int(w * crop_pct / 100)
        ch = int(h * crop_pct / 100)
        x_start = max(0, int(w * cx_pct / 100) - cw // 2)
        y_start = max(0, int(h * cy_pct / 100) - ch // 2)
        x_end   = min(w, x_start + cw)
        y_end   = min(h, y_start + ch)
        processed = cv2.resize(original[y_start:y_end, x_start:x_end], (w, h))
        preview = original.copy()
        cv2.rectangle(preview, (x_start, y_start), (x_end, y_end), (0, 255, 0), 3)

    elif selected_op == "Augmentation: Cutout":
        n_holes   = st.sidebar.slider("Number of Holes", 1, 8, 3)
        hole_size = st.sidebar.slider("Hole Size (px)", 10, min(w, h) // 2, min(w, h) // 5)
        fill_val  = st.sidebar.slider("Fill Value", 0, 255, 0)
        seed      = st.sidebar.slider("Random Seed", 0, 100, 42)
        processed = original.copy()
        np.random.seed(seed)
        for _ in range(n_holes):
            x_c = np.random.randint(0, w)
            y_c = np.random.randint(0, h)
            x1  = max(0, x_c - hole_size // 2)
            y1  = max(0, y_c - hole_size // 2)
            x2  = min(w, x_c + hole_size // 2)
            y2  = min(h, y_c + hole_size // 2)
            processed[y1:y2, x1:x2] = fill_val

    info_only_ops = [
        "Image Info (Dimensions & Channels)",
        "Image Data Types & Ranges",
        "RGBA Channels",
        "Color Space: RGB to HSV",
        "Color Space: RGB to LAB",
        "Color Space: RGB to YCrCb",
    ]

    if selected_op not in info_only_ops:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            img_to_show = preview if selected_op in ["Crop", "Affine Transformation", "Augmentation: Random Crop"] else original
            st.image(cv2.cvtColor(img_to_show, cv2.COLOR_BGR2RGB), use_container_width=True)
        with col2:
            st.subheader("Processed")
            if len(processed.shape) == 2:
                st.image(processed, use_container_width=True)
            else:
                st.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), use_container_width=True)

    buf = io.BytesIO()
    if len(processed.shape) == 2:
        final_img = processed
    elif processed.shape[2] == 4:
        final_img = cv2.cvtColor(processed, cv2.COLOR_BGRA2RGBA)
    else:
        final_img = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    Image.fromarray(final_img).save(buf, format="PNG")
    st.download_button("Download Processed Image", data=buf.getvalue(),
                       file_name="processed_image.png", mime="image/png")
