from PIL import Image
import numpy as np
import cv2
import pandas as pd
import os

def read_images(csv_path, image_dir=None):
    """
    Reads image data based on labels from a CSV file.
    Args:
        csv_path: Path to the CSV file containing labels
        image_dir: Optional directory containing images. If None, uses same directory as CSV
    """
    try:
        classes = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        return pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])

    data = pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])
    noimagecount = 0
    
    # Directory containing the images
    if image_dir is None:
        images_dir = os.path.dirname(csv_path)
        if not images_dir: # Handle case where csv_path is just a filename
            images_dir = '.'
    else:
        images_dir = image_dir

    for _, row in classes.iterrows():
        image_id = str(row['ID']) # Ensure ID is treated as string
        image_class = row['CLASS']
        image_size = row.get('SIZE', None)  # Get size from CSV if available
        # Find image files starting with the ID (case-insensitive)
        try:
            image_files = [f for f in os.listdir(images_dir) if f.lower().startswith(image_id.lower()) and os.path.splitext(f)[1].lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']]
        except FileNotFoundError:
            print(f"Error: Image directory not found at {images_dir}")
            return pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])

        if image_files:
            for image_filename in image_files:
                img_path = os.path.join(images_dir, image_filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img)
                    img_array = np.array(img_pil)

                    # Determine quality based on filename (assuming format like ID_QE.ext or ID_QR.ext)
                    quality = None
                    if len(image_filename) > len(image_id) + 2 and image_filename[len(image_id)+1] in ['E', 'R']:
                         quality = image_filename[len(image_id)+1]

                    new_row = pd.DataFrame([{'ID': image_id, 'CLASS': image_class, 'IMAGE': img_array, 'QUALITY': quality, 'SIZE': image_size}])
                    data = pd.concat([data, new_row], ignore_index=True)
                else:
                     print(f"Warning: Could not read image file {img_path}")
        else:
            print(f"No image found for ID: {image_id}")
            noimagecount += 1
    print(f"Number of IDs with no image found: {noimagecount}")
    return data

def read_cut(csv_path, subdir="manual"):
    """
    Reads image data based on labels from a CSV file.
    Args:
        csv_path: Path to the CSV file containing labels
        subdir: Subdirectory containing images (default: "manual")
    """
    try:
        classes = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        return pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])

    data = pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])
    noimagecount = 0
    
    # Directory containing the images
    base_dir = os.path.dirname(csv_path)
    if not base_dir: # Handle case where csv_path is just a filename
        base_dir = '.'
    images_dir = os.path.join(base_dir, subdir)

    if not os.path.isdir(images_dir):
        print(f"Error: Image directory not found at {images_dir}")
        return pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])

    for _, row in classes.iterrows():
        image_id = str(row['ID']) # Ensure ID is treated as string
        image_class = row['CLASS']
        image_size = row.get('SIZE', None)  # Get size from CSV if available
        # Find image files starting with the ID (case-insensitive)
        try:
            image_files = [f for f in os.listdir(images_dir) if f.lower().startswith(image_id.lower()) and os.path.splitext(f)[1].lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']]
        except FileNotFoundError:
            print(f"Error: Image directory not found at {images_dir}")
            return pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])

        if image_files:
            for image_filename in image_files:
                img_path = os.path.join(images_dir, image_filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img)
                    img_array = np.array(img_pil)

                    # Determine quality based on filename (assuming format like ID_QE.ext or ID_QR.ext)
                    quality = None
                    if len(image_filename) > len(image_id) + 2 and image_filename[len(image_id)+1] in ['E', 'R']:
                         quality = image_filename[len(image_id)+1]

                    new_row = pd.DataFrame([{'ID': image_id, 'CLASS': image_class, 'IMAGE': img_array, 'QUALITY': quality, 'SIZE': image_size}])
                    data = pd.concat([data, new_row], ignore_index=True)
                else:
                     print(f"Warning: Could not read image file {img_path}")
        else:
            print(f"No image found for ID: {image_id}")
            noimagecount += 1
    print(f"Number of IDs with no image found: {noimagecount}")
    return data

def read_cut_with_zoom(csv_path, SIZE=512, debug=False, subdir="manual"):
    """
    Reads, crops, zooms, and resizes image data based on labels from a CSV file.
    Args:
        csv_path: Path to the CSV file containing labels
        SIZE: Target size for resized images (default: 256)
        debug: Enable debug visualization (default: False)
        subdir: Subdirectory containing images (default: "manual")
    """
    try:
        classes = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        return pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])

    data = pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])
    noimagecount = 0
    no_polyp_count = 0
    
    # Directory containing the images
    base_dir = os.path.dirname(csv_path)
    if not base_dir: # Handle case where csv_path is just a filename
        base_dir = '.'
    images_dir = os.path.join(base_dir, subdir)

    if not os.path.isdir(images_dir):
        print(f"Error: Image directory not found at {images_dir}")
        return pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])

    for index, row in classes.iterrows():
        image_id = str(row['ID']) # Ensure ID is treated as string
        image_class = row['CLASS']
        image_size = row.get('SIZE', None)  # Get size from CSV if available
        # Find image files starting with the ID (case-insensitive)
        try:
            image_files = [f for f in os.listdir(images_dir) if f.lower().startswith(image_id.lower()) and os.path.splitext(f)[1].lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']]
        except FileNotFoundError:
            print(f"Error: Image directory not found at {images_dir}")
            return pd.DataFrame(columns=['ID', 'CLASS', 'IMAGE', 'QUALITY', 'SIZE'])

        if image_files:
            for image_filename in image_files:
                img_path = os.path.join(images_dir, image_filename)
                img = cv2.imread(img_path)
                if img is not None:
                    # Convert to RGB
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    # Convert to grayscale for thresholding
                    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

                    # Apply threshold to separate white background from polyp
                    _, white_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)

                    # Invert to get polyp mask (non-white regions)
                    polyp_mask = cv2.bitwise_not(white_mask)

                    # Find contours of the polyp
                    contours, _ = cv2.findContours(polyp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    # Filter out small contours (noise)
                    valid_contours = [c for c in contours if cv2.contourArea(c) > 100]

                    if valid_contours:
                        # Find the largest contour (assuming it's the polyp)
                        largest_contour = max(valid_contours, key=cv2.contourArea)

                        # Get bounding box coordinates
                        x, y, w, h = cv2.boundingRect(largest_contour)

                        # Add padding to the bounding box
                        padding = 10
                        x = max(0, x - padding)
                        y = max(0, y - padding)
                        # Ensure width and height don't exceed image boundaries after padding
                        w = min(img_rgb.shape[1] - x, w + 2 * padding)
                        h = min(img_rgb.shape[0] - y, h + 2 * padding)

                        # Debug: Display original image with bounding box
                        if debug:
                            debug_img = img_rgb.copy()
                            # Draw green rectangle for bounding box
                            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                            # Add text showing image ID and class
                            cv2.putText(debug_img, f"ID: {image_id}, Class: {image_class}",
                                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                            # Resize debug image to a fixed size for display
                            max_width = 800
                            max_height = 600
                            display_height, display_width = debug_img.shape[:2]

                            scale = min(max_width / display_width, max_height / display_height, 1.0) # Don't scale up

                            if scale < 1:
                                new_width = int(display_width * scale)
                                new_height = int(display_height * scale)
                                debug_img_display = cv2.resize(debug_img, (new_width, new_height), interpolation=cv2.INTER_AREA)
                            else:
                                debug_img_display = debug_img

                            # Convert back to BGR for display
                            debug_img_bgr = cv2.cvtColor(debug_img_display, cv2.COLOR_RGB2BGR)
                            cv2.imshow(f"Original with bounding box - ID: {image_id}", debug_img_bgr)

                            # Wait for key press and check if space was pressed
                            key = cv2.waitKey(0)
                            if key == 32:  # Space key
                                print("Space key pressed. Stopping execution.")
                                cv2.destroyAllWindows()
                                return data
                            elif key == 27: # Esc key
                                print("Escape key pressed. Closing window.")
                                cv2.destroyWindow(f"Original with bounding box - ID: {image_id}")


                        # Crop the image to the bounding box
                        cropped_img = img_rgb[y:y+h, x:x+w]

                        # Resize to SIZE x SIZE
                        resized_img = cv2.resize(cropped_img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

                        # Convert to PIL image and then to numpy array
                        final_img = Image.fromarray(resized_img)
                        final_img_array = np.array(final_img)

                        # Determine quality based on filename (assuming format like ID_QE.ext or ID_QR.ext)
                        quality = None
                        if len(image_filename) > len(image_id) + 2 and image_filename[len(image_id)+1] in ['E', 'R']:
                             quality = image_filename[len(image_id)+1]

                        # Add to dataframe
                        new_row = pd.DataFrame([{'ID': image_id, 'CLASS': image_class, 'IMAGE': final_img_array, 'QUALITY': quality, 'SIZE': image_size}])
                        data = pd.concat([data, new_row], ignore_index=True)
                    else:
                        print(f"No polyp detected in image: {image_filename}")
                        no_polyp_count += 1
                else:
                     print(f"Warning: Could not read image file {img_path}")
        else:
            print(f"No image found for ID: {image_id}")
            noimagecount += 1

    # Close any open windows at the end
    if debug:
        cv2.destroyAllWindows()

    print(f"Number of IDs with no image found: {noimagecount}")
    print(f"Number of images with no polyp detected: {no_polyp_count}")
    return data