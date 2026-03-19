import cv2
import numpy as np 

image_paths = ['IMG_0927.jpg', 'IMG_0928.jpg', 'IMG_0932.jpg', 'P1_SA (4).jpg', 'P1_SC (11).jpg', 'P9_SA (11).jpg']

for idx, path in enumerate(image_paths):
    image = cv2.imread(path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)   
    # Define HSV color range for blue color detection
    lower_blue = np.array([100,150,50])                             
    upper_blue = np.array([140,255,255])
    # Create a mask for blue regions in the image
    mask = cv2.inRange(hsv, lower_blue, upper_blue)                
    blue_bowl = cv2.bitwise_and(image, image, mask=mask)
    gray_bowl = cv2.cvtColor(blue_bowl, cv2.COLOR_BGR2GRAY)

    # Threshold the grayscale image to create a binary mask
    threshold, binary_bowl = cv2.threshold(gray_bowl, 1, 255, cv2.THRESH_BINARY)        
    # Find contours of the detected regions in the binary mask
    contours, hierarchy = cv2.findContours(binary_bowl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Extract the largest contour, assuming it corresponds to the bowl 
    bowl_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(bowl_contour)
    
    # Crop the image to focus on the detected bowl
    bowl_crop = image[y:y+h, x:x+w]
    height, width = bowl_crop.shape[:2]
    # Determine the center coordinates and radius for the circular mask
    cx = width // 2
    cy = height // 2
    # Adjust the radius to cut off the lib of bowl
    r = (height // 2 - 550)
    # Create a circular mask to isolate the bowl base 
    mask2 = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask2, (cx, cy), r, 255, thickness=-1)

    # Extract the bowl base
    bowl_base = cv2.bitwise_and(bowl_crop, bowl_crop, mask=mask2)
    bowl_base[mask2 == 0] = [255,255,255]
    hsv = cv2.cvtColor(bowl_base, cv2.COLOR_BGR2HSV)

    # Fine tune the blue HSV range for removing blue from bowl base later
    lower_blue = np.array([100, 150, 115])  
    upper_blue = np.array([140, 255, 255])  
    # Create a mask for blue part in the bowl base, therefore get all fragments
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    _, thresh = cv2.threshold(mask_blue, 50, 255, cv2.THRESH_BINARY_INV)  
    inverted_mask = cv2.bitwise_not(mask_blue)
    result_image = cv2.bitwise_and(bowl_base, bowl_base, mask=inverted_mask)

    # K-means clustering to separate black and gray fragments
    k = 4
    data = result_image.reshape((-1, 3)) 
    _, labels, centers = cv2.kmeans(data=np.float32(data), K=k, bestLabels=None, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2),
        attempts=10, flags=cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    segmented_image = centers[labels.flatten()].reshape(result_image.shape)
    mask_kmeans = labels.flatten().reshape(result_image.shape[:2])

    # Initialize output image and fragment counter
    output_image = bowl_base.copy()
    fragment_counter = 1 
    label_positions = []  # To avoid text overlapping

    # Define different colors for 4 clusters
    colors = [(0, 0, 255), (0, 255, 0), (0, 255, 255), (255, 255, 0)]  

    # Loop　over 4 clusters    　
    for cluster_index in range(k):  
        contours_kmeans, _ = cv2.findContours((mask_kmeans == cluster_index).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Loop over contours in each cluster image
        for contour in contours_kmeans:
            area = cv2.contourArea(contour)
            # Filter small noise and the external outline of image itself
            if area > 50 and area < 20000:  
                # Contour with different color for each cluster
                cv2.drawContours(output_image, [contour], -1, colors[cluster_index], 2)  
                # Get bounding box of the contour
                x, y, w, h = cv2.boundingRect(contour)
                # Avoid text overlapping 
                overlap = False
                for (px, py) in label_positions:
                    if (x < px + 15 and x + w > px and y < py + 15 and y + h > py):
                        overlap = True
                        break
                if overlap:
                    y -= 50
                # Lable number to each contoured fragment
                cv2.putText(output_image, f'{fragment_counter}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1.25, colors[cluster_index], 2)
                # Save the lable positions to avoid text overlapping
                label_positions.append((x, y-10))
                # Count the number of fragment
                fragment_counter += 1

    # Save the final output image with fragments contoured and labeled from all 4 clusters
    filename = f'{path}_output.jpg'
    cv2.imwrite(filename, output_image)