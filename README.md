# Bean Fragment Detection with OpenCV

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)

## Overview
Computer vision project for detecting and counting black and gray bean fragments in bowl images using OpenCV. The pipeline combines HSV color thresholding, circular masking, and K-means clustering to isolate and count individual fragments.

## Features
- Blue bowl detection using HSV color space
- Circular masking to isolate bowl base from rim
- K-means clustering (k=4) for fragment separation
- Contour detection with area filtering (50-20000 pixels)
- Automatic fragment labeling with overlap prevention
- Color-coded visualization for different clusters

## How It Works
1. **Bowl Detection**: HSV color thresholding identifies blue bowl regions
2. **Base Isolation**: Circular mask removes bowl rim to focus on base area
3. **Fragment Extraction**: Fine-tuned blue removal isolates fragments
4. **Clustering**: K-means separates black and gray fragments into 4 clusters
5. **Counting**: Contour detection with area filtering identifies individual fragments
6. **Visualization**: Color-coded contours with numbered labels

## Installation

```bash
git clone https://github.com/yourusername/bean-fragment-detection.git
cd bean-fragment-detection
pip install opencv-python numpy
