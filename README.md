# Real to Ghibli Style Transfer

This project implements a CycleGAN-based model to transform real-world images into Studio Ghibli-style art. It features a deep learning model trained on unpaired images and a desktop graphical user interface (GUI) for easy interaction.

## Project Overview

The application takes a real-world photograph as input and processes it through a trained Generator network to produce an anime-style output resembling Studio Ghibli movies. The model focuses on preserving the original structure of the image while applying the characteristic color palette and textures of the target style.

## Technologies & Dependencies

This project is built using the following technologies and libraries:

* **Python 3:** The core programming language used for both the model and the interface.
* **PyTorch:** Used for building, training, and inferencing the CycleGAN model (Generator and Discriminator).
* **PyQt5:** Used to create the desktop Graphical User Interface (GUI), allowing users to select, convert, and save images.
* **Torchvision:** Handles image transformations and tensor operations.
* **Pillow (PIL):** Used for loading and manipulating image files.
* **tqdm:** Used for visualizing progress bars during the training process.

## Dataset

The model was trained using the **Real to Ghibli Image Dataset**.

* **Source:** [Kaggle - Real to Ghibli Image Dataset (5K Paired Images)](https://www.kaggle.com/datasets/shubham1921/real-to-ghibli-image-dataset-5k-paired-images)

## Model Architecture

The core of the project is a CycleGAN architecture with the following characteristics:

* **Generator:** A ResNet-based generator with 9 residual blocks. It utilizes `Upsample` layers combined with Convolutional layers instead of Transposed Convolutions to eliminate checkerboard artifacts in the output images.
* **Discriminator:** A PatchGAN discriminator that classifies 70x70 overlapping image patches as real or fake.
* **Loss Functions:** Uses a combination of Adversarial Loss (MSE), Cycle Consistency Loss (L1), and Identity Loss (L1) to stabilize training.

## Examples

| Real Image | Ghibli Style Image |
| :---: | :---: |
| ![Real Bear](figure/bear.jpg) | ![Ghibli Bear](figure/bear_ghibli.jpg) |
| ![Real Bus](figure/bus.jpg) | ![Ghibli Bus](figure/bus_ghibli.jpg) |
| ![Real Meeting](figure/meeting.jpg) | ![Ghibli Meeting](figure/meeting_ghibli.jpg) |
| ![Real Plane](figure/plane.jpg) | ![Ghibli Plane](figure/plane_ghibli.jpg) |
| ![Real Player](figure/player.jpg) | ![Ghibli Player](figure/player_ghibli.jpg) |

> **Note:** The project is still under development. These photos are some images from the COCO 2017 dataset.

## Usage

1.  **Training:** The `real2ghibli.ipynb` notebook contains the complete training pipeline. It loads the dataset, trains the model for a specified number of epochs, and saves the generator weights (`.pth` files).
2.  **Inference (GUI):** The `Interface.py` script launches the desktop application. It loads the trained model weights (e.g., `G_AB.pth`) and provides a user-friendly interface to convert images locally.

## License

This project is open-source and available for educational and personal use.