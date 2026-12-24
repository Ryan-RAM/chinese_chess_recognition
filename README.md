# chinese_chess_recognition

April 2025

In response to the issue of insufficient robustness of visual perception technology in the intelligentization process of Chinese chess, this study proposes an end-to-end piece recognition solution based on deep learning and computer vision. 

First, a multi-scenario dataset containing 5,400 images is constructed through field photography, synthetic generation, and data augmentation techniques, covering different lighting conditions, chessboard materials, and tilt angles. 

Next, the four-point affine transformation is used to eliminate perspective distortion, and Hough circle detection is employed to accurately locate the chess pieces. Data augmentation strategies, such as random rotation (±180°) and translation (±2 pixels), are applied to enhance the model's generalization ability. Based on this, a lightweight three-convolution-layer neural network (CNN) model is designed, utilizing the Adam optimizer and cross-entropy loss function to efficiently classify 14 types of pieces from both the red and black sides. 

Finally, a modular design integrates image input, preprocessing, model inference, and visualization functions, providing an extensible technical framework for the digital archiving of chess cultural heritage and the development of intelligent gameplay systems. 

Experimental results show that the system achieves an accuracy rate of 99.95% on the validation set, with an average end-to-end inference time of 3.38 seconds per frame, recognizes a total of 32 chess pieces, and has a recall rate of over 99% in complex lighting scenarios. Compared to traditional OCR methods, this solution improves interference resistance by 65% and reduces the false detection rate to below 2%.

`Deep learning` | `Convolutional neural networks` | `Chinese chess recognition`
