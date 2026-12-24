# 分割各个棋子，随机平移、旋转，每个棋子生成500个样本

# # coding=utf-8

import numpy as np
import cv2
import os
from random import randint

# 从 ./pictures 生成

h00, w00 = 167, 167

ORIGIN11 = np.mat(
    np.array(
        [
            ['r_b', 'n_b', 'b_b', 'a_b', 'k_b', 'a_b', 'b_b', 'n_b', 'r_b'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 'c_b', 0, 0, 0, 0, 0, 'c_b', 0],
            ['p_b', 0, 'p_b', 0, 'p_b', 0, 'p_b', 0, 'p_b'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['p_w', 0, 'p_w', 0, 'p_w', 0, 'p_w', 0, 'p_w'],
            [0, 'c_w', 0, 0, 0, 0, 0, 'c_w', 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['r_w', 'n_w', 'b_w', 'a_w', 'k_w', 'a_w', 'b_w', 'n_w', 'r_w'],
        ]
    )
)

ORIGIN12 = np.mat(
    np.array(
        [
            ['r_w', 'n_w', 'b_w', 'a_w', 'k_w', 'a_w', 'b_w', 'n_w', 'r_w'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 'c_w', 0, 0, 0, 0, 0, 'c_w', 0],
            ['p_w', 0, 'p_w', 0, 'p_w', 0, 'p_w', 0, 'p_w'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['p_b', 0, 'p_b', 0, 'p_b', 0, 'p_b', 0, 'p_b'],
            [0, 'c_b', 0, 0, 0, 0, 0, 'c_b', 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['r_b', 'n_b', 'b_b', 'a_b', 'k_b', 'a_b', 'b_b', 'n_b', 'r_b']
        ]
    )
)

ORIGIN21 = np.mat(
    np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['b_w', 'c_w', 0, 'a_w', 'k_w', 'a_w', 0, 'c_w', 'b_w'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['r_w', 0, 0, 'n_w', 0, 'n_w', 0, 0, 'r_w'],
            ['r_b', 0, 0, 'n_b', 0, 'n_b', 0, 0, 'r_b'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['b_b', 'c_b', 0, 'a_b', 'k_b', 'a_b', 0, 'c_b', 'b_b'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0]
        ]
    )
)

ORIGIN22 = np.mat(
    np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['b_b', 'c_b', 0, 'a_b', 'k_b', 'a_b', 0, 'c_b', 'b_b'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['r_b', 0, 0, 'n_b', 0, 'n_b', 0, 0, 'r_b'],
            ['r_w', 0, 0, 'n_w', 0, 'n_w', 0, 0, 'r_w'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            ['b_w', 'c_w', 0, 'a_w', 'k_w', 'a_w', 0, 'c_w', 'b_w'],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0]
        ]
    )
)

for j in ['11', '12', '21', '22']:

    filename = 'samples/p{}_.jpg'.format(j)
    ORIGIN = eval('ORIGIN{}'.format(j))

    img0 = cv2.imread("./{}".format(filename))
    img = cv2.imread("./{}".format(filename))
    y00, x00, _ = img.shape

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    fil = cv2.medianBlur(gray, 3)  # 中值滤波

    circles = cv2.HoughCircles(fil, cv2.HOUGH_GRADIENT, 1, 124, param1=30, param2=30, minRadius=62, maxRadius=75)
    # 参数说明：输入图像，方法（类型），dp(dp=1时表示霍夫空间与输入图像空间的大小一致，dp=2时霍夫空间是输入图像空间的一半，以此类推)，最短距离-可以分辨是两个圆否则认为是同心圆 ,边缘检测时使用Canny算子的高阈值，中心点累加器阈值—候选圆心（霍夫空间内累加和大于该阈值的点就对应于圆心），检测到圆的最小半径，检测到圆的的最大半径

    # print(circles.shape, circles, '\n')

    for circle in circles[0]:  # 遍历每一个圆
        x, y, r = int(circle[0]), int(circle[1]), int(circle[2]) 
        img = img0[max(0, y-65):min(y00, y+65), max(x-65, 0):min(x00, x+65)] 
        chess = ORIGIN[int(y//h00), int(x//w00)]
        
        h0, w0, _ = img.shape
        x0 = w0//2
        y0 = h0//2
        center = (x0, y0)

        for i in range(50):        
            if i > 40:
                path = './data/test/{}/'.format(chess)
            else:
                path = './data/train/{}/'.format(chess)
                
            img_copy = img.copy()

            M = cv2.getRotationMatrix2D(center, randint(-180, 180), 1)
            changed = cv2.warpAffine(img_copy, M, (w0, h0))

            M = np.float32([[1, 0, randint(-2, 2)], [0, 1, randint(-2, 2)]])
            changed = cv2.warpAffine(changed, M, (w0, h0))

            changed = cv2.resize(changed, (70, 70))

            if not os.path.exists(path):
                os.makedirs(path) 
            cv2.imwrite(os.path.join(path, '{}-{}.jpg'.format(randint(1, 10e8), j)), changed)

