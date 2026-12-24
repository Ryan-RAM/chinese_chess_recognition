# coding=utf-8

import numpy as np
import cv2
from cv2 import *
import os

#########################################
#   四点仿射变换
#########################################

def order_points(pts):
    pts = np.array(pts)
    # 初始化坐标点
    rect = np.zeros((4, 2), dtype="float32")

    # 获取左上角和右下角坐标点
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # 分别计算左上角和右下角的离散差值
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def four_point_transform(image, pts):
    # 获取坐标点，并将它们分离开来
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # 计算新图片的宽度值，选取水平差值的最大值
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # 计算新图片的高度值，选取垂直差值的最大值
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # 构建新图片的4个坐标点
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    # 获取仿射变换矩阵并应用它
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    # 返回变换后的结果
    return warped

for f in ['begin','canju','p11','p12','p21','p22','p31','p32','p41','p42']:
    file = './pictures/' + f + '.jpg'
    image = cv2.imread(file)

    # 对原始图片进行变换

    if f == 'p11':
        warped = four_point_transform(image, [[71, 5], [1415, 10], [59, 1497], [1443, 1498]])
    if f == 'p12':
        warped = four_point_transform(image, [[70, 8], [1411, 11], [57, 1493], [1447, 1505]])
    if f == 'p21':
        warped = four_point_transform(image, [[98, 16], [1422, 13], [79, 1490], [1464, 1492]])
    if f == 'p22':
        warped = four_point_transform(image, [[99, 3], [1428, 14], [69, 1497], [1440, 1502]])
    if f == 'canju':
        warped = four_point_transform(image, [[80, 13], [1435, 11], [69, 1498], [1443, 1505]])
    if f == 'p41':
        warped = four_point_transform(image, [[95, 8], [1417, 16], [50, 1493], [1460, 1502]])
    if f == 'p42':
        warped = four_point_transform(image, [[55, 8], [1424, 8], [60, 1493], [1438, 1508]])
    if f == 'p31':
        warped = four_point_transform(image, [[78, 10], [1438, 8], [80, 1495], [1435, 1515]])
    if f == 'p32':
        warped = four_point_transform(image, [[65, 5], [1438, 8], [60, 1495], [1445, 1500]])
    if f == 'begin':
        warped = four_point_transform(image, [[60, 5], [1423, 3], [55, 1495], [1430, 1505]])

    warped = cv2.resize(warped, (1500, 1667))

    # 结果显示
    # cv2.imshow("Original", image)
    # cv2.imshow("Warped", warped)
    cv2.imwrite('{}_.jpg'.format(file[:-4]), warped)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

##########################################
#               寻找圆形（棋子）
##########################################

h0, w0 = 167, 167 # 棋子的高和宽

files = os.listdir("./samples/")
for n, filename in enumerate(files):
    print('\n', filename)
    img0 = cv2.imread("./samples/{}".format(filename))
    img = img0.copy()
    img = cv2.convertScaleAbs(img, alpha=3, beta=50)
    y0, x0, _ = img.shape

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    fil = cv2.medianBlur(gray, 3)  # 中值滤波

    circles = cv2.HoughCircles(fil, cv2.HOUGH_GRADIENT, 1, 124, param1=30, param2=30, minRadius=62, maxRadius=75)
    # 参数说明：输入图像，方法（类型），dp(dp=1时表示霍夫空间与输入图像空间的大小一致，dp=2时霍夫空间是输入图像空间的一半，以此类推)，最短距离-可以分辨是两个圆否则认为是同心圆 ,边缘检测时使用Canny算子的高阈值，中心点累加器阈值—候选圆心（霍夫空间内累加和大于该阈值的点就对应于圆心），检测到圆的最小半径，检测到圆的的最大半径

    print(circles.shape, circles, '\n')

    for circle in circles[0]:  # 遍历每一个圆
        x, y, r = int(circle[0]), int(circle[1]), int(circle[2]) 
        cv2.circle(img0, (x, y), 65, (0, 0, 255), 2)

    cv2.imshow('{}-{}'.format(n, filename), cv2.resize(img0, (900, 1000)))
    cv2.waitKey()
    cv2.destroyAllWindows()