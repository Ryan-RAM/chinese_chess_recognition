# coding=utf-8

import numpy as np
import keras
import cv2
from PIL import Image, ImageDraw, ImageFont
import os

#################################################

import time            # 程序开始时间
start = time.time()    # 程序开始时间,单位为秒
print("start_time:", start)

#################################################

chesses = {
    'r_b': '车',
    'n_b': '马',
    'b_b': '象',
    'a_b': '士',
    'k_b': '将',
    'c_b': '砲',
    'p_b': '卒',
    'r_w': '伡',
    'n_w': '傌',
    'b_w': '相',
    'a_w': '仕',
    'k_w': '帅',
    'c_w': '炮',
    'p_w': '兵'
}

def draw_box_string(img, x, y, string, textSize):
    """
    img: imread读取的图片;
    x,y:字符起始绘制的位置;
    string: 显示的文字;
    return: img
    """
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    draw = ImageDraw.Draw(img)
    # simhei.ttf 是字体，你如果没有字体，需要下载
    font = ImageFont.truetype("simhei.ttf", textSize, encoding="utf-8")
    draw.text((x, y - 50), string, (192, 192, 192), font=font)
    img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return img

model = keras.models.load_model('chess-cnn.h5')
# model = keras.models.load_model('chess-resnet.h5')
lables = os.listdir('./data/train')
img_size = 60

for filename in ['samples/canju_.jpg', 'samples/begin_.jpg']:
    board = cv2.imread("./{}".format(filename))
    y00, x00, _ = board.shape # 棋盘的高和宽

    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    fil = cv2.medianBlur(gray, 3)  # 中值滤波

    circles = cv2.HoughCircles(fil, cv2.HOUGH_GRADIENT, 1, 124, param1=30, param2=30, minRadius=62, maxRadius=75)
    # 检测圆，参数说明：输入图像，方法（类型），dp(dp=1时表示霍夫空间与输入图像空间的大小一致，dp=2时霍夫空间是输入图像空间的一半，以此类推)，最短距离-可以分辨是两个圆否则认为是同心圆 ,边缘检测时使用Canny算子的高阈值，中心点累加器阈值—候选圆心（霍夫空间内累加和大于该阈值的点就对应于圆心），检测到圆的最小半径，检测到圆的的最大半径

    # print(circles.shape, circles, '\n')

    board1 = board[...,::-1] # RGB格式

    for circle in circles[0]:  # 遍历每一个圆
        x, y, r = int(circle[0]), int(circle[1]), int(circle[2]) 
        chess = board1[max(0, y-65):min(y00, y+65), max(x-65, 0):min(x00, x+65)]     
        x0, y0, _ = chess.shape
        chess = cv2.resize(chess, (img_size, img_size))
        # chess = cv2.circle(chess, (img_size//2, img_size//2), img_size, (0, 0, 0), img_size)

        x_validation = []
        x_validation.append(chess)        
        x_validation = np.array(x_validation) / 255
        x_validation.reshape(-1, img_size, img_size, 1)
        predict_x = model.predict(x_validation, verbose=0) 
        predictions = np.argmax(predict_x, axis=1)
        predictions = predictions.reshape(1, -1)[0]
        this_chess = lables[predictions[0]]

        cv2.circle(board, (x, y), 65, (192, 192, 192), 1)
        board = draw_box_string(board, x-26, y+28, chesses[this_chess], 50)

    cv2.imwrite('read_' + filename.split('/')[-1], board)
    cv2.imshow('Read Chess Board', board)
    cv2.waitKey()
    cv2.destroyAllWindows()
    #################################################

    end = time.time()        # 程序结束时间
    print("end_time:", end)
    run_time = end - start   # 程序的运行时间，单位为秒
    print("run_time:", run_time)

    #################################################