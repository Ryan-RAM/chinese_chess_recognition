# -*- coding: utf-8 -*-

import cv2
from keras import layers, models
import numpy as np
import os
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import KFold

os.environ["CUDA_VISIBLE_DEVICES"]="0"

labels = os.listdir('./data/train')
img_size = 60

def get_data(data_dir):
    data = [] 
    for label in labels: 
        path = os.path.join(data_dir, label)
        num_labels = labels.index(label)
        for img in os.listdir(path):
            img_array = cv2.imread(os.path.join(path, img))[...,::-1] # BGR to RGB 格式转换
            img_array = cv2.resize(img_array, (img_size, img_size)) # 同意调整img大小-
            data.append([img_array, num_labels])
    return np.array(data, dtype=object)

train = get_data('./data/train')
val = get_data('./data//test')

x_train = []
y_train = []
x_val = []
y_val = []

for img_array, label in train:
    x_train.append(img_array)
    y_train.append(label)

for img_array, label in val:
    x_val.append(img_array)
    y_val.append(label)

# 数据归一化
x_train = np.array(x_train) / 255
x_val = np.array(x_val) / 255

x_train.reshape(-1, img_size, img_size, 1)
y_train = np.array(y_train)

x_val.reshape(-1, img_size, img_size, 1)
y_val = np.array(y_val)

# 模型定义
model = models.Sequential()
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(128, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Flatten())
model.add(layers.Dense(128, activation='relu'))
model.add(layers.Dense(14, activation='softmax'))

model.summary()
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# model = keras.models.load_model('chess-cnn.h5')

# 模型训练
epochs = 10
history = model.fit(x_train, y_train, epochs=epochs, validation_data=(x_val, y_val))

model.save('chess-cnn.h5')

# 模型评估
print("验证集准确率:", model.evaluate(x_val, y_val)[1])

accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(epochs)

plt.figure(figsize=(18, 18))
plt.subplot(2, 2, 1)
plt.plot(epochs_range, accuracy, label='Training Accuracy')
plt.plot(epochs_range, val_accuracy, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(2, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()


# 预测
Y_pred = model.predict(x_val)
y_pred = np.argmax(Y_pred, axis=1)

# 混淆矩阵计算和展示
cm = confusion_matrix(y_val, y_pred)
precision_score = precision_score(y_val, y_pred, average='macro')
print("Precision Score:", precision_score)
recall_score = recall_score(y_val, y_pred, average='macro')
print("Recall Score:", recall_score)    

num_labels = len(labels)

plt.figure(figsize=(16, 16))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()

tick_marks = np.arange(num_labels)
plt.xticks(tick_marks, labels, rotation=45)
plt.yticks(tick_marks, labels)

thresh = cm.max() / 2.
for x in range(num_labels):
    for y in range(num_labels):
        plt.text(y, x, format(cm[x, y], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[x, y] > thresh else "black")

plt.tight_layout()
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.jpg')

plt.show()


# 交叉验证

n_folds=9
scores, histories = [], []
kfold = KFold(n_folds, shuffle=True)
for train_ix, test_ix in kfold.split(x_train):
    trainX, trainY, testX, testY = x_train[train_ix,], y_train[train_ix,], x_train[test_ix,], y_train[test_ix,]
    history = model.fit(trainX, trainY, epochs=10, validation_data=(testX, testY))
    _, acc = model.evaluate(testX, testY)
    scores.append(acc)
    histories.append(history)

print("Scores for each fold:", scores)
print("Average accuracy across folds:", np.mean(scores))
print("Standard deviation of accuracy across folds:", np.std(scores))

# 绘制每个折的训练和验证准确率
plt.figure(figsize=(15, 15))
for i, history in enumerate(histories):
    plt.subplot(3, 3, i + 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(f'Fold {i + 1} Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
plt.tight_layout()
plt.show()

# 绘制每个折的训练和验证损失
plt.figure(figsize=(15, 15))
for i, history in enumerate(histories):
    plt.subplot(3, 3, i + 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'Fold {i + 1} Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
plt.tight_layout()
plt.show()  
