import dlib
import cv2
import numpy as np
from mtcnn import MTCNN

# 初始化模型路径
predictor_path = "./face-recognition/shape_predictor_68_face_landmarks.dat"  # 需提前下载预训练模型
input_image = "./dataset/face_train/images/generated_003.png"
output_image = "./face-recognition/output_landmarks.png"

# 初始化人脸检测器和特征点预测器
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)
face_detector = MTCNN()

def face_recognize(input_image, output_path):
    # 读取图片
    img = cv2.imread(input_image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 转换为灰度图提高检测效率

    # 人脸检测
    faces = detector(gray, 1)  # 参数1表示上采样一次以检测更多人脸
    faces_bbxs = face_detector.detect_faces(image=img)

    # 遍历所有检测到的人脸
    for face in faces:
        # 获取68个特征点坐标
        landmarks = predictor(gray, face)
        
        # 将dlib对象转换为numpy数组
        landmarks_points = [(p.x, p.y) for p in landmarks.parts()]
        
        # 绘制所有特征点（红色圆点）
        # for (x, y) in landmarks_points:
        #     cv2.circle(img, (x, y), 2, (0, 0, 255), -1)
        
    if(np.size(faces_bbxs) == 0):
        return -1
    x, y, w, h = faces_bbxs[0]['box']
    bbx = [x, y, x+w, y+h]

    if len(faces) == 0 or bbx is None or landmarks is None or landmarks_points is None or len(landmarks_points) == 0:
        return -1
    # cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    annotation = {
        "bbox": bbx,
        "landmarks": landmarks_points,
    }

    np.save(output_path, annotation)
    # cv2.imwrite(output_path, img)  # 保存带有特征点的图片

    return 0
    # cv2.imshow("Landmarks", img)
    # cv2.waitKey(0)

# face_recognize(input_image, output_image)