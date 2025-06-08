import cv2
import dlib
import numpy as np
import trimesh
from matplotlib import pyplot as plt

# 配置参数
OBJ_PATH = './data/dd2024/baseMod/output/0000/Head/textures/0.obj'
TEXTURE_IMG = './data/dd2024/baseMod/output/0000/Head/textures/diffuse.1001.png'
DLIB_MODEL = './face-recognition/shape_predictor_68_face_landmarks.dat'

def read_obj_with_uv(file_path):
    """读取带UV坐标的OBJ文件 """
    vertices = []
    texcoords = []
    faces = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith('v '):
                vertices.append(list(map(float, line.split()[1:4])))
            elif line.startswith('vt '):
                texcoords.append(list(map(float, line.split()[1:3])))
            elif line.startswith('f '):
                face = []
                for v in line.split()[1:]:
                    indices = list(map(int, v.split('/')))
                    face.append((indices[0]-1, indices[1]-1))  # 转为0-based索引
                faces.append(face)
    return np.array(vertices), np.array(texcoords), faces

def detect_2d_landmarks(img_path):
    """Dlib检测2D人脸关键点 """
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(DLIB_MODEL)
    
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    
    if len(faces) == 0:
        raise ValueError("未检测到人脸")
    
    landmarks = predictor(gray, faces[0])
    return np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(68)]), img.shape

def uv_to_3d_mapping(uv_coords, texcoords, vertices):
    """UV坐标到3D顶点映射 """
    closest_indices = []
    for (u, v) in uv_coords:
        # 将2D坐标归一化到[0,1]
        u_norm = u / texture_width
        v_norm = 1- v / texture_height
        # 查找最近UV点
        distances = np.linalg.norm(texcoords - [u_norm, v_norm], axis=1)
        closest_idx = np.argmin(distances)
        closest_indices.append(closest_idx)
    return vertices[closest_indices]

def visualize_3d_model(vertices, landmarks_3d):
    """3D可视化 """
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制完整网格
    mesh = trimesh.load(OBJ_PATH)
    ax.plot_trisurf(
        mesh.vertices[:,0], mesh.vertices[:,1], mesh.vertices[:,2],
        triangles=mesh.faces, alpha=0.3, color='gray'
    )
    
    # 标注特征点
    ax.scatter(
        landmarks_3d[:,0], landmarks_3d[:,1], landmarks_3d[:,2],
        c='red', s=50, marker='o', depthshade=False
    )
    
    # 标注序号
    for i, (x, y, z) in enumerate(landmarks_3d):
        ax.text(x, y, z, str(i), color='blue', fontsize=8)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.show()

if __name__ == "__main__":
    # 1. 读取3D模型数据
    vertices, texcoords, faces = read_obj_with_uv(OBJ_PATH)
    
    # 2. 检测2D特征点
    landmarks_2d, (texture_height, texture_width, _) = detect_2d_landmarks(TEXTURE_IMG)
    
    # 3. 映射到3D顶点
    landmarks_3d = uv_to_3d_mapping(landmarks_2d, texcoords, vertices)
    
    # 4. 可视化结果
    print(f"检测到 {len(landmarks_3d)} 个3D特征点")
    visualize_3d_model(vertices, landmarks_3d)