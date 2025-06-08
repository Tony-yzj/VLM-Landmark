import os
import numpy as np
import trimesh
import shutil
import random
from sklearn.decomposition import PCA
from tqdm import tqdm
from PIL import Image

def collect_neutral_models(root_dir):
    """收集所有人员的中性表情模型路径"""
    neutral_paths = []
    
    # 遍历所有年度目录
    for year in os.listdir(root_dir):
        year_dir = os.path.join(root_dir, year)
        if not os.path.isdir(year_dir):
            continue
        
        # 遍历年度目录下的所有人物
        for person in os.listdir(year_dir):
            person_dir = os.path.join(year_dir, person, "output")
            neutral_path = os.path.join(person_dir, "0000", "Head", "textures", "0.obj")
            landmark_path = os.path.join(person_dir, "0000", "Head", "textures", "landmarks.npy")
            
            if os.path.exists(neutral_path) and os.path.exists(landmark_path):
                neutral_paths.append((neutral_path, landmark_path))

    
    if len(neutral_paths) < 10:  # 至少需要10个样本
        raise ValueError("样本数量不足，需要至少10个不同人物")
    
    return neutral_paths

def validate_meshes(meshes):
    """验证所有网格拓扑结构一致"""
    base_mesh = meshes[0]
    for i, mesh in enumerate(meshes[1:]):
        if mesh.vertices.shape != base_mesh.vertices.shape:
            raise ValueError(f"顶点数量不一致于模型{i}")
        if not np.allclose(mesh.faces, base_mesh.faces):
            raise ValueError(f"面拓扑不一致于模型{i}")

def validate_landmarks(landmarks):
    base_shape = landmarks[0].shape
    for i, lm in enumerate(landmarks[1:]):
        if lm.shape != base_shape:
            raise ValueError(f"特征点{i}维度不一致")
    # 归一化处理（中心化）
    landmarks = [lm - lm.mean(axis=0) for lm in landmarks]

def process_population(neutral_paths, output_dir, data_size):

    # # 检查是否已存在PCA模型
    # if(os.path.exists(os.path.join(output_dir, "population_pca.npz"))):
    #     print("PCA模型已存在，跳过处理")
    #     pca_params = np.load(os.path.join(output_dir, "population_pca.npz"))
    #     mean = pca_params['mean']
    #     components = pca_params['components']
    #     explained_variance = pca_params['explained_variance']
    #     vertex_dim = pca_params['vertex_dim']
    #     # 初始化PCA模型（主成分数量需与保存时一致）
    #     n_components = components.shape[0]
    #     pca = PCA(n_components=n_components)
    #     base_mesh = trimesh.load(os.path.join(output_dir, "mean_face.obj"))

    #     # 手动设置模型参数
    #     pca.mean_ = mean
    #     pca.components_ = components
    #     pca.n_components_ = n_components
    #     pca.explained_variance_ = explained_variance

    #     generate_new_faces(base_mesh, pca, mean, vertex_dim, output_dir, neutral_paths, data_size)
    #     return
    
    """处理整个人群数据生成PCA模型"""
    # 1. 加载所有中性模型
    meshes, landmarks = [], []
    for mesh_path, lm_path in tqdm(neutral_paths, desc="加载数据"):
        meshes.append(trimesh.load(mesh_path))
        landmarks.append(np.load(lm_path))
    
    # 2. 验证模型一致性
    validate_meshes(meshes)
    validate_landmarks(landmarks)

    vertex_vector = np.array([m.vertices.flatten().astype(np.float32) for m in meshes])
    lm_vector = np.array([l.flatten().astype(np.float32) for l in landmarks])
    combined = np.array([np.concatenate([v, l]) for v, l in zip(vertex_vector, lm_vector)])

    # 3. 计算平均人脸
    base_vertex_shape = meshes[0].vertices.shape
    base_lm_shape = landmarks[0].shape
    vertex_dim = base_vertex_shape[0] * base_vertex_shape[1]
    combined_matrix = np.vstack(combined)
    mean_combined = combined_matrix.mean(axis=0)
    # vertices_stack = np.array([m.vertices.flatten().astype(np.float32) for m in meshes])
    # mean_face = vertices_stack.mean(axis=0)
    
    # 4. 计算个体差异
    # deltas = vertices_stack - mean_face
    deltas = combined_matrix - mean_combined
    
    # 5. PCA建模
    pca = PCA(n_components=0.95)
    pca.fit(deltas)

    mean_face = mean_combined[:vertex_dim].reshape(base_vertex_shape)
    mean_landmarks = mean_combined[vertex_dim:].reshape(base_lm_shape)
    
    # 6. 保存模型和参数
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存平均人脸模型
    base_mesh = meshes[0].copy()
    base_mesh.vertices = mean_face.reshape(base_mesh.vertices.shape)
    base_mesh.export(os.path.join(output_dir, "mean_face.obj"))

    base_lm = landmarks[0].copy()
    base_lm = mean_landmarks.reshape(base_lm.shape)
    np.save(os.path.join(output_dir, "mean_landmark.npy"), base_lm)
    
    # 保存PCA模型
    np.savez(os.path.join(output_dir, "population_pca.npz"),
             mean=mean_combined,
             components=pca.components_,
             explained_variance=pca.explained_variance_,
             vertex_dim=vertex_dim,)
    
    # 7. 生成新人脸样本
    generate_new_faces(base_mesh, pca, mean_combined, vertex_dim, output_dir, neutral_paths, data_size)

def generate_new_faces(base_mesh, pca, mean_combined, vertex_dim, output_dir, neutral_paths, data_size):
    """生成并保存新人脸"""
    # 在3σ范围内采样
    coefficients = np.random.normal(
        scale=np.sqrt(pca.explained_variance_) * 1.8,  # 缩小采样范围
        size=(data_size, pca.n_components_)
    )
    
    # 创建通用材质
    new_material = trimesh.visual.material.SimpleMaterial(
        name="material_0",
        diffuse=(1.0, 1.0, 1.0, 1.0),
        ambient=(1.0, 1.0, 1.0, 1.0),
        specular=(0.0, 0.0, 0.0, 1.0)
    )
    
    for i, coeff in enumerate(coefficients):
        # 生成新人脸几何
        delta = pca.inverse_transform(coeff.reshape(1, -1)).flatten()
        new_combined = mean_combined + delta
        
        new_vertices = new_combined[:vertex_dim].reshape(base_mesh.vertices.shape)
        new_landmarks = new_combined[vertex_dim:].reshape(-1, 3) 
        
        # 创建新人脸网格
        new_mesh = trimesh.Trimesh(
            vertices=new_vertices,
            faces=base_mesh.faces,
            visual=trimesh.visual.TextureVisuals(
                uv=base_mesh.visual.uv,
                material=new_material,
            ),
            process=False
        )
        
        # 保存结果
        person_dir = os.path.join(output_dir, f"generated_{i:03d}")
        os.makedirs(person_dir, exist_ok=True)
        np.save(os.path.join(person_dir, "landmarks.npy"), new_landmarks)
        
        # 保存模型文件
        new_mesh.export(os.path.join(person_dir, "face.obj"),
                        header=None,
                        include_texture=True,
                        write_texture=False,
                        mtl_name='material.mtl')
        
        # 复制纹理和材质文件
        random_texture = neutral_paths[random.randint(0, 39)][0]
        src_texture = os.path.join(os.path.dirname(random_texture), "diffuse.1001.png")
        shutil.copy(src_texture, person_dir)
        
        mtl_content = f"""newmtl material_0
Ka 1.000 1.000 1.000
Kd 1.000 1.000 1.000
Ks 0.000 0.000 0.000
map_Kd diffuse.1001.png
"""
        with open(os.path.join(person_dir, "material.mtl"), 'w') as f:
            f.write(mtl_content)

def batch_process(root_dir, output_dir, data_size=1000):
    """批量处理流程"""
    # 收集所有中性模型
    neutral_paths = collect_neutral_models(root_dir)
    
    # 进行PCA建模和生成
    process_population(neutral_paths, output_dir, data_size)

if __name__ == "__main__":
    # 配置路径
    data_size = 100
    ROOT_DIR = "./data"      # 包含各年度人物的根目录
    OUTPUT_DIR = "./pca/output"  # 结果输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 开始处理
    batch_process(ROOT_DIR, OUTPUT_DIR, data_size)