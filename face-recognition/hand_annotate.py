import trimesh
import pyvista as pv
from pyvistaqt import BackgroundPlotter
import numpy as np
import click
import os
from PIL import Image

class LandmarkMarker:
    def __init__(self, mesh_path, texture_path, landmark_size=0.1):
        self.mesh = trimesh.load(mesh_path)
        self.plotter = BackgroundPlotter()
        self.pv_mesh = pv.wrap(self.mesh)
        self.pv_mesh.actice_t_coords = self.mesh.visual.uv
        self.landmarks = []
        self.colors = []
        self.landmark_size = landmark_size
        self.texture = pv.Texture(texture_path)
        
        # 初始化交互设置
        self._setup_plotter()
        self._print_controls()

    def _setup_plotter(self):
        """配置可视化界面"""
        self.plotter.add_mesh(self.pv_mesh, texture=self.texture, opacity=1)
        self.plotter.view_isometric()
        self.plotter.enable_point_picking(
            callback=self._place_landmark,
            left_clicking=True,  # 左键触发
            show_point=False,    # 不显示默认标记点
            picker='hardware'    # 高性能拾取器
        )
        self.plotter.add_key_event('d', self._place_landmark)
        self.plotter.add_key_event('BackSpace', self._remove_last)

    def _place_landmark(self):
        """放置特征点"""
        if self.plotter.picked_point is not None:
            point = self.plotter.picked_point
            sphere = pv.Sphere(radius=self.landmark_size, center=point)
            self.landmarks.append(point)
            self.colors.append([1, 1, 0])  # 默认蓝色
            self.plotter.add_mesh(sphere, color='yellow', name=f"landmark_{len(self.landmarks)}")
            print(f"Landmark {len(self.landmarks)} placed at {np.round(point,3)}")

    def _remove_last(self):
        """删除最后一个特征点"""
        if self.landmarks:
            self.plotter.remove_actor(f"landmark_{len(self.landmarks)}")
            self.landmarks.pop()
            self.colors.pop()
            print(f"Removed landmark {len(self.landmarks)+1}")

    def _print_controls(self):
        """打印操作指南"""
        print("""Controls:
        Left Click - 放置特征点
        BackSpace  - 删除最后特征点
        q          - 保存并退出""")

    def save_landmarks(self, output_path):
        """保存标注结果"""
        np.save(output_path, np.array(self.landmarks))
        print(f"Saved {len(self.landmarks)} landmarks to {output_path}")

@click.command()
# @click.argument('mesh_path')
# @click.argument('output_path')
@click.option('--size', default=0.1, help='特征点显示大小')
def main(size):
    neutral_paths = []
    
    root_dir = "./data/"
    # 遍历所有年度目录
    for year in os.listdir(root_dir):
        year_dir = os.path.join(root_dir, year)
        if not os.path.isdir(year_dir):
            continue
        
        # 遍历年度目录下的所有人物
        for person in os.listdir(year_dir):
            person_dir = os.path.join(year_dir, person, "output")
            mesh_path = os.path.join(person_dir, "0000", "Head", "textures", "0.obj")
            
            if os.path.exists(mesh_path):
                output_path = os.path.join(person_dir, "0000", "Head", "textures", "landmarks.npy")
                if os.path.exists(output_path):
                    print(f"{output_path} already exists, skipping...")
                    continue
                texture_path = os.path.join(person_dir, "0000", "Head", "textures", "diffuse.1001.png")
                marker = LandmarkMarker(mesh_path, texture_path, size)
                marker.plotter.app.exec_()
                marker.save_landmarks(output_path)
                print(f"Finished processing {mesh_path}")

if __name__ == "__main__":
    main()