// ITODD (BOP 格式) C++ 数据加载器
// 负责三件事：场景元数据 JSON、16-bit TIFF 深度图、物体模型 PLY
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace itodd {

// 相机参数（scene_camera.json 里每帧一份）
struct CamParams {
  Eigen::Matrix3d K = Eigen::Matrix3d::Identity();  // 3x3 内参
  double depth_scale = 1.0;  // 深度图 uint16 值 × 此系数 = 毫米
};

// 单个目标的 6D 真值（scene_gt.json 里每帧可能有多个）
struct GT {
  int obj_id = -1;
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();  // model -> camera, 行主序
  Eigen::Vector3d t = Eigen::Vector3d::Zero();      // 平移, 单位毫米!
};

// 单通道深度图（统一转成 float，单位: 毫米 × depth_scale 之前的原始物理量）
// ITODD 实际是 32-bit float TIFF（值≈728 这种毫米数），也兼容 16-bit 无符号
struct DepthImage {
  std::vector<float> data;  // 单位 mm
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

// im_id 3 -> "000003.tif"（BOP 的 6 位补零命名）
std::string imFileName(int im_id);

// 读 <scene_dir>/scene_camera.json
std::map<int, CamParams> loadSceneCamera(const std::string& scene_dir);

// 读 <scene_dir>/scene_gt.json
std::map<int, std::vector<GT>> loadSceneGT(const std::string& scene_dir);

// 用 libtiff 读 TIFF（ITODD 深度图是 32-bit float, 灰度图 8-bit 别走这里）
// 返回 float 毫米值; 16-bit 无符号也兼容(常见于其他 BOP 数据集)
DepthImage loadDepthTiff(const std::string& path);

// 深度图 -> 相机坐标系点云（单位米；depth=0 视为无效跳过）
// 反投影: x = (u - cx) * z / fx,  y = (v - cy) * z / fy,  z = depth(mm) * scale / 1000
pcl::PointCloud<pcl::PointXYZ>::Ptr backproject(
    const DepthImage& depth, const Eigen::Matrix3d& K, double depth_scale);

// 读 <models_dir>/obj_XXXXXX.ply（ASCII PLY，带法线；加载为纯几何点云）
pcl::PointCloud<pcl::PointXYZ>::Ptr loadModel(const std::string& models_dir, int obj_id);

}  // namespace itodd
