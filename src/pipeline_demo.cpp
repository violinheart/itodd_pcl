// ITODD + PCL 流水线 demo
// 流程: 读元数据 -> 深度反投影 -> 体素降采样 -> 统计离群点剔除
//       -> 模型按 GT 位姿变换进相机系 -> 存 PCD -> 回读验证
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include <pcl/common/transforms.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>

#include "itodd_loader.h"

// 手动算质心: 所有点坐标求和取平均(累加用 double 防精度损失)
static Eigen::Vector3d centroidOf(const pcl::PointCloud<pcl::PointXYZ>& cloud) {
  Eigen::Vector3d c = Eigen::Vector3d::Zero();
  for (const auto& p : cloud.points) c += p.getVector3fMap().cast<double>();
  return c / static_cast<double>(cloud.size());
}

int main(int argc, char** argv) {
  // 默认: ~/bop_datasets/itodd 的 val/000001 场景第 3 帧; 可用参数覆盖
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
  const std::string root = argc > 1 ? argv[1] : home + "/bop_datasets/itodd";
  const std::string scene_id = argc > 2 ? argv[2] : "000001";
  const int im_id = argc > 3 ? std::stoi(argv[3]) : 3;
  const std::string scene_dir = root + "/val/" + scene_id;

  // ---- 1. 元数据: 相机参数 + GT 位姿 ----
  const auto cameras = itodd::loadSceneCamera(scene_dir);
  const auto gts = itodd::loadSceneGT(scene_dir);
  if (!cameras.count(im_id) || !gts.count(im_id)) {
    std::cerr << "im_id=" << im_id << " 在该场景无相机参数或真值\n";
    return 1;
  }
  const auto& cam = cameras.at(im_id);
  const auto& frame_gts = gts.at(im_id);
  std::cout << "场景 val/" << scene_id << " 帧 " << im_id
            << ": 可见目标 " << frame_gts.size() << " 个 (obj_id=";
  for (const auto& g : frame_gts) std::cout << g.obj_id << " ";
  std::cout << "), depth_scale=" << cam.depth_scale << "\n";

  // ---- 2. 深度 TIFF -> 相机系点云 ----
  const auto depth = itodd::loadDepthTiff(scene_dir + "/depth/" + itodd::imFileName(im_id));
  auto scene = itodd::backproject(depth, cam.K, cam.depth_scale);
  float z_min = scene->points[0].z, z_max = scene->points[0].z;
  for (const auto& p : scene->points) {
    z_min = std::min(z_min, p.z);
    z_max = std::max(z_max, p.z);
  }
  std::cout << "深度图 " << depth.width << "x" << depth.height
            << " -> 场景点云 " << scene->size() << " 点"
            << ", 深度范围 [" << z_min << ", " << z_max << "] m\n";

  // ---- 3. PCL 滤波流水线 ----
  // 3a. VoxelGrid: 5mm 体素, 降采样同时去高频噪声
  pcl::PointCloud<pcl::PointXYZ>::Ptr down(new pcl::PointCloud<pcl::PointXYZ>);
  pcl::VoxelGrid<pcl::PointXYZ> vg;
  vg.setInputCloud(scene);
  vg.setLeafSize(0.005f, 0.005f, 0.005f);
  vg.filter(*down);
  std::cout << "VoxelGrid(5mm): " << scene->size() << " -> " << down->size() << "\n";

  // 3b. StatisticalOutlierRemoval: 每个点与最近 30 个邻居比距离,
  //     距离超出均值+1 倍标准差的点剔除(去掉孤立飞点)
  pcl::PointCloud<pcl::PointXYZ>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZ>);
  pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
  sor.setInputCloud(down);
  sor.setMeanK(30);
  sor.setStddevMulThresh(1.0);
  sor.filter(*filtered);
  std::cout << "SOR(meanK=30, std=1.0): " << down->size() << " -> " << filtered->size() << "\n";

  // ---- 4. 模型按 GT 位姿变换进相机系 ----
  const auto& gt = frame_gts.front();
  auto model = itodd::loadModel(root + "/models", gt.obj_id);
  char obj_name[32];
  std::snprintf(obj_name, sizeof(obj_name), "obj_%06d", gt.obj_id);
  std::cout << "模型 " << obj_name << ": " << model->size() << " 顶点\n";

  // 模型顶点单位是毫米, GT 平移也是毫米: 必须同单位下做 R*p + t
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();  // model -> camera (毫米系)
  T.block<3, 3>(0, 0) = gt.R;
  T.block<3, 1>(0, 3) = gt.t;  // 注意: 保持毫米, 别急着 /1000!
  pcl::PointCloud<pcl::PointXYZ>::Ptr model_in_cam(new pcl::PointCloud<pcl::PointXYZ>);
  pcl::transformPointCloud(*model, *model_in_cam, T.cast<float>());
  // 变换完整体缩放到米, 与场景点云同单位
  for (auto& p : model_in_cam->points) p.getVector3fMap() *= 0.001f;

  // ---- 5. 存 PCD ----
  pcl::io::savePCDFileBinary("scene_raw.pcd", *scene);
  pcl::io::savePCDFileBinary("scene_filtered.pcd", *filtered);
  pcl::io::savePCDFileBinary("model_in_cam.pcd", *model_in_cam);
  std::cout << "已保存 scene_raw.pcd / scene_filtered.pcd / model_in_cam.pcd\n";

  // ---- 6. 回读验证 + 质心 sanity check ----
  pcl::PointCloud<pcl::PointXYZ> check;
  pcl::io::loadPCDFile("scene_filtered.pcd", check);
  std::cout << "回读 scene_filtered.pcd: " << check.size()
            << (check.size() == filtered->size() ? " 点, 一致 ✓" : " 点, 不一致 ✗") << "\n";

  const Eigen::Vector3d c_scene = centroidOf(*filtered);
  const Eigen::Vector3d c_model = centroidOf(*model_in_cam);
  std::cout << "场景(滤波后)质心: (" << c_scene[0] << ", " << c_scene[1] << ", " << c_scene[2] << ")\n";
  std::cout << "模型(GT 位姿)质心: (" << c_model[0] << ", " << c_model[1] << ", " << c_model[2] << ")\n";
  std::cout << "两质心距离: " << (c_scene - c_model).norm() << " m\n";
  return 0;
}
