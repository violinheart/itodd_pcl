// 顺序 RANSAC 平面抠取 —— 工业界常规做法
// 与 region_growing 版的区别: 不用法向, 纯距离阈值,
// 每次从剩余点云里抠最大平面, 抠到不够大为止
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <pcl/common/common.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/segmentation/sac_segmentation.h>

#include "itodd_loader.h"

namespace {
const float kLeafSize = 0.005f;   // 与 region_growing 版相同, 公平对比
const float kDistThr = 0.005f;    // 5mm 内点容差
const int kMinPlane = 300;        // 平面最少点数, 与 region_growing 版一致
const int kMaxIters = 100;        // 单次 RANSAC 迭代上限
const int kMaxPlanes = 10;        // 最多抠几个平面

const unsigned char kPalette[][3] = {
    {230, 50, 50}, {60, 180, 75}, {0, 130, 200}, {245, 130, 48},
    {145, 30, 180}, {70, 240, 240}, {255, 225, 25}, {240, 50, 230}};

Eigen::Vector3d centroidOf(const pcl::PointCloud<pcl::PointXYZ>& cloud) {
  Eigen::Vector3d c = Eigen::Vector3d::Zero();
  for (const auto& p : cloud.points) c += p.getVector3fMap().cast<double>();
  return c / static_cast<double>(cloud.size());
}
}  // namespace

int main(int argc, char** argv) {
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
  const std::string root = argc > 1 ? argv[1] : home + "/bop_datasets/itodd";
  const std::string scene_id = argc > 2 ? argv[2] : "000001";
  const int im_id = argc > 3 ? std::stoi(argv[3]) : 3;
  const std::string scene_dir = root + "/val/" + scene_id;

  const auto cameras = itodd::loadSceneCamera(scene_dir);
  const auto depth = itodd::loadDepthTiff(scene_dir + "/depth/" + itodd::imFileName(im_id));
  auto scene = itodd::backproject(depth, cameras.at(im_id).K, cameras.at(im_id).depth_scale);

  pcl::PointCloud<pcl::PointXYZ>::Ptr down(new pcl::PointCloud<pcl::PointXYZ>);
  pcl::VoxelGrid<pcl::PointXYZ> vg;
  vg.setInputCloud(scene);
  vg.setLeafSize(kLeafSize, kLeafSize, kLeafSize);
  vg.filter(*down);
  std::cout << "降采样: " << scene->size() << " -> " << down->size() << "\n";

  const auto t0 = std::chrono::steady_clock::now();

  // 顺序抠平面: 每次对"剩余点云"跑 RANSAC, 内点成为一个平面
  pcl::PointCloud<pcl::PointXYZ>::Ptr remaining = down;
  std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> planes;
  std::vector<pcl::ModelCoefficients> coeffs_all;
  for (int i = 0; i < kMaxPlanes && remaining->size() >= static_cast<size_t>(kMinPlane); ++i) {
    pcl::SACSegmentation<pcl::PointXYZ> sac;
    sac.setInputCloud(remaining);
    sac.setModelType(pcl::SACMODEL_PLANE);
    sac.setMethodType(pcl::SAC_RANSAC);
    sac.setDistanceThreshold(kDistThr);
    sac.setMaxIterations(kMaxIters);
    pcl::PointIndices inliers;
    pcl::ModelCoefficients coeffs;
    sac.segment(inliers, coeffs);
    if (inliers.indices.size() < static_cast<size_t>(kMinPlane)) break;

    pcl::PointCloud<pcl::PointXYZ>::Ptr plane(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr rest(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::ExtractIndices<pcl::PointXYZ> ei;
    ei.setInputCloud(remaining);
    pcl::PointIndices::Ptr idx(new pcl::PointIndices(inliers));
    ei.setIndices(idx);
    ei.filter(*plane);            // 内点 = 本平面
    ei.setNegative(true);
    ei.filter(*rest);             // 外点 = 继续抠

    planes.push_back(plane);
    coeffs_all.push_back(coeffs);
    remaining = rest;

    Eigen::Vector4f mn, mx;
    pcl::getMinMax3D(*plane, mn, mx);
    const Eigen::Vector3d cen = centroidOf(*plane);
    std::cout << "plane_" << i << ": " << plane->size() << " 点, 质心 ("
              << cen[0] << ", " << cen[1] << ", " << cen[2] << ")\n"
              << "         方程 " << coeffs.values[0] << "x + " << coeffs.values[1]
              << "y + " << coeffs.values[2] << "z + " << coeffs.values[3] << " = 0\n";
  }
  const auto t1 = std::chrono::steady_clock::now();

  pcl::io::savePCDFileBinary("ransac_others.pcd", *remaining);
  std::cout << "共抠出 " << planes.size() << " 个平面, 剩余 " << remaining->size()
            << " 点 -> ransac_others.pcd\n"
            << "分割耗时: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count()
            << " ms (不含法向估计——本方法不需要)\n";

  for (size_t i = 0; i < planes.size(); ++i) {
    char name[64];
    std::snprintf(name, sizeof(name), "ransac_plane_%02zu.pcd", i);
    pcl::io::savePCDFileBinary(name, *planes[i]);
  }

  // 导出可视化文本(标签: 平面编号, -1=剩余)
  FILE* f = std::fopen("ransac_planes.txt", "w");
  std::fprintf(f, "x y z r g b label\n");
  for (size_t i = 0; i < planes.size(); ++i) {
    const unsigned char* rgb = kPalette[i % 8];
    for (const auto& p : planes[i]->points)
      std::fprintf(f, "%f %f %f %d %d %d %d\n", p.x, p.y, p.z,
                   rgb[0], rgb[1], rgb[2], static_cast<int>(i));
  }
  for (const auto& p : remaining->points)
    std::fprintf(f, "%f %f %f 128 128 128 -1\n", p.x, p.y, p.z);
  std::fclose(f);
  std::cout << "可视化数据 -> ransac_planes.txt\n";
  return 0;
}
