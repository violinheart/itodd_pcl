// 全分辨率 RANSAC 平面分割 + 深度图级掩码输出
// 不降采样: RANSAC 是 O(N×迭代数) 的距离计算, 1M 点直接跑, 秒级完成
// 流程: 全分辨率反投影(记录像素坐标) -> 顺序 RANSAC 拟合平面
//       -> 平面方程逐像素分类 -> 标签图 + 全分辨率物体点云
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <pcl/common/common.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/png_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/segmentation/sac_segmentation.h>

#include "itodd_loader.h"

namespace {
const float kDistThr = 0.005f;  // 5mm 内点容差
const int kMaxIters = 200;      // 单次 RANSAC 迭代上限
const int kMinPlane = 30000;    // 全分辨率下的最少内点数(约 3%)
const int kMaxPlanes = 1;       // 只抠板子(首个=内点最多); 齿轮顶面共面, 多抠会把物体吸进平面
const std::uint8_t kLabelInvalid = 0;
const std::uint8_t kLabelObject = 255;
}  // namespace

int main(int argc, char** argv) {
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
  const std::string root = argc > 1 ? argv[1] : home + "/bop_datasets/itodd";
  const std::string scene_id = argc > 2 ? argv[2] : "000001";
  const int im_id = argc > 3 ? std::stoi(argv[3]) : 3;
  const std::string out_dir = argc > 4 ? argv[4] : ".";
  const std::string scene_dir = root + "/val/" + scene_id;

  const auto cameras = itodd::loadSceneCamera(scene_dir);
  const auto cam = cameras.at(im_id);
  const auto depth = itodd::loadDepthTiff(scene_dir + "/depth/" + itodd::imFileName(im_id));

  // 全分辨率反投影, 同时记录每个点的像素坐标(掩码要落回图像)
  const double fx = cam.K(0, 0), cx = cam.K(0, 2);
  const double fy = cam.K(1, 1), cy = cam.K(1, 2);
  auto full = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>);
  std::vector<std::uint32_t> uv;  // 每点存 v*width+u
  full->reserve(depth.data.size());
  uv.reserve(depth.data.size());
  for (std::uint32_t v = 0; v < depth.height; ++v) {
    for (std::uint32_t u = 0; u < depth.width; ++u) {
      const float d = depth.data[static_cast<size_t>(v) * depth.width + u];
      if (!(d > 0.0f)) continue;
      const double z = d * cam.depth_scale / 1000.0;
      full->points.emplace_back(
          static_cast<float>((u - cx) * z / fx),
          static_cast<float>((v - cy) * z / fy),
          static_cast<float>(z));
      uv.push_back(v * depth.width + u);
    }
  }
  full->width = static_cast<std::uint32_t>(full->size());
  full->height = 1;
  std::cout << "全分辨率点云: " << full->size() << " 点 (无降采样)\n";

  const auto t0 = std::chrono::steady_clock::now();

  // 顺序 RANSAC 在全分辨率点云上抠平面
  pcl::PointCloud<pcl::PointXYZ>::Ptr remaining = full;
  std::vector<pcl::ModelCoefficients> planes;
  for (int i = 0; i < kMaxPlanes &&
              remaining->size() >= static_cast<size_t>(kMinPlane); ++i) {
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

    char name[64];
    std::snprintf(name, sizeof(name), "%s/board_plane_%02d.pcd", out_dir.c_str(), i);
    pcl::PointCloud<pcl::PointXYZ>::Ptr plane(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr rest(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::ExtractIndices<pcl::PointXYZ> ei;
    ei.setInputCloud(remaining);
    pcl::PointIndices::Ptr idx(new pcl::PointIndices(inliers));
    ei.setIndices(idx);
    ei.filter(*plane);
    ei.setNegative(true);
    ei.filter(*rest);
    pcl::io::savePCDFileBinary(name, *plane);

    planes.push_back(coeffs);
    remaining = rest;
    std::cout << "plane_" << i << ": " << plane->size() << " 点, 方程 "
              << coeffs.values[0] << "x + " << coeffs.values[1] << "y + "
              << coeffs.values[2] << "z + " << coeffs.values[3] << " = 0\n";
  }
  const auto t1 = std::chrono::steady_clock::now();
  std::cout << "RANSAC(全分辨率)耗时: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count()
            << " ms, 抠出 " << planes.size() << " 个平面\n";

  // 逐点分类: 距某平面 < 阈值 -> 该平面; 否则 -> 物体
  std::vector<std::uint8_t> pt_label(full->size(), kLabelObject);
  for (size_t i = 0; i < full->size(); ++i) {
    const auto& p = full->points[i];
    float best = kDistThr;
    for (size_t k = 0; k < planes.size(); ++k) {
      const auto& c = planes[k].values;
      const float d = std::abs(c[0] * p.x + c[1] * p.y + c[2] * p.z + c[3]);
      if (d < best) {
        best = d;
        pt_label[i] = static_cast<std::uint8_t>(k + 1);  // 平面 k -> 标签 k+1
      }
    }
  }

  // 标签图(1280x960, 8bit): 0=无效, 1..n=平面, 255=物体
  pcl::PointCloud<std::uint8_t> label_img;
  label_img.width = depth.width;
  label_img.height = depth.height;
  label_img.points.assign(static_cast<size_t>(depth.width) * depth.height, kLabelInvalid);
  for (size_t i = 0; i < full->size(); ++i) label_img.points[uv[i]] = pt_label[i];
  pcl::io::savePNGFile(out_dir + "/mask_labels.png", label_img);

  // 全分辨率物体点云
  pcl::PointCloud<pcl::PointXYZ>::Ptr objects(new pcl::PointCloud<pcl::PointXYZ>);
  for (size_t i = 0; i < full->size(); ++i)
    if (pt_label[i] == kLabelObject) objects->points.push_back(full->points[i]);
  objects->width = static_cast<std::uint32_t>(objects->size());
  objects->height = 1;
  pcl::io::savePCDFileBinary(out_dir + "/objects_full.pcd", *objects);

  std::cout << "标签图 -> mask_labels.png (0=无效 1..n=平面 255=物体)\n"
            << "物体点云(全分辨率): " << objects->size() << " 点 -> objects_full.pcd\n";
  return 0;
}
