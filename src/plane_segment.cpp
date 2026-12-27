// 法向驱动的平面分割
// 流程: 深度图 -> 点云 -> 降采样 -> 估法向(PCA) -> 区域生长(法向夹角+曲率)
//       -> 逐平面 RANSAC 拟合方程 -> 存 PCD + 导出可视化数据
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <pcl/common/angles.h>
#include <pcl/common/common.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/region_growing.h>
#include <pcl/segmentation/sac_segmentation.h>

#include "itodd_loader.h"

namespace {

// ---- 可调参数(改这些看效果变化) ----
const float kLeafSize = 0.005f;      // 体素降采样 5mm(1M 点直接算太慢)
const int kNormalK = 30;             // 法向估计: 每点取最近 30 邻居
const int kRgNeighbors = 30;         // 区域生长: 每点扩散看最近 30 邻居
const float kSmoothnessDeg = 5.0f;   // 法向夹角阈值(度): 同一平面内法向应基本一致
const float kCurvatureThr = 0.1f;    // 曲率阈值: 平面曲率≈0, 棱/角曲率大
const int kMinCluster = 300;         // 平面至少 300 点, 滤掉碎片

const unsigned char kPalette[][3] = {  // 8 色调色板, 平面编号取模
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
  const float leaf_mm = argc > 4 ? std::stof(argv[4]) : 5.0f;  // 叶子尺寸(mm), 默认5
  const std::string scene_dir = root + "/val/" + scene_id;

  const auto cameras = itodd::loadSceneCamera(scene_dir);
  const auto depth = itodd::loadDepthTiff(scene_dir + "/depth/" + itodd::imFileName(im_id));
  auto scene = itodd::backproject(depth, cameras.at(im_id).K, cameras.at(im_id).depth_scale);

  // 1. 降采样: 保留平面结构, 去掉 1M 点的计算负担
  const float leaf = leaf_mm / 1000.0f;
  pcl::PointCloud<pcl::PointXYZ>::Ptr down(new pcl::PointCloud<pcl::PointXYZ>);
  pcl::VoxelGrid<pcl::PointXYZ> vg;
  vg.setInputCloud(scene);
  vg.setLeafSize(leaf, leaf, leaf);
  vg.filter(*down);
  std::cout << "降采样(" << leaf_mm << "mm): " << scene->size() << " -> " << down->size() << "\n";

  // 2. 法向估计: 每个点取 k 近邻做 PCA, 最小特征值对应的特征向量即法向
  //    (平面内点沿两个方向变化, 法向方向几乎不变 => 最小方差方向)
  pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
  tree->setInputCloud(down);
  pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
  pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> ne;
  ne.setNumberOfThreads(4);
  ne.setInputCloud(down);
  ne.setSearchMethod(tree);
  ne.setKSearch(kNormalK);
  ne.compute(*normals);

  // 3. 区域生长: 从种子出发, 邻居满足"法向夹角<阈值 且 曲率<阈值"就并入
  //    —— 平面上的点法向一致(夹角小)、曲率近 0; 棱上/物体间法向突变, 自然断开
  pcl::RegionGrowing<pcl::PointXYZ, pcl::Normal> rg;
  rg.setInputCloud(down);
  rg.setInputNormals(normals);
  rg.setSearchMethod(tree);
  rg.setNumberOfNeighbours(kRgNeighbors);
  rg.setSmoothnessThreshold(pcl::deg2rad(kSmoothnessDeg));
  rg.setCurvatureThreshold(kCurvatureThr);
  rg.setMinClusterSize(kMinCluster);

  std::vector<pcl::PointIndices> clusters;
  rg.extract(clusters);
  std::sort(clusters.begin(), clusters.end(),
            [](const pcl::PointIndices& a, const pcl::PointIndices& b) {
              return a.indices.size() > b.indices.size();
            });
  std::cout << "区域生长得到 " << clusters.size() << " 个平面簇"
            << " (法向夹角<" << kSmoothnessDeg << "°, 曲率<" << kCurvatureThr
            << ", 点数>=" << kMinCluster << ")\n";

  // 4. 逐平面: RANSAC 拟合规范方程 ax+by+cz+d=0, 存单独 PCD, 记录标签
  std::vector<int> labels(down->size(), -1);  // -1 = 未聚类(碎点/物体)
  for (size_t i = 0; i < clusters.size(); ++i) {
    const auto& c = clusters[i];
    pcl::PointCloud<pcl::PointXYZ>::Ptr cluster_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::ExtractIndices<pcl::PointXYZ> ei;
    ei.setInputCloud(down);
    pcl::PointIndices::Ptr idx(new pcl::PointIndices(c));
    ei.setIndices(idx);
    ei.filter(*cluster_cloud);

    pcl::SACSegmentation<pcl::PointXYZ> sac;
    sac.setInputCloud(cluster_cloud);
    sac.setModelType(pcl::SACMODEL_PLANE);
    sac.setMethodType(pcl::SAC_RANSAC);
    sac.setDistanceThreshold(0.005);  // 5mm 内点容差
    sac.setMaxIterations(100);
    pcl::PointIndices inliers;
    pcl::ModelCoefficients coeffs;
    sac.segment(inliers, coeffs);

    char name[64];
    std::snprintf(name, sizeof(name), "plane_%02zu.pcd", i);
    pcl::io::savePCDFileBinary(name, *cluster_cloud);

    Eigen::Vector4f mn, mx;
    pcl::getMinMax3D(*cluster_cloud, mn, mx);
    const Eigen::Vector3d cen = centroidOf(*cluster_cloud);
    std::cout << "plane_" << i << ": " << c.indices.size() << " 点, 质心 ("
              << cen[0] << ", " << cen[1] << ", " << cen[2] << ")\n"
              << "         方程 " << coeffs.values[0] << "x + " << coeffs.values[1]
              << "y + " << coeffs.values[2] << "z + " << coeffs.values[3] << " = 0\n"
              << "         范围 x[" << mn[0] << "," << mx[0] << "] y[" << mn[1]
              << "," << mx[1] << "] z[" << mn[2] << "," << mx[2] << "]\n";

    for (int j : c.indices) labels[j] = static_cast<int>(i);
  }

  // 5. 未聚类的点(物体/碎块)单独存
  pcl::PointCloud<pcl::PointXYZ>::Ptr others(new pcl::PointCloud<pcl::PointXYZ>);
  {
    pcl::ExtractIndices<pcl::PointXYZ> ei;
    ei.setInputCloud(down);
    std::vector<int> in;
    for (size_t i = 0; i < labels.size(); ++i)
      if (labels[i] >= 0) in.push_back(static_cast<int>(i));
    pcl::PointIndices::Ptr idx(new pcl::PointIndices);
    idx->indices = in;
    ei.setIndices(idx);
    ei.setNegative(true);
    ei.filter(*others);
  }
  pcl::io::savePCDFileBinary("others.pcd", *others);
  std::cout << "非平面点: " << others->size() << " -> others.pcd\n";

  // 6. 导出可视化文本(x y z r g b label), python 画散点图
  FILE* f = std::fopen("planes.txt", "w");
  std::fprintf(f, "x y z r g b label\n");
  for (size_t i = 0; i < down->size(); ++i) {
    const auto& p = down->points[i];
    const int lab = labels[i];
    unsigned char r = 128, g = 128, b = 128;
    if (lab >= 0) {
      r = kPalette[lab % 8][0];
      g = kPalette[lab % 8][1];
      b = kPalette[lab % 8][2];
    }
    std::fprintf(f, "%f %f %f %d %d %d %d\n", p.x, p.y, p.z, r, g, b, lab);
  }
  std::fclose(f);
  std::cout << "可视化数据 -> planes.txt\n";
  return 0;
}
