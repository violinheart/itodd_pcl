// P2P vs Point-to-Plane 对照实验: 同数据同参数, 判定病灶在估计器层还是对应层
#include <iostream>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/transformation_estimation_point_to_plane_lls.h>

int main() {
  auto model = pcl::PointCloud<pcl::PointNormal>::Ptr(new pcl::PointCloud<pcl::PointNormal>);
  pcl::io::loadPLYFile<pcl::PointNormal>("/home/ubuntu/itodd_pcl/model_dense.ply", *model);
  auto scene_xyz = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>);
  pcl::io::loadPCDFile<pcl::PointXYZ>("/home/ubuntu/itodd_pcl/gear_0_denoised.pcd", *scene_xyz);

  pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
  pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
  pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> ne;
  ne.setInputCloud(scene_xyz);
  ne.setSearchMethod(tree);
  ne.setKSearch(30);
  ne.compute(*normals);
  auto scene = pcl::PointCloud<pcl::PointNormal>::Ptr(new pcl::PointCloud<pcl::PointNormal>);
  pcl::concatenateFields(*scene_xyz, *normals, *scene);

  // 法向存在性/单位长检查
  int zero_n = 0, nan_n = 0;
  for (const auto& p : model->points) {
    float l = std::sqrt(p.normal_x * p.normal_x + p.normal_y * p.normal_y + p.normal_z * p.normal_z);
    if (std::isnan(l)) ++nan_n;
    else if (l < 0.5f) ++zero_n;
  }
  std::cout << "模型法向: 零向量 " << zero_n << "  NaN " << nan_n << "  (共 " << model->size() << ")\n";

  Eigen::Matrix4d T_init;
  T_init << 0.526057, -0.841556, -0.122673, -0.00428669,
            0.847965, 0.530052, 7.47236e-05, 0.0519256,
            0.0649602, -0.104062, 0.992447, 0.743515,
            0, 0, 0, 1;

  // 剔除孔区(孔心半径 7.5mm 内)——验证深度压缩孔壁是否漂移主因
  const Eigen::Vector3d bore = T_init.block<3, 1>(0, 3);
  auto inlier = [&](const pcl::PointNormal& p) {
    return (p.getVector3fMap().cast<double>() - bore).norm() > 0.0075;
  };
  auto model_f = pcl::PointCloud<pcl::PointNormal>::Ptr(new pcl::PointCloud<pcl::PointNormal>);
  for (const auto& p : model->points) if (inlier(p)) model_f->push_back(p);
  auto scene_f = pcl::PointCloud<pcl::PointNormal>::Ptr(new pcl::PointCloud<pcl::PointNormal>);
  for (const auto& p : scene->points) if (inlier(p)) scene_f->push_back(p);
  std::cout << "剔除孔区后: model " << model_f->size() << " scene " << scene_f->size() << "\n";
  model = model_f;
  scene = scene_f;

  Eigen::Matrix4f final_T;
  // 剔除两个安装孔(r=14mm 特征)周边 3mm 的场景点 —— 深度压缩的盲孔对应会拖偏 ICP
  const Eigen::Vector3d h1 = (T_init * (Eigen::Vector4d() << 0, -0.014, -0.0023, 1).finished()).head<3>();
  const Eigen::Vector3d h2 = (T_init * (Eigen::Vector4d() << 0, 0.014, -0.0023, 1).finished()).head<3>();
  auto scene_f2 = pcl::PointCloud<pcl::PointNormal>::Ptr(new pcl::PointCloud<pcl::PointNormal>);
  for (const auto& p : scene->points) {
    const Eigen::Vector3d v(p.x, p.y, p.z);
    if ((v - h1).norm() > 0.003 && (v - h2).norm() > 0.003) scene_f2->push_back(p);
  }
  std::cout << "剔除两安装孔后 scene: " << scene_f2->size() << " / " << scene->size() << "\n";
  scene = scene_f2;

  for (int mode = 0; mode < 1; ++mode) {  // 只跑 P2Plane
    for (int cap : {1}) {
      auto icp = pcl::IterativeClosestPoint<pcl::PointNormal, pcl::PointNormal>::Ptr(
          new pcl::IterativeClosestPoint<pcl::PointNormal, pcl::PointNormal>);
      auto te = pcl::registration::TransformationEstimationPointToPlaneLLS<
          pcl::PointNormal, pcl::PointNormal>::Ptr(
          new pcl::registration::TransformationEstimationPointToPlaneLLS<
              pcl::PointNormal, pcl::PointNormal>);
      icp->setTransformationEstimation(te);
      icp->setInputSource(scene);
      icp->setInputTarget(model);
      icp->setMaxCorrespondenceDistance(0.005);
      icp->setMaximumIterations(cap);
      icp->setTransformationEpsilon(1e-8);

      pcl::PointCloud<pcl::PointNormal>::Ptr aligned(new pcl::PointCloud<pcl::PointNormal>);
      icp->align(*aligned, T_init.inverse().cast<float>());
      std::cout << "cap=" << cap << " conv=" << icp->hasConverged()
                << " fitness=" << icp->getFitnessScore(0.005)
                << " finalT=\n" << icp->getFinalTransformation() << "\n";
    }
  }
  std::cout << "finalT(scene->model):\n" << final_T << "\n";
  return 0;
}
