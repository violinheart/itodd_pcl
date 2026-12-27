// ICP 精修 + 评测: 读 init_pose.py 的初值, 12 齿位假设 ICP 取最优, 算 ADD/ADD-S/误差
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <pcl/common/transforms.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/io/ply_io.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/transformation_estimation_point_to_plane_lls.h>

#include "itodd_loader.h"

namespace {
const int kTooth = 12;                       // 12 齿 -> 对称旋转 30°
const double kToothRad = 2.0 * M_PI / kTooth;

Eigen::Matrix4d rotz(double ang) {
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T(0, 0) = std::cos(ang); T(0, 1) = -std::sin(ang);
  T(1, 0) = std::sin(ang); T(1, 1) = std::cos(ang);
  return T;
}

Eigen::Matrix4d mat_from_json(const nlohmann::json& m) {
  Eigen::Matrix4d T;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) T(i, j) = m[i][j].get<double>();
  return T;
}

struct Eval {
  double add = 0, add_s = 1e9, terr = 0, rerr = 1e9;
};

Eval evaluate(const Eigen::Matrix4d& T_est, const Eigen::Matrix4d& T_gt,
              const pcl::PointCloud<pcl::PointNormal>& model) {
  Eval e;
  Eigen::Matrix3d R = T_est.block<3, 3>(0, 0), Rg = T_gt.block<3, 3>(0, 0);
  Eigen::Vector3d t = T_est.block<3, 1>(0, 3), tg = T_gt.block<3, 1>(0, 3);
  e.terr = (t - tg).norm() * 1000.0;
  for (int k = 0; k < kTooth; ++k) {  // 对 12 重对称取 min
    Eigen::Matrix3d Sk = rotz(k * kToothRad).block<3, 3>(0, 0);
    Eigen::Matrix3d Rgk = Rg * Sk;
    double d = (R.transpose() * Rgk).trace();
    double ang = std::acos(std::max(-1.0, std::min(1.0, (d - 1.0) / 2.0)));
    e.rerr = std::min(e.rerr, std::abs(ang * 180.0 / M_PI));
    double sum = 0;
    for (const auto& p : model.points) {
      Eigen::Vector3d pm(p.x, p.y, p.z);
      sum += ((R * pm + t) - (Rgk * pm + tg)).norm();
    }
    double add_k = sum / model.size() * 1000.0;  // mm
    e.add = (k == 0) ? add_k : e.add;
    e.add_s = std::min(e.add_s, add_k);
  }
  return e;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
  const std::string proj = home + "/itodd_pcl";
  const std::string model_path =
      argc > 1 ? argv[1] : home + "/itodd_pcl/model_dense.ply";

  // 模型(带法向)
  pcl::PointCloud<pcl::PointNormal>::Ptr model(new pcl::PointCloud<pcl::PointNormal>);
  if (pcl::io::loadPLYFile<pcl::PointNormal>(model_path, *model) != 0) {
    std::cerr << "loadPLYFile 失败: " << model_path << "\n";
    return 1;
  }
  std::cout << "模型: " << model->size() << " 点(带法向)\n";
  // model_dense.ply 已是米制(densify_model.py 做过 /1000), 不要再缩放!

  std::ifstream fj(proj + "/init_poses.json");
  nlohmann::json j; fj >> j;
  nlohmann::json out_json = nlohmann::json::array();

  printf("%-6s %-9s %-9s %-9s %-9s %-9s %-5s\n", "gear", "t_init_mm", "ADD_mm", "ADD-S_mm",
         "t_err_mm", "R_err_deg", "0.1d");
  double add_sum = 0, adds_sum = 0;
  for (const auto& e : j) {
    const int gear = e["gear"].get<int>();
    const Eigen::Matrix4d T_init = mat_from_json(e["T_init"]);
    const Eigen::Matrix4d T_gt = mat_from_json(e["T_gt"]);

    pcl::PointCloud<pcl::PointXYZ>::Ptr scene_xyz(new pcl::PointCloud<pcl::PointXYZ>);
    char pcd[128];
    std::snprintf(pcd, sizeof(pcd), "%s/gear_%d_denoised.pcd", proj.c_str(), gear);
    if (pcl::io::loadPCDFile<pcl::PointXYZ>(pcd, *scene_xyz) != 0) {
      std::cerr << "loadPCDFile 失败: " << pcd << "\n";
      continue;
    }
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> ne;
    ne.setNumberOfThreads(4);
    ne.setInputCloud(scene_xyz);
    ne.setSearchMethod(tree);
    ne.setKSearch(30);
    ne.compute(*normals);
    pcl::PointCloud<pcl::PointNormal>::Ptr scene(new pcl::PointCloud<pcl::PointNormal>);
    pcl::concatenateFields(*scene_xyz, *normals, *scene);

    // 12 齿位假设 ICP, fitness 选优
    auto te = pcl::registration::TransformationEstimationPointToPlaneLLS<
        pcl::PointNormal, pcl::PointNormal>::Ptr(
        new pcl::registration::TransformationEstimationPointToPlaneLLS<
            pcl::PointNormal, pcl::PointNormal>);
    auto icp = pcl::IterativeClosestPoint<pcl::PointNormal, pcl::PointNormal>::Ptr(new pcl::IterativeClosestPoint<pcl::PointNormal, pcl::PointNormal>);
    icp->setTransformationEstimation(te);
    icp->setInputSource(scene);
    icp->setInputTarget(model);
    icp->setMaxCorrespondenceDistance(0.005);
    icp->setMaximumIterations(50);
    icp->setTransformationEpsilon(1e-8);
    // 初值相位已由安装孔定准, 单次跑; align 的 guess 是"源->目标", 取逆
    pcl::PointCloud<pcl::PointNormal>::Ptr aligned0(new pcl::PointCloud<pcl::PointNormal>);
    if (gear == 0) {
      std::cout << "[dbg] T_init(model->scene):\n" << T_init
                << "\n[dbg] guess(scene->model):\n" << T_init.inverse() << "\n";
    }
    icp->align(*aligned0, T_init.inverse().cast<float>());
    if (gear == 0) {
      std::cout << "[dbg] after align: converged=" << icp->hasConverged()
                << " fitness=" << icp->getFitnessScore(0.005)
                << "\n[dbg] finalT:\n" << icp->getFinalTransformation() << "\n";
    }
    Eigen::Matrix4d T_best = T_init;
    double fit_best = 1e18;
    pcl::PointCloud<pcl::PointNormal>::Ptr aligned_best = aligned0;
    if (icp->hasConverged()) {
      fit_best = icp->getFitnessScore(0.003);
      // 结果是 scene->model, 取逆转回 model->scene 供评估
      T_best = icp->getFinalTransformation().inverse().cast<double>();
    }
    // 第二遍: 小对应阈值精修
    icp->setMaxCorrespondenceDistance(0.0025);
    icp->setMaximumIterations(100);
    {
      pcl::PointCloud<pcl::PointNormal>::Ptr aligned2(new pcl::PointCloud<pcl::PointNormal>);
      icp->align(*aligned2, T_best.inverse().cast<float>());
      if (icp->hasConverged() && icp->getFitnessScore(0.002) < fit_best) {
        T_best = icp->getFinalTransformation().inverse().cast<double>();
        aligned_best = aligned2;
      }
    }
    // 注: 不在此做 yaw 细搜索 —— 实验证明齿 basin 内 point-to-plane 分平坦
    // (场景法向被顶面主导), 扫描只会滑到边界; yaw 精修已在 init_pose.py 用
    // 2D chamfer 完成(对轮廓边界敏感)
    aligned_best.reset(new pcl::PointCloud<pcl::PointNormal>);
    pcl::transformPointCloud(*model, *aligned_best, T_best.cast<float>());
    double diam = 0;
    for (size_t a = 0; a < model->size(); ++a)
      for (size_t b = a + 1; b < model->size(); ++b)
        diam = std::max(diam, static_cast<double>(
            (model->points[a].getVector3fMap() - model->points[b].getVector3fMap()).norm()));
    const Eval ev = evaluate(T_best, T_gt, *model);
    const Eval ev0 = evaluate(T_init, T_gt, *model);
    const bool pass = ev.add_s < 0.1 * diam * 1000.0;
    const double dt_move = (T_best.block<3, 1>(0, 3) - T_init.block<3, 1>(0, 3)).norm() * 1000.0;
    printf("%-6d %-9.2f %-9.3f %-9.3f %-9.2f %-9.2f %-5s | conv=%d fit=%.4f dT=%.1fmm\n",
           gear, ev0.terr, ev.add, ev.add_s, ev.terr, ev.rerr, pass ? "PASS" : "FAIL",
           icp->hasConverged() ? 1 : 0, fit_best, dt_move);
    out_json.push_back({{"gear", gear}, {"T_est", [&]{ nlohmann::json m; for (int i=0;i<4;++i){ nlohmann::json r; for(int j=0;j<4;++j) r.push_back(T_best(i,j)); m.push_back(r);} return m; }()}});
    add_sum += ev.add;
    adds_sum += ev.add_s;
    std::snprintf(pcd, sizeof(pcd), "%s/gear_%d_aligned.pcd", proj.c_str(), gear);
    pcl::io::savePCDFileBinary(pcd, *aligned_best);
  }
  printf("均值: ADD(-S 才有意义)=%.3f mm, ADD-S=%.3f mm\n", add_sum / j.size(), adds_sum / j.size());
  std::ofstream(proj + "/icp_poses.json") << out_json.dump(1);
  return 0;
}
