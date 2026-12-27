#include "itodd_loader.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <pcl/io/ply_io.h>
#include <tiffio.h>

namespace itodd {

using nlohmann::json;

std::string imFileName(int im_id) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%06d.tif", im_id);
  return std::string(buf);
}

std::map<int, CamParams> loadSceneCamera(const std::string& scene_dir) {
  std::ifstream f(scene_dir + "/scene_camera.json");
  if (!f) throw std::runtime_error("打不开 " + scene_dir + "/scene_camera.json");
  json j; f >> j;

  std::map<int, CamParams> out;
  for (auto it = j.begin(); it != j.end(); ++it) {
    CamParams c;
    const auto& K = it.value().at("cam_K").get<std::vector<double>>();
    for (int i = 0; i < 9; ++i) c.K(i / 3, i % 3) = K[i];  // 行主序摊平
    if (it.value().contains("depth_scale"))
      c.depth_scale = it.value().at("depth_scale").get<double>();
    out[std::stoi(it.key())] = c;
  }
  return out;
}

std::map<int, std::vector<GT>> loadSceneGT(const std::string& scene_dir) {
  std::ifstream f(scene_dir + "/scene_gt.json");
  if (!f) throw std::runtime_error("打不开 " + scene_dir + "/scene_gt.json");
  json j; f >> j;

  std::map<int, std::vector<GT>> out;
  for (auto it = j.begin(); it != j.end(); ++it) {
    std::vector<GT> gts;
    for (const auto& g : it.value()) {
      GT gt;
      gt.obj_id = g.at("obj_id").get<int>();
      const auto& R = g.at("cam_R_m2c").get<std::vector<double>>();
      for (int i = 0; i < 9; ++i) gt.R(i / 3, i % 3) = R[i];
      const auto& t = g.at("cam_t_m2c").get<std::vector<double>>();
      gt.t = Eigen::Vector3d(t[0], t[1], t[2]);  // 毫米
      gts.push_back(gt);
    }
    out[std::stoi(it.key())] = gts;
  }
  return out;
}

DepthImage loadDepthTiff(const std::string& path) {
  TIFF* tif = TIFFOpen(path.c_str(), "r");
  if (!tif) throw std::runtime_error("TIFFOpen 失败: " + path);

  std::uint32_t w = 0, h = 0;
  std::uint16_t bps = 0, spp = 0, fmt = 1;  // fmt: 1=无符号整型 3=浮点
  TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
  TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
  TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
  TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
  TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &fmt);
  if (spp != 1 || w == 0 || h == 0) {
    TIFFClose(tif);
    throw std::runtime_error(path + ": 预期单通道 TIFF");
  }
  const bool is_float32 = (bps == 32 && fmt == SAMPLEFORMAT_IEEEFP);
  const bool is_uint16 = (bps == 16 && fmt == SAMPLEFORMAT_UINT);
  if (!is_float32 && !is_uint16) {
    TIFFClose(tif);
    throw std::runtime_error(path + ": 只支持 32-bit float 或 16-bit 无符号, 实际 bps=" +
                             std::to_string(bps) + " sampleformat=" + std::to_string(fmt));
  }

  DepthImage img;
  img.width = w;
  img.height = h;
  img.data.resize(static_cast<size_t>(w) * h);
  const tsize_t row_bytes = TIFFScanlineSize(tif);
  std::vector<uint8_t> row_buf(static_cast<size_t>(row_bytes));
  for (std::uint32_t row = 0; row < h; ++row) {
    // TIFFReadScanline 自动处理条带偏移, 返回 1 表示成功
    if (TIFFReadScanline(tif, row_buf.data(), row) != 1) {
      TIFFClose(tif);
      throw std::runtime_error(path + ": 第 " + std::to_string(row) + " 行读取失败");
    }
    for (std::uint32_t col = 0; col < w; ++col) {
      if (is_float32) {
        img.data[static_cast<size_t>(row) * w + col] =
            reinterpret_cast<const float*>(row_buf.data())[col];
      } else {
        img.data[static_cast<size_t>(row) * w + col] =
            static_cast<float>(reinterpret_cast<const std::uint16_t*>(row_buf.data())[col]);
      }
    }
  }
  TIFFClose(tif);
  return img;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr backproject(
    const DepthImage& depth, const Eigen::Matrix3d& K, double depth_scale) {
  const double fx = K(0, 0), cx = K(0, 2);
  const double fy = K(1, 1), cy = K(1, 2);

  auto cloud = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>);
  cloud->reserve(static_cast<size_t>(depth.width) * depth.height / 2);
  for (std::uint32_t v = 0; v < depth.height; ++v) {
    for (std::uint32_t u = 0; u < depth.width; ++u) {
      const float d = depth.data[static_cast<size_t>(v) * depth.width + u];
      if (!(d > 0.0f)) continue;  // 0 或 NaN 都视为无效深度
      const double z = d * depth_scale / 1000.0;  // mm -> m
      cloud->points.emplace_back(
          static_cast<float>((u - cx) * z / fx),
          static_cast<float>((v - cy) * z / fy),
          static_cast<float>(z));
    }
  }
  cloud->width = static_cast<std::uint32_t>(cloud->points.size());
  cloud->height = 1;
  cloud->is_dense = false;
  return cloud;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr loadModel(const std::string& models_dir, int obj_id) {
  char name[64];
  std::snprintf(name, sizeof(name), "%s/obj_%06d.ply", models_dir.c_str(), obj_id);
  auto cloud = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>);
  if (pcl::io::loadPLYFile<pcl::PointXYZ>(name, *cloud) != 0)
    throw std::runtime_error("loadPLYFile 失败: " + std::string(name));
  return cloud;
}

}  // namespace itodd
