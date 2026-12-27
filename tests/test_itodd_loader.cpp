// itodd_loader 单元测试: 全部用临时目录里的合成 fixture, 不依赖 ITODD 数据集
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <tiffio.h>

#include "itodd_loader.h"

namespace {

// 每个测试套一个独立临时目录, 析构清理
class TempDir {
 public:
  TempDir() {
    char tmpl[] = "/tmp/itodd_test_XXXXXX";
    path_ = mkdtemp(tmpl);
    if (path_.empty()) throw std::runtime_error("mkdtemp 失败");
  }
  ~TempDir() {
    // 先删文件再删目录(测试里写入的文件名都是已知集合)
    const char* files[] = {"scene_camera.json", "scene_gt.json", "depth.tif",
                           "obj_000001.ply"};
    for (const char* f : files) std::remove((path_ + "/" + f).c_str());
    rmdir(path_.c_str());
  }
  std::string path() const { return path_; }

 private:
  std::string path_;
};

void writeFloatTiff(const std::string& path, const std::vector<float>& data,
                    std::uint32_t w, std::uint32_t h) {
  TIFF* tif = TIFFOpen(path.c_str(), "w");
  ASSERT_TRUE(tif != nullptr);
  TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, w);
  TIFFSetField(tif, TIFFTAG_IMAGELENGTH, h);
  TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 32);
  TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
  TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
  for (std::uint32_t row = 0; row < h; ++row)
    ASSERT_EQ(TIFFWriteScanline(tif, const_cast<float*>(data.data() + row * w), row), 1);
  TIFFClose(tif);
}

void writeUint16Tiff(const std::string& path, const std::vector<std::uint16_t>& data,
                     std::uint32_t w, std::uint32_t h) {
  TIFF* tif = TIFFOpen(path.c_str(), "w");
  ASSERT_TRUE(tif != nullptr);
  TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, w);
  TIFFSetField(tif, TIFFTAG_IMAGELENGTH, h);
  TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
  TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
  TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
  for (std::uint32_t row = 0; row < h; ++row)
    ASSERT_EQ(TIFFWriteScanline(tif, const_cast<std::uint16_t*>(data.data() + row * w), row), 1);
  TIFFClose(tif);
}

TEST(ImFileName, ZeroPadding) {
  EXPECT_EQ(itodd::imFileName(0), "000000.tif");
  EXPECT_EQ(itodd::imFileName(3), "000003.tif");
  EXPECT_EQ(itodd::imFileName(123456), "123456.tif");
}

TEST(LoadSceneCamera, ParseKAndDepthScale) {
  TempDir d;
  std::ofstream f(d.path() + "/scene_camera.json");
  f << R"({"0": {"cam_K": [1000.0, 0.0, 640.0, 0.0, 1000.0, 480.0, 0.0, 0.0, 1.0], "depth_scale": 1.0},
             "3": {"cam_K": [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]}})";
  f.close();

  const auto cams = itodd::loadSceneCamera(d.path());
  ASSERT_EQ(cams.size(), 2u);
  // 行主序摊平 -> 矩阵: K(0,0)=fx, K(0,2)=cx, K(1,1)=fy, K(1,2)=cy
  EXPECT_DOUBLE_EQ(cams.at(0).K(0, 0), 1000.0);
  EXPECT_DOUBLE_EQ(cams.at(0).K(0, 2), 640.0);
  EXPECT_DOUBLE_EQ(cams.at(0).K(1, 1), 1000.0);
  EXPECT_DOUBLE_EQ(cams.at(3).K(1, 2), 240.0);
  EXPECT_DOUBLE_EQ(cams.at(3).depth_scale, 1.0);
}

TEST(LoadSceneCamera, MissingDepthScaleDefaultsToOne) {
  TempDir d;
  std::ofstream f(d.path() + "/scene_camera.json");
  f << R"({"0": {"cam_K": [1,0,0, 0,1,0, 0,0,1]}})";
  f.close();
  const auto cams = itodd::loadSceneCamera(d.path());
  EXPECT_DOUBLE_EQ(cams.at(0).depth_scale, 1.0);
}

TEST(LoadSceneGT, ParseRAndTranslation) {
  TempDir d;
  std::ofstream f(d.path() + "/scene_gt.json");
  // 行主序单位阵 + 一个 90° 绕 z 旋转
  f << R"({"0": [{"cam_R_m2c": [1,0,0, 0,1,0, 0,0,1], "cam_t_m2c": [8.3, -8.4, 744.8], "obj_id": 25}],
             "3": [{"cam_R_m2c": [0,-1,0, 1,0,0, 0,0,1], "cam_t_m2c": [1, 2, 3], "obj_id": 4},
                   {"cam_R_m2c": [1,0,0, 0,1,0, 0,0,1], "cam_t_m2c": [4, 5, 6], "obj_id": 7}]})";
  f.close();

  const auto gt = itodd::loadSceneGT(d.path());
  ASSERT_EQ(gt.size(), 2u);
  ASSERT_EQ(gt.at(0).size(), 1u);
  EXPECT_EQ(gt.at(0)[0].obj_id, 25);
  EXPECT_NEAR(gt.at(0)[0].t[2], 744.8, 1e-9);  // 毫米单位
  EXPECT_NEAR(gt.at(0)[0].R(1, 1), 1.0, 1e-12);

  ASSERT_EQ(gt.at(3).size(), 2u);
  // 行主序 [0,-1,0, 1,0,0, 0,0,1] -> R(0,1)=-1, R(1,0)=1 (90° 绕 z)
  EXPECT_DOUBLE_EQ(gt.at(3)[0].R(0, 1), -1.0);
  EXPECT_DOUBLE_EQ(gt.at(3)[0].R(1, 0), 1.0);
  EXPECT_EQ(gt.at(3)[1].obj_id, 7);
}

TEST(LoadDepthTiff, Float32Roundtrip) {
  TempDir d;
  const std::uint32_t w = 4, h = 3;
  std::vector<float> src = {1.5f, 0.0f, 728.25f, -3.0f,  // 0 = 无效, 负数也要原样往返
                            100.f, 200.f, 300.f, 400.f,
                            500.f, 600.f, 700.f, 800.f};
  writeFloatTiff(d.path() + "/depth.tif", src, w, h);

  const auto img = itodd::loadDepthTiff(d.path() + "/depth.tif");
  ASSERT_EQ(img.width, w);
  ASSERT_EQ(img.height, h);
  for (size_t i = 0; i < src.size(); ++i)
    EXPECT_FLOAT_EQ(img.data[i], src[i]) << "像素 #" << i;
}

TEST(LoadDepthTiff, Uint16Compatible) {
  TempDir d;
  const std::uint32_t w = 2, h = 2;
  std::vector<std::uint16_t> src = {0, 65535, 100, 5000};
  writeUint16Tiff(d.path() + "/depth.tif", src, w, h);

  const auto img = itodd::loadDepthTiff(d.path() + "/depth.tif");
  ASSERT_EQ(img.width, w);
  for (size_t i = 0; i < src.size(); ++i)
    EXPECT_FLOAT_EQ(img.data[i], static_cast<float>(src[i]));
}

TEST(Backproject, KnownGeometry) {
  // 2x2 深度, K = [100 0 1; 0 100 1; 0 0 1]
  itodd::DepthImage depth;
  depth.width = 2;
  depth.height = 2;
  depth.data = {1000.f, 1000.f, 0.f, 500.f};  // (0,1) 无效

  Eigen::Matrix3d K;
  K << 100.0, 0.0, 1.0,
       0.0, 100.0, 1.0,
       0.0, 0.0, 1.0;

  const auto cloud = itodd::backproject(depth, K, 1.0);
  ASSERT_EQ(cloud->points.size(), 3u);  // 无效深度被跳过

  // (u=0, v=0, z=1m): x = (0-1)*1/100 = -0.01, y = -0.01, z = 1
  EXPECT_NEAR(cloud->points[0].x, -0.01, 1e-6);
  EXPECT_NEAR(cloud->points[0].y, -0.01, 1e-6);
  EXPECT_NEAR(cloud->points[0].z, 1.0, 1e-6);

  // (u=1, v=0, z=1m): x = 0, y = -0.01
  EXPECT_NEAR(cloud->points[1].x, 0.0, 1e-6);
  EXPECT_NEAR(cloud->points[1].y, -0.01, 1e-6);

  // (u=1, v=1, z=0.5m): x = 0, y = 0, z = 0.5 (depth_scale=1, mm/1000)
  EXPECT_NEAR(cloud->points[2].z, 0.5, 1e-6);
}

TEST(LoadModel, TinyAsciiPly) {
  TempDir d;
  std::ofstream f(d.path() + "/obj_000001.ply");
  f << "ply\nformat ascii 1.0\nelement vertex 3\n"
       "property float x\nproperty float y\nproperty float z\n"
       "end_header\n"
       "0 0 0\n1.5 -2.5 3.0\n-1 2 0.25\n";
  f.close();

  const auto cloud = itodd::loadModel(d.path(), 1);
  ASSERT_EQ(cloud->points.size(), 3u);
  EXPECT_FLOAT_EQ(cloud->points[1].x, 1.5f);
  EXPECT_FLOAT_EQ(cloud->points[1].y, -2.5f);
  EXPECT_FLOAT_EQ(cloud->points[2].z, 0.25f);
}

TEST(LoadModel, MissingFileThrows) {
  TempDir d;
  EXPECT_THROW(itodd::loadModel(d.path(), 99), std::runtime_error);
}

}  // namespace
