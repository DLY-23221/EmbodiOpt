// Offline little-endian packet stream from replay99. No DDS or ROS runtime.
#include <glim/util/config.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/odometry/odometry_estimation_base.hpp>
#include <glim/mapping/sub_mapping_base.hpp>
#include <glim/mapping/global_mapping_base.hpp>
#include <octomap/OcTree.h>
#include <iostream>
#include <map>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <cstdint>

template<class T> void get(T* p, size_t n=1) {
  if (!std::cin.read(reinterpret_cast<char*>(p),sizeof(T)*n))
    throw std::runtime_error("truncated input");
}
uint32_t count() {
  uint32_t n;
  get(&n);
  if (n>2000000) throw std::runtime_error("invalid count");
  return n;
}

void octree(const std::string& path) {
  octomap::OcTree map(0.02);
  // A firing at the end of a scan must not erase an endpoint seen
  // earlier in that same scan. Merge the motion-compensated ray slices.
  for (auto slices=count();slices;slices=count()) {
    if(slices>16) throw std::runtime_error("too many time slices");
    octomap::KeySet free, hit;
    for(uint32_t k=0;k<slices;k++) {
      auto n=count();
      if(!n) continue;
      float o[3]; get(o,3);
      std::vector<float> xyz(n*3); get(xyz.data(),n*3);
      octomap::Pointcloud points;
      for (unsigned i=0;i<n;i++) points.push_back(xyz[i*3],xyz[i*3+1],xyz[i*3+2]);
      map.computeDiscreteUpdate(points,octomap::point3d(o[0],o[1],o[2]),free,hit,-1);
    }
    for(const auto& key:free) if(!hit.count(key)) map.updateNode(key,false,true);
    for(const auto& key:hit) map.updateNode(key,true,true);
  }
  map.updateInnerOccupancy();

  std::ofstream occ(path+".xyz",std::ios::binary);
  for(auto it=map.begin_leafs();it!=map.end_leafs();++it) {
    if(!map.isNodeOccupied(*it)) continue;
    float data[]={float(it.getX()),float(it.getY()),float(it.getZ()),float(it.getSize())};
    occ.write(reinterpret_cast<char*>(data),sizeof(data));
  }
  occ.close();
  if(!occ) throw std::runtime_error("voxel output failed");
  map.prune();
  if (!map.write(path+".ot")) throw std::runtime_error("OctoMap output failed");
}

void run(const char* config, const char* out, bool inertial) {
  using namespace glim;
  GlobalConfig::instance(config);
  CloudPreprocessor prep;
  auto odom=OdometryEstimationBase::load_module(inertial?"libodometry_estimation_cpu.so":"libodometry_estimation_ct.so");
  auto local=SubMappingBase::load_module("libsub_mapping.so");
  auto global=GlobalMappingBase::load_module("libglobal_mapping.so");
  if(!odom || !local || !global || odom->requires_imu()!=inertial)
    throw std::runtime_error("GLIM module mismatch");
  size_t frames=0, maps=0;
  // GLIM 1.2.2 CT does not override get_remaining_frames(). Keep only
  // its live smoothing window, replacing entries with finalized frames.
  std::map<double,EstimationFrame::ConstPtr> tail;
  auto submit=[&](const EstimationFrame::ConstPtr& frame) {
    if(!frame) throw std::runtime_error("empty odometry frame");
    tail.erase(frame->stamp);
    local->insert_frame(frame);
    for(auto& sub:local->get_submaps()) { global->insert_submap(sub); ++maps; }
  };
  while (true) {
    char tag; get(&tag);
    if(tag=='E') break;
    double stamp; get(&stamp);
    if(tag=='I' && inertial) {
      Eigen::Vector3d acc,gyro;
      get(acc.data(),3); get(gyro.data(),3);
      odom->insert_imu(stamp,acc,gyro);
      local->insert_imu(stamp,acc,gyro);
      global->insert_imu(stamp,acc,gyro);
      continue;
    }
    if(tag!='L') throw std::runtime_error("unexpected record");
    auto n=count();
    auto raw=std::make_shared<RawPoints>();
    raw->stamp=stamp;
    std::vector<float> buf(n*5);
    get(buf.data(),buf.size());
    for(unsigned i=0;i<n;i++) {
      auto p=buf.data()+5*i;
      raw->points.emplace_back(p[0],p[1],p[2],1.);
      raw->times.push_back(p[3]);
      raw->intensities.push_back(p[4]);
    }
    auto frame=prep.preprocess(raw);
    if(!frame || frame->size()<100) throw std::runtime_error("sparse frame");
    std::vector<EstimationFrame::ConstPtr> old;
    auto current=odom->insert_frame(frame,old);
    if(current && !inertial) tail[current->stamp]=current;
    for(const auto& f:old) submit(f);
    if(++frames%100==0) std::cerr<<"frames "<<frames<<std::endl;
  }
  for(const auto& f:odom->get_remaining_frames()) submit(f);
  if(!tail.empty()) std::cerr<<"remaining last stamp "<<tail.rbegin()->first<<std::endl;
  while(!tail.empty()) { auto f=tail.begin()->second; submit(f); }
  for(auto& sub:local->submit_end_of_sequence()) {global->insert_submap(sub);++maps;}
  if(!maps) throw std::runtime_error("no GLIM submaps");
  if(maps>1) {
    global->find_overlapping_submaps(0.25);
    global->optimize();
  }
  global->save(out);
  std::cerr<<"GLIM frames "<<frames<<" submaps "<<maps<<std::endl;
}
int main(int argc,char** argv) try {
  if(argc==3 && std::string(argv[1])=="octree") octree(argv[2]);
  else if(argc==4) run(argv[1],argv[2],std::string(argv[3])=="imu");
  else return 2;
  return 0;
} catch(const std::exception& e) {
  std::cerr<<e.what()<<std::endl;
  return 1;
}
