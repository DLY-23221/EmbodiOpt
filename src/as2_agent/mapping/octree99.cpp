// Offline 2 cm OctoMap. Integrate the same quantized rays and clamped log odds
// as glim99.cpp, but touch the tree only once per observed voxel at export.
#include <octomap/OcTree.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Key = octomap::OcTreeKey;
using Point = octomap::point3d;
template<class T> void read_exact(T* data, size_t n=1) {
  if (!std::cin.read(reinterpret_cast<char*>(data),sizeof(T)*n))
    throw std::runtime_error("truncated octree input");
}
uint32_t count() {
  uint32_t n;
  read_exact(&n);
  if (n>2000000) throw std::runtime_error("invalid count");
  return n;
}
struct Cell {
  float odds=0;
  uint32_t frame=0;
};
struct Tile {
  Cell cells[4096];
};
struct Scan {
  Point origin;
  std::vector<Key> hits;
};
class Integrator {
  octomap::OcTree tree{.02};
  // 16^3 tiles. Limit full-lab surveys to +/-40.96 m per axis.
  std::vector<std::unique_ptr<Tile>> tiles{1<<24};
  uint32_t allocated=0;
  static unsigned tile(const Key& k) {
    return (((k[0]>>4)&255)<<16) | (((k[1]>>4)&255)<<8) | ((k[2]>>4)&255);
  }
  static unsigned local(const Key& k) {
    return ((k[0]&15)<<8) | ((k[1]&15)<<4) | (k[2]&15);
  }
  Key key(const Point& pt) {
    for(int i=0;i<3;i++)
      if (!std::isfinite(pt(i)) || std::abs(pt(i))>=40.95f)
        throw std::runtime_error("outside indoor volume");
    return tree.coordToKey(pt);
  }
  inline void update(const Key& k,uint32_t frame,float change) {
    auto& page=tiles[tile(k)];
    if (!page) {
      if (++allocated>100000) throw std::runtime_error("indoor volume budget exceeded");
      page=std::make_unique<Tile>();
    }
    auto& cell=page->cells[local(k)];
    if (cell.frame==frame) return;
    cell.frame=frame;
    cell.odds=std::clamp(cell.odds+change,tree.getClampingThresMinLog(),tree.getClampingThresMaxLog());
  }
public:
  void run() {
    octomap::KeyRay ray;
    uint32_t frame=0;
    for (auto slices=count();slices;slices=count()) {
      if(slices>16 || !++frame) throw std::runtime_error("invalid scan");
      std::vector<Scan> scans(slices);
      for(auto& scan:scans) {
        unsigned n=count();
        if (!n) continue;
        float origin[3]; read_exact(origin,3);
        scan.origin=Point(origin[0],origin[1],origin[2]);
        key(scan.origin);
        std::vector<float> xyz(3*n);
        read_exact(xyz.data(),xyz.size());
        octomap::KeySet unique;
        for (unsigned i=0;i<n;i++) {
          auto k=key(Point(xyz[i*3],xyz[i*3+1],xyz[i*3+2]));
          if (!unique.insert(k).second) continue;
          scan.hits.push_back(k);
          update(k,frame,tree.getProbHitLog());
        }
      }
      // Endpoint precedence across *all* slices, not just within a slice.
      for (auto& scan:scans) for (auto& k:scan.hits) {
        if (!tree.computeRayKeys(scan.origin,tree.keyToCoord(k),ray))
          throw std::runtime_error("invalid ray");
        for (auto it=ray.begin(); it!=ray.end(); ++it)
          update(*it,frame,tree.getProbMissLog());
      }
    }
  }
  void save(const std::string& prefix) {
    std::ofstream occ(prefix+".xyz",std::ios::binary);
    for (unsigned i=0;i<tiles.size();i++) {
      auto& tile=tiles[i];
      if (!tile) continue;
      for (unsigned j=0;j<4096;j++) {
        auto& c=tile->cells[j];
        if (!c.frame) continue;
        Key k;
        for(int a=0;a<3;a++)
          k[a]=30720+((((i>>((2-a)*8))&255)+128)%256*16)+((j>>((2-a)*4))&15);
        tree.setNodeValue(k,c.odds,true);
        if (c.odds>=tree.getOccupancyThresLog()) {
          auto p=tree.keyToCoord(k);
          float data[]={p.x(),p.y(),p.z(),.02f};
          occ.write(reinterpret_cast<char*>(data),sizeof(data));
        }
      }
      tile.reset();
    }
    occ.close();
    tree.updateInnerOccupancy();
    tree.prune();
    if (!occ || !tree.write(prefix+".ot")) throw std::runtime_error("map write failed");
  }
};
}
int main(int argc,char** argv) {
  if(argc!=2) return 2;
  try {
    Integrator map;
    map.run();
    map.save(argv[1]);
    return 0;
  } catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
