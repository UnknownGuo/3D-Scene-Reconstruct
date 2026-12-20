#pragma once

#include <cstdint>
#include <climits>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// The original COLMAP computations still run in their original sequence.
// Substitute a read-only, bounded view of the same raw float32 planes.
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "This read-only adapter requires a little-endian system."
#endif
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
namespace outdoor_maps {
class Plane {
 public:
  Plane(const std::string& file, const size_t channels) {
    std::ifstream in(file, std::ios::binary);
    char x=0, y=0, z=0;
    if (!(in >> w_ >> x >> h_ >> y >> c_ >> z) ||
        x!='&' || y!='&' || z!='&' || !w_ || !h_ || c_!=channels ||
        w_>32768 || h_>32768 || in.tellg()<=0 || in.tellg()>64) {
      throw std::runtime_error("Invalid map header: "+file);
    }
    const size_t header=static_cast<size_t>(in.tellg());
    in.close();
    span_=header+w_*h_*c_*sizeof(float);
    int fd=open(file.c_str(),O_RDONLY|O_CLOEXEC);
    if(fd<0) throw std::runtime_error("Cannot open "+file);
    struct stat info;
    if(fstat(fd,&info)!=0 || !S_ISREG(info.st_mode) ||
       static_cast<size_t>(info.st_size)!=span_) {
      close(fd);
      throw std::runtime_error("Invalid map size: "+file);
    }
    raw_=mmap(nullptr,span_,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if(raw_==MAP_FAILED) throw std::runtime_error("Cannot map "+file);
    data_=static_cast<const unsigned char*>(raw_)+header;
  }
  Plane(const Plane&)=delete;
  Plane& operator=(const Plane&)=delete;
  ~Plane(){if(raw_!=MAP_FAILED) munmap(raw_,span_);}
  size_t GetWidth() const {return w_;}
  size_t GetHeight() const {return h_;}
  float Get(const size_t row,const size_t col,const size_t slice=0) const {
    if (row>=h_ || col>=w_ || slice>=c_) throw std::out_of_range("Missing map pixel");
    float value;
    std::memcpy(&value, data_+sizeof(float)*((slice*h_+row)*w_+col),sizeof value);
    return value;
  }
 private:
  void* raw_=MAP_FAILED;
  const unsigned char* data_=nullptr;
  size_t span_=0, w_=0, h_=0, c_=0;
};
class Dataset {
 public:
  explicit Dataset(const size_t n) : z(n), normal(n) {}
  void attach(const int i, const std::string& dir, const std::string& name) {
    if (name.empty() || name.find('/')!=std::string::npos || name==".." ||
        z.at(i) || normal.at(i)) throw std::runtime_error("Invalid or duplicate image");
    const std::string key=name+".geometric.bin";
    z.at(i)=std::make_unique<Plane>(dir+"/stereo/depth_maps/"+key,1);
    normal.at(i)=std::make_unique<Plane>(dir+"/stereo/normal_maps/"+key,3);
    if(z.at(i)->GetWidth()!=normal.at(i)->GetWidth() ||
       z.at(i)->GetHeight()!=normal.at(i)->GetHeight())
      throw std::runtime_error("Map dimensions disagree");
  }
  std::vector<std::unique_ptr<Plane>> z, normal;
};
// Used by just one stereo_fusion Run and its fixed-order worker thread.
static std::mutex gate;
static Dataset *active=nullptr;
class Activate {
 public:
  explicit Activate(Dataset& maps) : lock(gate) {active=&maps;}
  ~Activate() {active=nullptr;}
 private:
  std::lock_guard<std::mutex> lock;
};
}  // namespace outdoor_maps
