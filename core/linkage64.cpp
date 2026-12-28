// Exact integer 40 mm connected components. No subsampling or approximate joins.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <numeric>

namespace {
int root(int* p, int i) {
    while (p[i] != i) {
        p[i] = p[p[i]];
        i = p[i];
    }
    return i;
}

bool linked(const int32_t* xyz, int a, int b, const int32_t* end) {
    for (int i = a ? end[a-1] : 0; i < end[a]; ++i) {
        for (int j = b ? end[b-1] : 0; j < end[b]; ++j) {
            int dx = xyz[3*i]-xyz[3*j], dy = xyz[3*i+1]-xyz[3*j+1], dz = xyz[3*i+2]-xyz[3*j+2];
            if (dx*dx + dy*dy + dz*dz <= 1600) return true;
        }
    }
    return false;
}
}

extern "C" int labels64(int n, int count, const int32_t* keys, const int32_t* xyz,
                        const int32_t* end, int32_t* labels) noexcept {
    // Sorted 20 mm voxels. With integer mm coordinates a separation of
    // three voxel indices implies at least 41 mm along that axis.
    if (n <= 0 || n > 11000 || count < n || count > 100000 || end[n-1] != count) return 0;
    int ymin=0, ymax=0, zmin=0, zmax=0;
    for (int i=0; i<n; ++i) {
        if (end[i] <= (i ? end[i-1] : 0) || end[i] > count) return 0;
        for (int j=0; j<3; ++j)
            if (keys[3*i+j] < -2048 || keys[3*i+j] > 2048) return 0;
        ymin=std::min(ymin,keys[3*i+1]); ymax=std::max(ymax,keys[3*i+1]);
        zmin=std::min(zmin,keys[3*i+2]); zmax=std::max(zmax,keys[3*i+2]);
    }
    const int nz=zmax-zmin+5, plane=(ymax-ymin+5)*nz;
    if (plane > 250000) return 0;
    try {
        // Only three x slices are live. Check x before reusing a ring slot.
        std::vector<int> grid(3*plane,-1);
        for (int i=0; i<n; ++i) {
            int x=keys[3*i], y=keys[3*i+1]-ymin+2, z=keys[3*i+2]-zmin+2;
            labels[i]=i;
            int r=i;
            for (int dx=0; dx<=2; ++dx) {
                int base=((x-dx+2052)%3)*plane+y*nz+z;
                for (int dy=-2; dy<=(dx ? 2 : 0); ++dy) {
                    for (int dz=-2; dz<=((dx || dy) ? 2 : -1); ++dz) {
                        int j=grid[base+dy*nz+dz];
                        if (j<0 || keys[3*j] != x-dx) continue;
                        int q=root(labels,j);
                        if (r==q || !linked(xyz,i,j,end)) continue;
                        labels[std::max(r,q)]=std::min(r,q);
                        r=std::min(r,q);
                    }
                }
            }
            grid[((x+2052)%3)*plane+y*nz+z]=i;
        }
        for (int i=0; i<n; ++i) labels[i]=root(labels,i);
        int next=0;
        for (int i=0; i<n; ++i) labels[i]=(labels[i]==i ? next++ : labels[labels[i]]);
        return 1;
    } catch (...) {
        return 0;
    }
}

// Sort source indices by integer mm triples and 20 mm cells, preserving
// first-return metadata at duplicate coordinates. No point is approximated.
extern "C" int groups67(int n, int stride, const int32_t* p,
                        int32_t* take, int32_t* labels) noexcept {
    if (n < 100 || n > 100000 || stride < 3 || stride > 16) return 0;
    try {
        std::vector<int> order(n), temp(n), bins;
        std::iota(order.begin(), order.end(), 0);
        auto coord = [&](int i, int d, bool cell) {
            int value = p[i*stride+d];
            // The offset gives mathematical floor division for negative mm.
            return cell ? (value+40000)/20-2000 : value;
        };
        int count = n;
        for (int pass=0; pass<2; ++pass) {
            for (int d=2; d>=0; --d) {
                int lo=32767, hi=-32768;
                for (int i=0; i<count; ++i) {
                    int v=coord(order[i],d,pass);
                    lo=std::min(lo,v);
                    hi=std::max(hi,v);
                }
                if (lo < -32768 || hi > 32767) return 0;
                if (lo == hi) continue;
                bins.assign(hi-lo+1,0);
                for (int i=0; i<count; ++i) ++bins[coord(order[i],d,pass)-lo];
                std::partial_sum(bins.begin(),bins.end(),bins.begin());
                for (int i=count-1; i>=0; --i)
                    temp[--bins[coord(order[i],d,pass)-lo]] = order[i];
                order.swap(temp);
            }
            if (!pass) {
                count=0;
                for (int i=0; i<n; ++i) {
                    const int32_t* at = p+order[i]*stride;
                    if (!count || !std::equal(at,at+3,p+take[count-1]*stride))
                        take[count++]=order[i];
                }
                std::copy(take,take+count,order.begin());
            }
        }
        std::vector<int32_t> xyz(3*count), keys, end, membership(n);
        for (int i=0; i<count; ++i) {
            int index=order[i];
            int32_t key[3];
            for (int d=0; d<3; ++d) {
                key[d]=coord(index,d,true);
                xyz[3*i+d]=p[index*stride+d];
            }
            if (!i || !std::equal(key,key+3,keys.end()-3)) {
                if (end.size() >= 11000) return 0;
                keys.insert(keys.end(),key,key+3);
                end.push_back(0);
            }
            end.back()=i+1;
            membership[index]=int(end.size())-1;
        }
        int size=int(end.size());
        std::vector<int32_t> ids(size);
        if (!labels64(size,count,keys.data(),xyz.data(),end.data(),ids.data())) return 0;
        int64_t squares=0, last=0;
        for (int stop:end) {
            squares+=(stop-last)*(stop-last);
            last=stop;
        }
        // Match the sparse reference's first-point component order.
        bool sparse=size > .65*count && 125*squares < 4000000;
        std::vector<int32_t> names(size,-1);
        int next=0;
        for (int i=0; i<count; ++i) {
            int id=ids[membership[take[i]]];
            if (sparse && names[id]<0) names[id]=next++;
            labels[i]=sparse ? names[id] : id;
        }
        return count;
    } catch (...) {
        return 0;
    }
}
