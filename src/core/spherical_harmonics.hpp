#pragma once

namespace blitz {

#ifdef __CUDACC__
#define BLITZ_SH_INLINE __host__ __device__ __forceinline__
#else
#define BLITZ_SH_INLINE inline
#endif

// Emits the real SH coefficient index, basis value and Cartesian derivative.
template<class Emit>
BLITZ_SH_INLINE void higher_sh(int degree, float x, float y, float z, Emit emit) {
    const float xx = x*x, yy = y*y, zz = z*z;
    const auto term = [&](int i, float c, float value, float dx, float dy, float dz) {
        emit(i,c*value,c*dx,c*dy,c*dz);
    };
    term(4,  1.0925484305920792f, x*y,                 y,              x,                 0.f);
    term(5, -1.0925484305920792f, y*z,                 0.f,            z,                 y);
    term(6,  .31539156525252005f, 2.f*zz-xx-yy,        -2.f*x,         -2.f*y,            4.f*z);
    term(7, -1.0925484305920792f, x*z,                 z,              0.f,               x);
    term(8,  .5462742152960396f,  xx-yy,               2.f*x,          -2.f*y,            0.f);
    if (degree == 2)
        return;
    term(9,  -.5900435899266435f, y*(3.f*xx-yy),        6.f*x*y,        3.f*(xx-yy),       0.f);
    term(10,  2.890611442640554f, x*y*z,                y*z,            x*z,               x*y);
    term(11, -.4570457994644658f, y*(4.f*zz-xx-yy),     -2.f*x*y,       4.f*zz-xx-3.f*yy, 8.f*y*z);
    term(12,  .3731763325901154f, z*(2.f*zz-3.f*xx-3.f*yy),
                                                     -6.f*x*z,       -6.f*y*z,          6.f*zz-3.f*(xx+yy));
    term(13, -.4570457994644658f, x*(4.f*zz-xx-yy),     4.f*zz-3.f*xx-yy, -2.f*x*y,       8.f*x*z);
    term(14,  1.445305721320277f, z*(xx-yy),            2.f*x*z,        -2.f*y*z,          xx-yy);
    term(15, -.5900435899266435f, x*(xx-3.f*yy),        3.f*(xx-yy),    -6.f*x*y,          0.f);
}

#undef BLITZ_SH_INLINE

}
