#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;

struct Vec3 { float x, y, z; };

static inline void draw_tri_cam(
    const Vec3& c0, const Vec3& c1, const Vec3& c2,
    const Vec3& w0v, const Vec3& w1v, const Vec3& w2v,
    float nx, float ny, float nz,
    float u0, float inv_du, float v1, float inv_dv, float cam_z, int is_ortho,
    int oid, int W, int H,
    float* zbuf, float* nbuf, float* pbuf, int* obuf, int& drawn
) {
    float d0 = -c0.z, d1 = -c1.z, d2 = -c2.z;
    Vec3 cs[3] = {c0, c1, c2};
    float sd[3] = {d0, d1, d2};
    float sx[3], sy[3];
    for (int k = 0; k < 3; ++k) {
        float px = cs[k].x, py = cs[k].y;
        if (!is_ortho) {
            float sc = (-cam_z) / sd[k];
            px *= sc; py *= sc;
        }
        sx[k] = (px - u0) * inv_du * W;
        sy[k] = (v1 - py) * inv_dv * H;
    }
    int minx = max(0, (int)floor(min({sx[0], sx[1], sx[2]})));
    int maxx = min(W - 1, (int)ceil(max({sx[0], sx[1], sx[2]})));
    int miny = max(0, (int)floor(min({sy[0], sy[1], sy[2]})));
    int maxy = min(H - 1, (int)ceil(max({sy[0], sy[1], sy[2]})));
    if (minx > maxx || miny > maxy) return;

    float area = (sx[1] - sx[0])*(sy[2] - sy[0]) - (sy[1] - sy[0])*(sx[2] - sx[0]);
    if (fabsf(area) < 1e-7f) return;
    float inv_area = 1.0f / area;

    float inv_d0 = 1.0f / d0, inv_d1 = 1.0f / d1, inv_d2 = 1.0f / d2;
    for (int y = miny; y <= maxy; ++y) {
        float py = y + 0.5f;
        for (int x = minx; x <= maxx; ++x) {
            float px = x + 0.5f;
            float b0 = ((sx[1] - px)*(sy[2] - py) - (sy[1] - py)*(sx[2] - px)) * inv_area;
            float b1 = ((sx[2] - px)*(sy[0] - py) - (sy[2] - py)*(sx[0] - px)) * inv_area;
            float b2 = 1.0f - b0 - b1;
            if (b0 < -1e-5f || b1 < -1e-5f || b2 < -1e-5f) continue;
            float d, bw0, bw1, bw2;
            if (is_ortho) {
                d = b0*d0 + b1*d1 + b2*d2;
                bw0 = b0; bw1 = b1; bw2 = b2;
            } else {
                float id = b0*inv_d0 + b1*inv_d1 + b2*inv_d2;
                if (id <= 1e-12f) continue;
                d = 1.0f / id;
                bw0 = b0 * inv_d0 * d;
                bw1 = b1 * inv_d1 * d;
                bw2 = b2 * inv_d2 * d;
            }
            int pidx = y * W + x;
            if (d < zbuf[pidx]) {
                zbuf[pidx] = d;
                obuf[pidx] = oid;
                nbuf[3*pidx] = nx; nbuf[3*pidx+1] = ny; nbuf[3*pidx+2] = nz;
                pbuf[3*pidx]   = bw0*w0v.x + bw1*w1v.x + bw2*w2v.x;
                pbuf[3*pidx+1] = bw0*w0v.y + bw1*w1v.y + bw2*w2v.y;
                pbuf[3*pidx+2] = bw0*w0v.z + bw1*w1v.z + bw2*w2v.z;
                drawn++;
            }
        }
    }
}

extern "C" int rasterize_mesh(
    const float* verts, int nv,
    const int* tris, int nt,
    const float* m_world,
    const float* m_cam,
    float u0, float u1, float v0, float v1, float cam_z, int is_ortho,
    float clip_near, float clip_far,
    int oid, int W, int H,
    float* zbuf, float* nbuf, float* pbuf, int* obuf
) {
    vector<Vec3> wx(nv), cx(nv);
    // Transform vertices and also check quick screen AABB
    for (int i = 0; i < nv; ++i) {
        float x = verts[3*i], y = verts[3*i+1], z = verts[3*i+2];
        float X = m_world[0]*x + m_world[1]*y + m_world[2]*z + m_world[3];
        float Y = m_world[4]*x + m_world[5]*y + m_world[6]*z + m_world[7];
        float Z = m_world[8]*x + m_world[9]*y + m_world[10]*z + m_world[11];
        wx[i] = {X, Y, Z};
        cx[i] = {
            m_cam[0]*X + m_cam[1]*Y + m_cam[2]*Z + m_cam[3],
            m_cam[4]*X + m_cam[5]*Y + m_cam[6]*Z + m_cam[7],
            m_cam[8]*X + m_cam[9]*Y + m_cam[10]*Z + m_cam[11]
        };
    }
    float inv_du = 1.0f / (u1 - u0);
    float inv_dv = 1.0f / (v1 - v0);
    int drawn = 0;

    for (int t = 0; t < nt; ++t) {
        int i0 = tris[3*t], i1 = tris[3*t+1], i2 = tris[3*t+2];
        float d0 = -cx[i0].z, d1 = -cx[i1].z, d2 = -cx[i2].z;
        if (d0 <= clip_near && d1 <= clip_near && d2 <= clip_near) continue;
        if (d0 >= clip_far && d1 >= clip_far && d2 >= clip_far) continue;

        // World true geometric face normal
        Vec3 p0 = wx[i0], p1 = wx[i1], p2 = wx[i2];
        float ax = p1.x - p0.x, ay = p1.y - p0.y, az = p1.z - p0.z;
        float bx = p2.x - p0.x, by = p2.y - p0.y, bz = p2.z - p0.z;
        float nx = ay*bz - az*by, ny = az*bx - ax*bz, nz = ax*by - ay*bx;
        float nl = sqrtf(nx*nx + ny*ny + nz*nz);
        if (nl < 1e-12f) continue;
        nx /= nl; ny /= nl; nz /= nl;

        // Flip normal to face camera
        float cnx = m_cam[0]*nx + m_cam[1]*ny + m_cam[2]*nz;
        float cny = m_cam[4]*nx + m_cam[5]*ny + m_cam[6]*nz;
        float cnz = m_cam[8]*nx + m_cam[9]*ny + m_cam[10]*nz;
        if (is_ortho) {
            if (cnz < 0.0f) { nx = -nx; ny = -ny; nz = -nz; }
        } else {
            // Use centroid of vertices in front of camera
            Vec3 cc = cx[i0];
            if (d1 > d0 && d1 >= d2) cc = cx[i1];
            else if (d2 > d0 && d2 > d1) cc = cx[i2];
            if (cc.x*cnx + cc.y*cny + cc.z*cnz > 0.0f) { nx = -nx; ny = -ny; nz = -nz; }
        }

        if (d0 > clip_near && d1 > clip_near && d2 > clip_near) {
            draw_tri_cam(cx[i0], cx[i1], cx[i2], p0, p1, p2, nx, ny, nz,
                         u0, inv_du, v1, inv_dv, cam_z, is_ortho, oid, W, H, zbuf, nbuf, pbuf, obuf, drawn);
        } else {
            // Sutherland-Hodgman clip against near plane d = clip_near (cz = -clip_near)
            Vec3 pc[3] = {cx[i0], cx[i1], cx[i2]};
            Vec3 pw[3] = {p0, p1, p2};
            float pd[3] = {d0, d1, d2};
            Vec3 oc[4], ow[4];
            int nout = 0;
            for (int k = 0; k < 3; ++k) {
                int kn = (k + 1) % 3;
                bool in0 = pd[k] > clip_near, in1 = pd[kn] > clip_near;
                if (in0) { oc[nout] = pc[k]; ow[nout] = pw[k]; nout++; }
                if (in0 != in1) {
                    float alpha = (clip_near - pd[k]) / (pd[kn] - pd[k]);
                    oc[nout] = {pc[k].x + alpha*(pc[kn].x - pc[k].x),
                                pc[k].y + alpha*(pc[kn].y - pc[k].y),
                                -clip_near - 1e-5f};
                    ow[nout] = {pw[k].x + alpha*(pw[kn].x - pw[k].x),
                                pw[k].y + alpha*(pw[kn].y - pw[k].y),
                                pw[k].z + alpha*(pw[kn].z - pw[k].z)};
                    nout++;
                }
            }
            if (nout >= 3) {
                draw_tri_cam(oc[0], oc[1], oc[2], ow[0], ow[1], ow[2], nx, ny, nz,
                             u0, inv_du, v1, inv_dv, cam_z, is_ortho, oid, W, H, zbuf, nbuf, pbuf, obuf, drawn);
            }
            if (nout == 4) {
                draw_tri_cam(oc[0], oc[2], oc[3], ow[0], ow[2], ow[3], nx, ny, nz,
                             u0, inv_du, v1, inv_dv, cam_z, is_ortho, oid, W, H, zbuf, nbuf, pbuf, obuf, drawn);
            }
        }
    }
    return drawn;
}
