#include <algorithm>
#include <vector>
#include <cmath>
#include <numeric>
#include <map>
#include <cstdio>
#include <array>
using namespace std;
struct V{
 double x,y,z;
 double& operator[](int i){return i==0?x:i==1?y:z;}
 V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 V operator*(double k)const{return{x*k,y*k,z*k};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V cross(V b)const{return{y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 double len()const{return sqrt(dot(*this));}
 V unit()const{return *this*(1/max(len(),1e-24));}
};
struct Box{
 V a{1e30,1e30,1e30},b{-1e30,-1e30,-1e30};
 void add(V v){for(int i=0;i<3;i++){a[i]=min(a[i],v[i]);b[i]=max(b[i],v[i]);}}
 bool meet(Box r){for(int i=0;i<3;i++)if(a[i]>r.b[i]||b[i]<r.a[i])return false;return true;}
};
extern "C" int normals(float *v,int nv,int*t,int nt,int R,double *counts){
 vector<V> pts(nv),nrm(nt);Box bb;
 for(int i=0;i<nv;i++){pts[i]={v[3*i],v[3*i+1],v[3*i+2]};bb.add(pts[i]);}
 double scale=1/max((bb.b-bb.a).len(),1e-15);
 for(auto&p:pts)p=(p-(bb.a+bb.b)*.5)*scale;
 auto tri=(int(*)[3])t;
 for(int i=0;i<nt;i++){
  auto f=tri[i];V a=pts[f[0]],b=pts[f[1]],c=pts[f[2]];
  nrm[i]=(b-a).cross(c-a).unit();
 }
 vector<V> pr(nv);int view=0;
 double phi=(1+sqrt(5.))/2;
 for(V axis:vector<V>{{0,1,phi},{0,-1,phi},{1,phi,0},{-1,phi,0},{phi,0,1},{phi,0,-1}}){
  V z=axis.unit(),x=z.cross({1.,0,0}).unit(),y=z.cross(x);
  auto project=[&](V v){return V{(v.dot(x)+.5)*R,(v.dot(y)+.5)*R,v.dot(z)*R};};
  for(int i=0;i<nv;i++)pr[i]=project(pts[i]);
  vector<float> near(R*R,1e8f),far(R*R,-1e8f);vector<int> low(R*R,-1),high(R*R,-1);
  for(int i=0;i<nt;i++){
   auto f=tri[i];V a=pr[f[0]],b=pr[f[1]],c=pr[f[2]],u=b-a,w=c-a;
   double det=u.x*w.y-w.x*u.y;if(abs(det)<1e-12)continue;
   int x0=max(0,(int)ceil(min({a.x,b.x,c.x})-.5)),x1=min(R-1,(int)floor(max({a.x,b.x,c.x})-.5));
   int y0=max(0,(int)ceil(min({a.y,b.y,c.y})-.5)),y1=min(R-1,(int)floor(max({a.y,b.y,c.y})-.5));
   for(int k=y0;k<=y1;k++)for(int j=x0;j<=x1;j++){
    double X=j+.5-a.x,Y=k+.5-a.y,p=(X*w.y-Y*w.x)/det,q=(Y*u.x-X*u.y)/det;
    if(p<0||q<0||p+q>1)continue;
    int l=k*R+j;double h=a.z+p*u.z+q*w.z;
    if(h<near[l]){low[l]=i;near[l]=h;}if(h>far[l]){high[l]=i;far[l]=h;}
   }
  }
  for(int side=0;side<2;side++,view++){
   auto &id=side?high:low;auto &depth=side?far:near;
   for(int y=0;y<R;y++)for(int x=0;x<R;x++){
    int p=y*R+x,i=id[p]; if(i<0)continue;
    for(int ax=0;ax<2;ax++)for(int level=0;level<3;level++){
     int dist=1<<level,offset=dist*(ax?R:1);
     if((ax?y:x)+dist>=R)continue;
     int q=p+offset,j=id[q];if(j<0)continue;
     double h=abs(depth[q]-depth[p])/dist;
     double co=abs(nrm[i].dot(nrm[j]));
     int bin=(h>2.0?5:co>=.999990480720735?0:co>=.999390827019096?1:co>=.99026806874157?2:co>=.866025403784?3:4);
     counts[(view*3+level)*6+bin]+=1;
    }
   }
  }
 }
 return view;
}
