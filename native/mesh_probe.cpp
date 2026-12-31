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
struct Node{Box box;int l,r,start,end,id;};
struct Seg{int a,b;V p,q;double sine;};
struct Mesh{
 vector<V> pts,nrm,ctr;
 vector<array<int,3>> tri;
 vector<int> order,par,root;
 vector<Node> nodes;
 vector<Seg> lines;
 int find(int x){while(par[x]!=x){par[x]=par[par[x]];x=par[x];}return x;}
 int build(int s,int e){
  Node r;r.start=s;r.end=e;r.l=r.r=-1;r.id=root[order[s]];
  for(int i=s;i<e;i++){int j=order[i];if(root[j]!=r.id)r.id=-1;for(int k:tri[j])r.box.add(pts[k]);}
  int here=nodes.size();nodes.push_back(r);
  if(e-s>8){
   V ext=r.box.b-r.box.a;int a=ext.y>ext.x?1:0;if(ext.z>ext[a])a=2;int m=(s+e)/2;
   nth_element(order.begin()+s,order.begin()+m,order.begin()+e,[&](int x,int y){return ctr[x][a]<ctr[y][a];});
   int l=build(s,m),h=build(m,e);nodes[here].l=l;nodes[here].r=h;
  }
  return here;
 }
 bool cut(int i,V n,V o,V &a,V &b){
  auto f=tri[i];double z[3],lo=1e9,hi=-1e9;
  for(int k=0;k<3;k++){double v=(pts[f[k]]-o).dot(n);z[k]=v;lo=min(lo,v);hi=max(hi,v);}
  if(lo>=-1e-7||hi<=1e-7)return false;
  int t=0;
  for(int k=0;k<3;k++){int j=(k+1)%3;if((z[k]>0)!=(z[j]>0)){V u=pts[f[k]],v=pts[f[j]];(t++?b:a)=u+(v-u)*(z[k]/(z[k]-z[j]));}}
  return t==2;
 }
 void test(int i,int j){
  if(root[i]==root[j])return;
  V d=nrm[i].cross(nrm[j]);double sn=d.len();
  if(sn<0.2588190451)return;
  V a,b,c,e;
  if(!cut(i,nrm[j],pts[tri[j][0]],a,b)||!cut(j,nrm[i],pts[tri[i][0]],c,e))return;
  d=d*(1/sn);double u=(c-a).dot(d),v=(e-a).dot(d),w=(b-a).dot(d);
  double lo=max(min(u,v),min(w,0.)),hi=min(max(u,v),max(w,0.));
  if(hi-lo>1e-7)lines.push_back({min(root[i],root[j]),max(root[i],root[j]),a+d*lo,a+d*hi,sn});
 }
 void cross(int u,int v){
  auto &a=nodes[u],&b=nodes[v];if((a.id>=0&&a.id==b.id)||!a.box.meet(b.box))return;
  if(a.l<0&&b.l<0){
   for(int i=a.start;i<a.end;i++)for(int j=(u==v?i+1:b.start);j<b.end;j++)test(order[i],order[j]);
  }else if(u==v){cross(a.l,a.l);cross(a.l,a.r);cross(a.r,a.r);}
  else if(b.l<0||(a.l>=0&&a.end-a.start>=b.end-b.start)){cross(a.l,v);cross(a.r,v);}
  else{cross(u,b.l);cross(u,b.r);}
 }
};
extern "C" int detect(float *v,int nv,int*t,int nt,int *labels,double *exposure,const char*path){
 Mesh m;m.pts.resize(nv);m.par.resize(nv);iota(m.par.begin(),m.par.end(),0);
 Box bb;
 for(int i=0;i<nv;i++){m.pts[i]={v[3*i],v[3*i+1],v[3*i+2]};}
 for(int i=0;i<nt;i++){
  int a=t[3*i],b=t[3*i+1],c=t[3*i+2];m.tri.push_back({a,b,c});for(int k:{a,b,c})bb.add(m.pts[k]);
  m.par[m.find(b)]=m.find(a);m.par[m.find(c)]=m.find(a);
 }
 double scale=1/max((bb.b-bb.a).len(),1e-15);for(auto&p:m.pts)p=(p-(bb.a+bb.b)*.5)*scale;
 for(int i=0;i<nt;i++){
  auto f=m.tri[i];V a=m.pts[f[0]],b=m.pts[f[1]],c=m.pts[f[2]];
  m.nrm.push_back((b-a).cross(c-a).unit());m.ctr.push_back((a+b+c)*(1./3));
  m.root.push_back(labels[i]=m.find(f[0]));m.order.push_back(i);
 }
 m.build(0,nt);m.cross(0,0);
 const int R=256;vector<V> pr(nv);
 vector<unsigned char> seen(m.lines.size());
 double phi=(1+sqrt(5.))/2;
 for(V axis:vector<V>{{0,1,phi},{0,-1,phi},{1,phi,0},{-1,phi,0},{phi,0,1},{phi,0,-1}}){
  V z=axis.unit(),x=z.cross({1.,0,0}).unit(),y=z.cross(x);
  auto project=[&](V v){return V{(v.dot(x)+.5)*R,(v.dot(y)+.5)*R,v.dot(z)*R};};
  for(int i=0;i<nv;i++)pr[i]=project(m.pts[i]);
  vector<float> near(R*R,1e8f),far(R*R,-1e8f);vector<int> low(R*R,-1),high(R*R,-1);
  for(int i=0;i<nt;i++){
   auto f=m.tri[i];V a=pr[f[0]],b=pr[f[1]],c=pr[f[2]],u=b-a,w=c-a;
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
  for(int i=0;i<R*R;i++)if(low[i]>=0){exposure[low[i]]++;exposure[high[i]]++;}
  for(int i=0;i<(int)m.lines.size();i++){
   auto &s=m.lines[i];V p=project((s.p+s.q)*.5);
   int l=min(R-1,max(0,int(p.x)))+R*min(R-1,max(0,int(p.y)));
   if((low[l]>=0&&abs(near[l]-p.z)<1.5)||(high[l]>=0&&abs(far[l]-p.z)<1.5))seen[i]++;
  }
 }
 map<pair<int,int>,array<double,3>> sums;
 for(int i=0;i<(int)m.lines.size();i++){
  auto &s=m.lines[i];auto &r=sums[{s.a,s.b}];double d=(s.p-s.q).len();r[0]+=d;
  if(seen[i])r[1]+=d*s.sine;
  if(seen[i]>=2)r[2]+=d*s.sine;
 }
 FILE*f=fopen(path,"w");if(!f)return -1;
 for(auto &i:sums)fprintf(f,"%d %d %.10g %.10g %.10g\n",i.first.first,i.first.second,i.second[0],i.second[1],i.second[2]);
 fclose(f);return m.lines.size();
}
