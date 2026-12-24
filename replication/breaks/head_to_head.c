// size/power of tests with a break. usage: s T reps phi levelshift slopechange lambda seed hb
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
static unsigned long long S[2];
static double U(){unsigned long long a=S[0],b=S[1];S[0]=b;a^=a<<23;S[1]=a^b^(a>>17)^(b>>26);return ((S[1]+b)>>11)*0x1.0p-53;}
static double N(){return sqrt(-2*log(1-U()))*cos(6.283185307179586*U());}
#define M 1200
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
// t-ratio on last column by modified Gram-Schmidt; also returns ssr
static double tlast(int n,int c,double X[][M],double*y,double*ssr){
 static double Q[8][M],e[M];double t=0;memcpy(e,y,n*8);double th=0,rn=1;
 for(int j=0;j<c;j++){memcpy(Q[j],X[j],n*8);double n0=0;for(int i=0;i<n;i++)n0+=Q[j][i]*Q[j][i];
  for(int r=0;r<2;r++)for(int k=0;k<j;k++){double s=0;for(int i=0;i<n;i++)s+=Q[k][i]*Q[j][i];for(int i=0;i<n;i++)Q[j][i]-=s*Q[k][i];}
  double s=0;for(int i=0;i<n;i++)s+=Q[j][i]*Q[j][i];if(s<1e-20*n0){if(j==c-1)return 0;memset(Q[j],0,n*8);continue;}
  s=1/sqrt(s);for(int i=0;i<n;i++)Q[j][i]*=s;th=0;for(int i=0;i<n;i++)th+=Q[j][i]*e[i];for(int i=0;i<n;i++)e[i]-=th*Q[j][i];}
 double s=0;for(int i=0;i<n;i++)s+=e[i]*e[i];if(ssr)*ssr=s;return th/sqrt(s/(n-c));}
static double za(double*y,int n,int both){static double X[8][M],d[M];int m=n-1;double best=1e9;
 for(int i=0;i<m;i++){d[i]=y[i+1]-y[i];X[0][i]=1;X[1][i]=(i+1.)/n;}
 for(int b=2;b<=n-3;b++){int c=2;for(int i=0;i<m;i++)X[c][i]=(i+1>=b)?(i+2.-b)/n:0;c++;
  if(both){for(int i=0;i<m;i++)X[c][i]=i+1>=b;c++;}
  for(int i=0;i<m;i++)X[c][i]=y[i]-y[0];c++;double t=tlast(m,c,X,d,0);if(t<best)best=t;}
 return best;}
// fixed break date, both + impulse dummy: invariant to a break at that date under the null
static double fixd(double*y,int n,int tb){static double X[8][M],d[M];int m=n-1;
 for(int i=0;i<m;i++){int t=i+1;d[i]=y[t]-y[i];X[0][i]=1;X[1][i]=t/(double)n;X[2][i]=t>=tb;X[3][i]=t>=tb?(t-tb+1.)/n:0;X[4][i]=t==tb;X[5][i]=y[i]-y[0];}
 return tlast(m,6,X,d,0);}
static int estd(double*y,int n){static double X[8][M];double best=1e300;int bb=0;for(int tb=n*.15;tb<n*.85;tb++){
 for(int t=0;t<n;t++){X[0][t]=1;X[1][t]=t/(double)n;X[2][t]=t>=tb;X[3][t]=t>=tb?(t-tb+1.)/n:0;}double s;tlast(n,4,X,y,&s);if(s<best){best=s;bb=tb;}}return bb;}
static double *R;static int nn;
#define RS(i,j) R[(size_t)(i)*nn+(j)]
static double hb(double*y,int n,int*nb){ // Bai-Perron (h=15%,BIC) on x~1+t+x(-1), then length-weighted ZA-trend
 int m=n-1,h=(int)(0.15*m);nn=m;
 for(int i=0;i+h<=m;i++){long double a=0,b=0,c=0,p=0,q=0,r=0,s=0,u=0,v=0;int k=0;
  for(int j=i;j<m;j++){long double t=j-i,x=y[j]-y[i],z=y[j+1]-y[i];k++;a+=t;b+=x;c+=t*t;p+=t*x;q+=x*x;r+=z;s+=t*z;u+=x*z;v+=z*z;
   if(k>=h){long double A=c-a*a/k,B=p-a*b/k,C=q-b*b/k,D=s-a*r/k,E=u-b*r/k,V=v-r*r/k;long double C2=C-B*B/A,E2=E-B*D/A;RS(i,j)=V-D*D/A-E2*E2/C2;}}}
 static double F[7][M];static int P[7][M];int K=5;for(int j=h-1;j<m;j++)F[0][j]=RS(0,j);
 for(int k=1;k<=K;k++)for(int j=(k+1)*h-1;j<m;j++){F[k][j]=1e300;for(int c=k*h-1;c+h<=j;c++){double f=F[k-1][c]+RS(c+1,j);if(f<F[k][j]){F[k][j]=f;P[k][j]=c;}}}
 int bk=0;double bb=1e300;for(int k=0;k<=K;k++){if((k+1)*h>m)break;double f=m*log(F[k][m-1]/m)+log(m)*4*(k+1);if(f<bb){bb=f;bk=k;}}
 int cut[8],j=m-1;for(int k=bk;k>0;k--){j=P[k][j];cut[k-1]=j+1;}int kk=bk>3?3:bk;*nb=bk;int s=0;double z=0;
 for(int k=0;k<=kk;k++){int e=k<kk?cut[k]:n;z+=(e-s)/(double)n*za(y+s,e-s,0);s=e;}return z;}

static double P1[M],P2[M];static int lo,hi;
// ssr of diffs d[a..b) about the mean, excluding index e (e<0: none)
static double seg(double*d,int a,int b,int e){double n=b-a,s=P1[b]-P1[a],q=P2[b]-P2[a];if(e>=a&&e<b){n--;s-=d[e];q-=d[e]*d[e];}return n>0?q-s*s/n:0;}
// is date b consistent with the null model having its only break at b: sup-F for one more break, invariant to the break at b
static double second(double*d,int m,int b){int ib=b-1;double base=seg(d,0,ib,-1)+seg(d,ib+1,m,-1),best=1e300;
 for(int c=lo;c<hi;c++){int ic=c-1;if(ic==ib)continue;double v=ic<ib?seg(d,0,ic,-1)+seg(d,ic+1,ib,-1)+seg(d,ib+1,m,-1):seg(d,0,ib,-1)+seg(d,ib+1,ic,-1)+seg(d,ic+1,m,-1);if(v<best)best=v;}
 return base/best;}
static double y[M],d[M];static void prep(int T){P1[0]=P2[0]=0;for(int i=0;i<T-1;i++){d[i]=y[i+1]-y[i];P1[i+1]=P1[i]+d[i];P2[i+1]=P2[i]+d[i]*d[i];}}
// Lee-Strazicich LM: dy on dZ, S=y-psi-Z'delta; dy on dZ,S(-1); min over dates 10%..90% (no lags, i.e. k=0)
static double ls(double*y,int n,int both,int b0,int b1){static double X[8][M],d[M],W[M],s[M];int m=n-1;double best=1e9;for(int i=0;i<m;i++)d[i]=y[i+1]-y[i];
 for(int tb=b0;tb<b1;tb++){ // t=i+1; D=1(t>=tb), DT=(t-tb+1)+ ; dD=1(t==tb), dDT=1(t>=tb)
  double sl=0,sr=0;int ib=tb-1;for(int i=0;i<m;i++){if(i<ib)sl+=d[i];else if(both&&i>ib)sr+=d[i];else if(!both&&i!=ib)sl+=d[i];}
  if(both){sl/=ib;sr/=m-ib-1;}else sl/=m-1;
  // residual of dy on dZ; partial sums give S
  double c=0;for(int i=0;i<m;i++){W[i]=c;double e=i==ib?0:d[i]-((both&&i>ib)?sr:sl);c+=e;}
  int k=0;for(int i=0;i<m;i++){X[0][i]=1;X[1][i]=i==ib;}k=2;if(both){for(int i=0;i<m;i++)X[k][i]=i>=ib;k++;}memcpy(X[k],W,m*8);k++;
  double t=tlast(m,k,X,d,0);if(t<best)best=t;}return best;}

#define NS 7
static int bd;static double Fm;
static void stats(double*z,int T,double*o){memcpy(y,z,8*T);prep(T);int m=T-1;double tot=seg(d,0,m,-1),best=1e300;bd=lo;
 for(int b=lo;b<hi;b++){double v=seg(d,0,b-1,-1)+seg(d,b,m,-1);if(v<best){best=v;bd=b;}}Fm=tot/best;int be=estd(z,T);
 o[0]=ls(z,T,1,.1*T,.9*T);o[1]=ls(z,T,1,bd,bd+1);o[2]=ls(z,T,1,be,be+1);o[3]=fixd(z,T,be);o[4]=fixd(z,T,bd);o[5]=1e9;for(int b=lo;b<hi;b++){double t=fixd(z,T,b);if(t<o[5])o[5]=t;}o[6]=ls(z,T,0,.1*T,.9*T);}
int main(int c,char**v){int T=atoi(v[1]),B=atoi(v[2]);double ph=atof(v[3]),l=atof(v[4]),sl=atof(v[5]),la=atof(v[6]);S[0]=atoi(v[7])*0x9E3779B97F4A7C15ULL;S[1]=88172645463325252ULL;double fc=atof(v[8]);for(int i=0;i<20;i++)U();
 lo=.15*T;hi=.85*T;int tb=T*la;static double z[M],w[M],q[M];double a[NS],b[NS],b2[NS];
 for(int r=0;r<B;r++){double x=0;for(int t=0;t<T;t++){x=ph*x+N();z[t]=x+(t>=tb?l+sl*(t-tb+1):0);}stats(z,T,a);double F0=Fm;int k=bd;
  double g1=P1[k-1]/(k-1),g2=(P1[T-1]-P1[k])/(T-1-k),imp=d[k-1],g=P1[T-1]/(T-1);double e[M];memcpy(e,d,8*T);
  for(int V=0;V<2;V++){int br=V==0||F0>fc;double x2=0;w[0]=0;for(int i=0;i<T-1;i++){double mu=br?(i<k-1?g1:g2):g;double u=br&&i==k-1?0:e[i]-mu;double sg=U()<.5?-1:1;
    if(br&&i==k-1){int j=U()*(T-1);if(j==k-1)j=0;u=e[j]-(j<k-1?g1:g2);x2+=imp+sg*u*0;} else x2+=mu+sg*u; w[i+1]=x2;}stats(w,T,V?b2:b);}
  for(int i=0;i<NS;i++)printf("%g ",a[i]);for(int i=0;i<NS;i++)printf("%g ",b[i]);for(int i=0;i<NS;i++)printf("%g ",b2[i]);printf("%g\n",F0);}}
