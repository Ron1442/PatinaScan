// Runs in a worker: reads a samples file, or trains a Random Forest on the user's samples and classifies the whole model.
const TREES=50,BINS=64,DEPTH=14,MAXPER=2500;
let seed=1;const rnd=()=>{seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};

function neighbours(I,n){const s=new Uint32Array(n+1);for(let f=0;f<I.length;f++)s[I[f]+1]+=2;for(let i=0;i<n;i++)s[i+1]+=s[i];
  const at=s.slice(),a=new Uint32Array(s[n]);for(let f=0;f<I.length;f+=3)for(let j=0;j<3;j++){const v=I[f+j];a[at[v]++]=I[f+(j+1)%3];a[at[v]++]=I[f+(j+2)%3]}return{s,a}}
function smooth(x,{s,a},times){for(let k=0;k<times;k++){const y=new Float32Array(x.length);for(let i=0;i<x.length;i++){let t=x[i];for(let e=s[i];e<s[i+1];e++)t+=x[a[e]];y[i]=t/(1+s[i+1]-s[i])}x=y}return x}

// 20 features per vertex, same groups as the project: colour 9, contrast with neighbours 8, geometry 3.
// shortcut: neighbourhoods are mesh rings of the light model, not 7/15 mm; use the full-resolution model for final figures.
function features(P,N,C,nb){const n=P.length/3,F=Array.from({length:20},()=>new Float32Array(n));
  const lin=v=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4},g=t=>t>.008856?Math.cbrt(t):7.787*t+16/116;
  for(let i=0;i<n;i++){const r=C[3*i],G=C[3*i+1],b=C[3*i+2],M=Math.max(r,G,b),m=Math.min(r,G,b),d=M-m;
    F[0][i]=r;F[1][i]=G;F[2][i]=b;F[3][i]=d?(M===r?((G-b)/d+6)%6:M===G?(b-r)/d+2:(r-G)/d+4):0;F[4][i]=M?d/M:0;F[5][i]=M;
    const R=lin(r),H=lin(G),B=lin(b),x=g((.4124*R+.3576*H+.1805*B)/.9505),y=g(.2126*R+.7152*H+.0722*B),z=g((.0193*R+.1192*H+.9505*B)/1.089);
    F[6][i]=116*y-16;F[7][i]=500*(x-y);F[8][i]=200*(y-z)}
  const L2=F[6].map(v=>v*v);[1,4].forEach((k,q)=>{const m=[6,7,8].map(c=>smooth(F[c],nb,k)),s2=smooth(L2,nb,k);
    for(let i=0;i<n;i++){for(let c=0;c<3;c++)F[9+4*q+c][i]=F[6+c][i]-m[c][i];F[12+4*q][i]=Math.sqrt(Math.max(0,s2[i]-m[0][i]**2))}});
  for(let i=0;i<n;i++){let dot=0,h=0,len=0,x=0,y=0,z=0;const a=nb.s[i],e=nb.s[i+1],k=e-a||1;
    for(let q=a;q<e;q++){const j=nb.a[q],dx=P[3*j]-P[3*i],dy=P[3*j+1]-P[3*i+1],dz=P[3*j+2]-P[3*i+2];x+=dx;y+=dy;z+=dz;len+=Math.hypot(dx,dy,dz);dot+=N[3*i]*N[3*j]+N[3*i+1]*N[3*j+1]+N[3*i+2]*N[3*j+2]}
    h=x*N[3*i]+y*N[3*i+1]+z*N[3*i+2];F[17][i]=1-dot/k;F[18][i]=len?h/len:0}
  F[19]=smooth(F[18].map(Math.abs),nb,2);return F}

function forest(F,rows,Y,K){ // rows: vertex ids, Y: class of each row; balanced bootstrap per tree
  const nf=F.length,B=F.map(f=>{const s=Float32Array.from(rows,r=>f[r]).sort();return Float32Array.from({length:BINS-1},(_,i)=>s[Math.floor((i+1)*s.length/BINS)])});
  const bin=(j,v)=>{const b=B[j];let lo=0,hi=b.length;while(lo<hi){const m=lo+hi>>1;if(v>b[m])lo=m+1;else hi=m}return lo};
  const X=F.map((f,j)=>Uint8Array.from(rows,r=>bin(j,f[r]))),by=Array.from({length:K},()=>[]);Y.forEach((y,i)=>by[y].push(i));
  const per=Math.min(MAXPER,Math.max(...by.map(b=>b.length)));
  const grow=(ids,d)=>{const c=new Float64Array(K);for(const i of ids)c[Y[i]]++;const best=c.indexOf(Math.max(...c));if(d>=DEPTH||ids.length<4||c[best]===ids.length)return{k:best};
    let top=null;for(let q=0;q<4;q++){const j=Math.floor(rnd()*nf),h=new Float64Array(BINS*K);for(const i of ids)h[X[j][i]*K+Y[i]]++;
      const l=new Float64Array(K);let nl=0;for(let b=0;b<BINS-1;b++){for(let k=0;k<K;k++){l[k]+=h[b*K+k];nl+=h[b*K+k]}const nr=ids.length-nl;if(!nl||!nr)continue;
        let sl=0,sr=0;for(let k=0;k<K;k++){sl+=l[k]**2;sr+=(c[k]-l[k])**2}const s=sl/nl+sr/nr;if(!top||s>top.s)top={s,j,b}}}
    if(!top)return{k:best};const a=[],z=[];for(const i of ids)(X[top.j][i]<=top.b?a:z).push(i);return{j:top.j,v:B[top.j][top.b],l:grow(a,d+1),r:grow(z,d+1)}};
  return Array.from({length:TREES},()=>grow(by.flatMap(b=>b.length?Array.from({length:per},()=>b[Math.floor(rnd()*b.length)]):[]),0))}

const predict=(T,F,i,v)=>{v.fill(0);for(let t of T){while(t.l)t=F[t.j][i]<=t.v?t.l:t.r;v[t.k]++}return v.indexOf(Math.max(...v))};

// Accuracy on places the forest did not learn from: connected labelled places are split into 3 groups, each tested once.
// A class with a single place is only used for training, so it gets no F1.
function test(F,labels,nb){const n=labels.length,fold=new Int8Array(n).fill(-1),seen=new Uint8Array(n),places=[[],[],[],[],[]];
  for(let i=0;i<n;i++){if(labels[i]>4||seen[i])continue;const p=[i];seen[i]=1;for(let q=0;q<p.length;q++)for(let e=nb.s[p[q]];e<nb.s[p[q]+1];e++){const j=nb.a[e];if(!seen[j]&&labels[j]===labels[i]){seen[j]=1;p.push(j)}}places[labels[i]].push(p)}
  const big=places.map(a=>a.filter(p=>p.length>4).sort((a,b)=>b.length-a.length));big.forEach(a=>{if(a.length>1)a.forEach((p,q)=>p.forEach(i=>fold[i]=q%3))});
  if(big.filter(a=>a.length>1).length<2)return{f1:null,accuracy:null};
  const M=Array.from({length:5},()=>[0,0,0,0,0]),v=new Uint8Array(5);
  for(let k=0;k<3;k++){const rows=[],Y=[],out=[];for(let i=0;i<n;i++)if(labels[i]<5)fold[i]===k?out.push(i):(rows.push(i),Y.push(labels[i]));if(!out.length)continue;const T=forest(F,rows,Y,5);for(const i of out)M[labels[i]][predict(T,F,i,v)]++}
  const sum=a=>a.reduce((x,y)=>x+y,0),all=sum(M.map(sum));
  return{accuracy:100*sum(M.map((m,k)=>m[k]))/all,f1:M.map((m,k)=>sum(m)?2*m[k]/(sum(m)+sum(M.map(q=>q[k]))):null)}}

function normals(P,I){const N=new Float32Array(P.length);for(let f=0;f<I.length;f+=3){const[a,b,c]=[3*I[f],3*I[f+1],3*I[f+2]],ux=P[b]-P[a],uy=P[b+1]-P[a+1],uz=P[b+2]-P[a+2],vx=P[c]-P[a],vy=P[c+1]-P[a+1],vz=P[c+2]-P[a+2],x=uy*vz-uz*vy,y=uz*vx-ux*vz,z=ux*vy-uy*vx;for(const v of[a,b,c]){N[v]+=x;N[v+1]+=y;N[v+2]+=z}}
  for(let i=0;i<N.length;i+=3){const l=Math.hypot(N[i],N[i+1],N[i+2])||1;N[i]/=l;N[i+1]/=l;N[i+2]/=l}return N}

// ref: another model that is already classified; the forest learns from it instead of from the user's samples
function classify({P,N,C,I,labels,ref}){seed=1;const n=P.length/3,nb=neighbours(I,n),F=features(P,N||normals(P,I),C,nb),rows=[],Y=[];
  const lab=ref?ref.labels:labels,per=[[],[],[],[],[]];for(let i=0;i<lab.length;i++)if(lab[i]<5)per[lab[i]].push(i);
  per.forEach((a,k)=>{const s=ref?Math.max(1,a.length/4000):1;for(let q=0;q<a.length;q+=s){rows.push(a[Math.floor(q)]);Y.push(k)}});
  const T=forest(ref?features(ref.P,normals(ref.P,ref.I),ref.C,neighbours(ref.I,ref.P.length/3)):F,rows,Y,5),cls=new Uint8Array(n),v=new Uint8Array(5);
  for(let i=0;i<n;i++)cls[i]=predict(T,F,i,v);
  const A=[0,0,0,0,0];for(let f=0;f<I.length;f+=3){const[a,b,c]=[I[f],I[f+1],I[f+2]],e=j=>P[3*b+j]-P[3*a+j],g=j=>P[3*c+j]-P[3*a+j];
    A[cls[b]===cls[c]?cls[b]:cls[a]]+=Math.hypot(e(1)*g(2)-e(2)*g(1),e(2)*g(0)-e(0)*g(2),e(0)*g(1)-e(1)*g(0))}
  const s=A.reduce((x,y)=>x+y);return{cls,di:A.map(x=>100*x/s),...(ref?{f1:null,accuracy:null}:test(F,labels,nb))}}

function readSamples(buf){ // -> [x,y,z,class,...]; PLY (ascii or binary) or text columns with the class in a named or the last column
  const head=new TextDecoder().decode(buf.slice(0,4000)),out=[];let lines,ix,count=Infinity;
  if(head.startsWith('ply')){const end=head.indexOf('end_header'),off=head.indexOf('\n',end)+1,H=head.slice(0,end).split(/\r?\n/).map(l=>l.trim().split(/\s+/)),props=[];let el='';
    if(end<0)throw 'format';
    for(const w of H){if(w[0]==='element'){if(!el&&w[1]!=='vertex')throw 'format';el=w[1];if(el==='vertex')count=+w[2]}else if(w[0]==='property'&&el==='vertex')props.push(w)}
    const names=props.map(w=>w[2]);ix=['x','y','z'].map(a=>names.indexOf(a));ix.push(names.findIndex(a=>/class|label/i.test(a)));if(ix.includes(-1))throw 'noclass';
    const fmt=H.find(w=>w[0]==='format')[1];
    if(fmt!=='ascii'){const S={char:1,int8:1,uchar:1,uint8:1,short:2,int16:2,ushort:2,uint16:2,int:4,int32:4,uint:4,uint32:4,float:4,float32:4,double:8,float64:8},G={char:'Int8',int8:'Int8',uchar:'Uint8',uint8:'Uint8',short:'Int16',int16:'Int16',ushort:'Uint16',uint16:'Uint16',int:'Int32',int32:'Int32',uint:'Uint32',uint32:'Uint32',float:'Float32',float32:'Float32',double:'Float64',float64:'Float64'};
      const D=new DataView(buf),le=fmt.includes('little'),o=[];let z=0;for(const w of props){if(!S[w[1]])throw 'format';o.push(z);z+=S[w[1]]}
      for(let i=0,b=off;i<count;i++,b+=z)for(const j of ix)out.push(D['get'+G[props[j][1]]](b+o[j],le));return out}
    lines=new TextDecoder().decode(buf.slice(off)).split('\n').slice(0,count)}
  else lines=new TextDecoder().decode(buf).split('\n');
  for(const l of lines){const w=l.replace(/^\/\//,'').trim().split(/[\s,;]+/);if(!w[0])continue;if(isNaN(w[0])){const n=w.map(a=>a.toLowerCase()),k=n.findIndex(a=>/class|label/.test(a));if(k>=0&&!ix){ix=['x','y','z'].map((a,i)=>n.indexOf(a)<0?i:n.indexOf(a));ix.push(k)}continue}
    if(w.length<4)throw 'noclass';for(const j of ix||[0,1,2,w.length-1])out.push(+w[j])}
  return out}

function match({buf,P,I,axes=[0,1,2],origin=[0,0,0]}){const S=readSamples(buf),n=P.length/3;if(!S.length)throw 'format';
  let e=0;for(let f=0;f<3000&&f<I.length;f+=3)e+=Math.hypot(...[0,1,2].map(j=>P[3*I[f]+j]-P[3*I[f+1]+j]));const h=2*e/Math.min(1000,I.length/3);
  const lo=[1/0,1/0,1/0],hi=[-1/0,-1/0,-1/0];for(let i=0;i<P.length;i++){lo[i%3]=Math.min(lo[i%3],P[i]);hi[i%3]=Math.max(hi[i%3],P[i])}
  const nx=Math.ceil((hi[0]-lo[0])/h)+3,ny=Math.ceil((hi[1]-lo[1])/h)+3,cell=(x,y,z)=>x+nx*(y+ny*z),g=new Map();
  for(let i=0;i<n;i++){const k=cell(...[0,1,2].map(j=>1+Math.floor((P[3*i+j]-lo[j])/h)));g.has(k)?g.get(k).push(i):g.set(k,[i])}
  const V=new Uint32Array(5*n);let hit=0,q=[0,0,0];
  for(let s=0;s<S.length;s+=4){const k=S[s+3];if(!Number.isInteger(k)||k<0||k>4)throw 'classes';for(let j=0;j<3;j++)q[j]=S[s+axes[j]]-origin[j];
    if(q.some((v,j)=>!(v>=lo[j]-h&&v<=hi[j]+h)))continue;const c=q.map((v,j)=>1+Math.floor((v-lo[j])/h));let bd=h*h,bi=-1;
    for(let x=-1;x<2;x++)for(let y=-1;y<2;y++)for(let z=-1;z<2;z++)for(const i of g.get(cell(c[0]+x,c[1]+y,c[2]+z))||[]){const d=(P[3*i]-q[0])**2+(P[3*i+1]-q[1])**2+(P[3*i+2]-q[2])**2;if(d<bd){bd=d;bi=i}}
    if(bi>=0){hit++;V[5*bi+k]++}}
  if(hit<S.length/8)throw 'position'; // under half of the points lie on this model
  const v=[[],[],[],[],[]];for(let i=0;i<n;i++){const c=V.subarray(5*i,5*i+5),m=Math.max(...c);if(m)v[c.indexOf(m)].push(i)}return{v,points:S.length/4,hit}}

self.onmessage=e=>{try{self.postMessage({ok:(e.data.buf?match:classify)(e.data)})}catch(x){self.postMessage({err:typeof x==='string'?x:'fail: '+x.message})}};
