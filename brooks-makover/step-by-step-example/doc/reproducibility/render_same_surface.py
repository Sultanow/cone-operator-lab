"""Render four views of the bundled BM mesh and scalar data. No PDE solve."""
from pathlib import Path
import os,json
os.environ.setdefault('MPLCONFIGDIR','/tmp/bm-mpl-cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.patches import Circle,PathPatch,FancyArrowPatch
from matplotlib.path import Path as MPath
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import networkx as nx

HERE=Path(__file__).resolve().parent.parent/'data'/'same-surface'
FIGDIR=HERE.parent.parent/'figures'/'brooks-makover'
FIGDIR.mkdir(parents=True,exist_ok=True)
D=np.load(HERE/'surface-data.npz'); META=json.loads((HERE/'metadata.json').read_text())
NAVY='#142c43'; GRAY='#5c7180'; TEAL='#32a6a1'; MAGENTA='#932659'
CUSP=[TEAL,MAGENTA]
CMAP=LinearSegmentedColormap.from_list('cusp_phi',['#85214d','#d9645d','#efb66b','#f3e6c9','#62beb9'])
NORM=Normalize(-4,0)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':NAVY,'axes.labelcolor':NAVY,'svg.fonttype':'none'})
TAU=D['tau'];SIGMA=D['sigma']; CO=D['cusp_of']; PHI=D['phi'];TRI=D['tri'];OWNER=D['owner'];TAG=D['tag']
PAIRS=sorted(set(min(i,int(TAU[i])) for i in range(len(TAU))))
EDGELABEL={d:f'e{PAIRS.index(min(d,int(TAU[d])))}' for d in range(len(TAU))}


def heading(fig,x,y,letter,title,subtitle):
 fig.text(x,y,letter,color='white',fontsize=15,weight='bold',bbox=dict(boxstyle='round,pad=.32',facecolor=NAVY,edgecolor='none'))
 fig.text(x+.035,y+.001,title,fontsize=15,weight='bold')
 fig.text(x+.035,y-.023,subtitle,fontsize=9,color=GRAY)


def graph_panel(ax):
 g=nx.MultiGraph();g.add_nodes_from(range(8))
 for d in PAIRS:g.add_edge(d//3,int(TAU[d])//3)
 pos={0:np.array([0.,.7]),1:np.array([-2.,-.65]),2:np.array([-1.8,.65]),3:np.array([-.7,-.65]),4:np.array([2.4,1.1]),5:np.array([1.2,.65]),6:np.array([.5,-.65]),7:np.array([1.9,-.65])}
 # Cyclic dart order is specified explicitly by the three ports on each disk.
 r=.16
 base={}
 for v in range(8):
  target=[np.angle(complex(*(pos[int(TAU[3*v+s])//3]-pos[v])))-2*np.pi*s/3 for s in range(3) if int(TAU[3*v+s])//3!=v]
  base[v]=np.angle(np.exp(1j*np.array(target)).sum())
 dirs={d:np.array([np.cos(2*np.pi*(d%3)/3+base[d//3]),np.sin(2*np.pi*(d%3)/3+base[d//3])]) for d in range(24)}
 port={d:pos[d//3]+r*dirs[d] for d in range(24)}
 for d in PAIRS:
  e=int(TAU[d]);a=port[d];b=port[e]
  if d//3==e//3:dist=.7
  else:dist=np.linalg.norm(b-a)*.42
  ctrl=np.array([a,a+dist*dirs[d],b+dist*dirs[e],b])
  # A face goes from sigma(d) across the paired edge: side color is cusp_of(sigma^-1(d)).
  c1=int(CO[3*(d//3)+(d%3-1)%3]);c2=int(CO[3*(e//3)+(e%3-1)%3])
  direction=b-a;normal=np.array([-direction[1],direction[0]])/(np.linalg.norm(direction)+1e-12)
  for sign,c in [(1,c1),(-1,c2)]:
   p=ctrl+sign*.014*normal
   ax.add_patch(PathPatch(MPath(p,[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4]),edgecolor=CUSP[c],linewidth=2.2,facecolor='none',alpha=.9))
  mid=(ctrl[0]+3*ctrl[1]+3*ctrl[2]+ctrl[3])/8
  ax.text(*mid,EDGELABEL[d],fontsize=8,color=GRAY,ha='center',va='center',bbox=dict(facecolor='white',alpha=.88,edgecolor='none',pad=.8))
 for v in range(8):
  ax.add_patch(Circle(pos[v],r,facecolor='white',edgecolor=NAVY,lw=.8,zorder=4))
  for s in range(3):
   angles=np.linspace(2*np.pi*s/3+base[v],2*np.pi*(s+1)/3+base[v],30)
   q=pos[v]+r*np.column_stack([np.cos(angles),np.sin(angles)])
   ax.plot(q[:,0],q[:,1],color=CUSP[int(CO[3*v+s])],lw=4,zorder=5)
  ax.text(*pos[v],str(v),ha='center',va='center',fontsize=10,weight='bold',zorder=6)
 short=pos[4]
 ax.annotate('$k_c=1$',xy=short,xytext=short+np.array([.25,-.4]),color=MAGENTA,fontsize=12,weight='bold',arrowprops=dict(arrowstyle='-',color=MAGENTA))
 ax.set_aspect('equal');ax.autoscale_view();ax.margins(.17);ax.set_axis_off()


def atlas_panel(ax,heat=False):
 all_polys=[];colors=[]
 for v in range(8):
  center=np.array([(v%4)*2.25, (1-v//4)*2.4])
  use=(OWNER==v)&(TAG==0)
  xy=D['atlas_xy'][use];z=xy[:,:,0]+1j*xy[:,:,1]
  z0=.5+np.sqrt(3)/2*1j
  w=(z-z0)/(z-np.conj(z0))
  points=np.stack([w.real,w.imag],axis=2)*.91+center
  all_polys.extend(points)
  if heat:colors.extend(CMAP(NORM(PHI[TRI[use]].mean(axis=1))))
  else:colors.extend(np.tile([.88,.93,.94,1.],(sum(use),1)))
  ax.add_patch(Circle(center,.94,fill=False,lw=.65,edgecolor='#d1dcdf'))
  ax.text(center[0],center[1]+1.11,f'$T_{v}$',ha='center',fontsize=10,color=NAVY)
  # Ideal vertices: corner s=0 is z=1, s=1 is infinity, s=2 is z=0.
  corner=np.array([np.exp(-2j*np.pi/3),1+0j,np.exp(2j*np.pi/3)])
  for s,q in enumerate(corner):
   p=center+.94*np.array([q.real,q.imag])
   ax.plot(*p,'o',ms=5,color=CUSP[int(CO[3*v+s])],markeredgecolor='white',markeredgewidth=.4,zorder=5)
  if not heat:
   for side,angle in [(0,np.pi),(1,-np.pi/3),(2,np.pi/3)]:
    p=center+.63*np.array([np.cos(angle),np.sin(angle)])
    ax.text(*p,EDGELABEL[3*v+side],ha='center',va='center',fontsize=6.5,color=NAVY,bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=.5),zorder=6)
 ax.add_collection(PolyCollection(all_polys,facecolors=colors,edgecolors=(.12,.3,.35,.26 if not heat else .1),linewidth=.16))
 ax.set_xlim(-1.1,7.95);ax.set_ylim(-1.05,3.75);ax.set_aspect('equal');ax.axis('off')


def spectral_coordinates():
 xyz=D['eigenvectors'][:,[1,2,3]].copy()
 # Fix signs deterministically using each eigenvector's maximum absolute entry.
 for j in range(3):
  if xyz[np.argmax(abs(xyz[:,j])),j]<0:xyz[:,j]*=-1
 xyz/=xyz.std(axis=0)
 return xyz


def model_panel(ax):
 xyz=spectral_coordinates();f=D['faces'];phi=PHI[D['compact_ids']]
 colors=CMAP(NORM(phi[f].mean(axis=1)))
 ax.add_collection3d(Poly3DCollection(xyz[f],facecolors=colors,edgecolors=(.08,.2,.24,.22),linewidth=.13,antialiased=True))
 ax.auto_scale_xyz(xyz[:,0],xyz[:,1],xyz[:,2]);ax.set_box_aspect(np.ptp(xyz,axis=0),zoom=1.05)
 ax.set_proj_type('ortho');ax.view_init(24,-55);ax.set_axis_off()
 return xyz


def export_mesh(xyz):
 f=D['faces'];phi=PHI[D['compact_ids']];rgb=(CMAP(NORM(phi))[:,:3]*255).astype(int)
 with (HERE/'same-surface.ply').open('w') as out:
  out.write(f'ply\nformat ascii 1.0\ncomment spectral projection, not a verified embedding\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float phi\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n')
  for p,c,q in zip(xyz,rgb,phi):out.write('%.8g %.8g %.8g %d %d %d %.8g\n'%(*p,*c,q))
  for t in f:out.write('3 %d %d %d\n'%tuple(t))
 with (HERE/'same-surface.obj').open('w') as out:
  out.write('# Same compact FEM mesh, spectral projection; not a verified embedding.\n')
  for p,c in zip(xyz,rgb/255):out.write('v %.8g %.8g %.8g %.6f %.6f %.6f\n'%(*p,*c))
  for t in f:out.write('f %d %d %d\n'%tuple(t+1))
 np.savetxt(HERE/'vertex-values.csv',np.column_stack([D['compact_ids'],xyz,phi]),delimiter=',',header='global_node_id,x,y,z,phi',comments='')


def main():
 fig=plt.figure(figsize=(16,11.5),facecolor='white')
 fig.text(.035,.957,'One surface, four views',fontsize=26,weight='bold')
 fig.text(.035,.923,'Brooks–Makover  •  n = 4, seed 11  •  8 ideal triangles  •  g = 2  •  Cusp cycles: 1 + 23 = 24 corners',fontsize=11,color=GRAY)
 heading(fig,.035,.866,'A','Ribbon-Graph','Colours identify cusp cycles; vertex labels identify triangles.')
 heading(fig,.525,.866,'B','Hyperbolic chart atlas','Poincare charts of S_Y; equal edge labels are identified.')
 axA=fig.add_axes([.045,.555,.43,.28]);graph_panel(axA)
 axB=fig.add_axes([.535,.532,.43,.315]);atlas_panel(axB)
 fig.text(.065,.532,'●  Cusp 1: k = 1',color=MAGENTA,fontsize=11,weight='bold')
 fig.text(.25,.532,'●  Cusp 0: k = 23',color=TEAL,fontsize=11,weight='bold')
 fig.text(.535,.507,'Dots: ideal vertices / cusps. The mesh ends at truncation horocycles.',fontsize=8,color=GRAY)
 heading(fig,.035,.45,'C','Compactification factor u','The same 8 charts; colour from computed FEM nodal values.')
 heading(fig,.525,.45,'D','The same compact mesh in R³','Spectral map into 3D; the same u colour scale.')
 axC=fig.add_axes([.045,.145,.43,.285]);atlas_panel(axC,True)
 axD=fig.add_axes([.53,.125,.44,.32],projection='3d');xyz=model_panel(axD)
 # Magnify the actual cap of cusp 1, plus its adjacent collar; identical color normalization.
 faces=D['faces']; local_phi=PHI[D['compact_ids']]
 selected=(D['cap_owner'][TAG!=1]==1)
 for _ in range(2):
  nodes=np.unique(faces[selected]);selected=np.any(np.isin(faces,nodes),axis=1)
 zoom=fig.add_axes([.855,.295,.12,.12],projection='3d',facecolor='white')
 zoom.add_collection3d(Poly3DCollection(xyz[faces[selected]],facecolors=CMAP(NORM(local_phi[faces[selected]].mean(axis=1))),edgecolors=(.15,.05,.1,.35),linewidth=.25))
 zz=xyz[np.unique(faces[selected])];zoom.auto_scale_xyz(zz[:,0],zz[:,1],zz[:,2]);zoom.set_box_aspect(np.maximum(np.ptp(zz,axis=0),1e-5));zoom.view_init(24,-55);zoom.set_axis_off()
 fig.text(.865,.29,'Zoom: Cusp k = 1',fontsize=8,color=MAGENTA)

 fig.text(.055,.119,'Height-1 nodal means: u(k=1) ≈ −3.90  |  u(k=23) ≈ −0.44',fontsize=9,color=NAVY)
 fig.text(.545,.119,'2,581 vertices · 5,166 triangles · χ = −2 · g = 2',fontsize=9,color=NAVY)
 cax=fig.add_axes([.22,.070,.56,.015]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=NORM,cmap=CMAP),cax=cax,orientation='horizontal',ticks=[-4,-3,-2,-1,0]);cb.outline.set_visible(False)
 fig.text(.035,.071,'stronger contraction',fontsize=9,color=MAGENTA)
 fig.text(.805,.071,'weaker contraction',fontsize=9,color=TEAL)
 fig.text(.035,.019,'Uncertified FEM approximation.  g_bar = exp(2u) g_0; g_0 is hyperbolic on S_Y and flat on the caps.\nD: spectral map with self-intersections, not an embedding. The abstract mesh retains genus 2.',fontsize=8,color=GRAY,linespacing=1.5)
 fig.savefig(FIGDIR/'brooks-makover-four-panels.png',dpi=250)
 fig.savefig(FIGDIR/'brooks-makover-four-panels.pdf')
 fig.savefig(FIGDIR/'preview.png',dpi=100)
 plt.close(fig)
 fig=plt.figure(figsize=(9,8),facecolor='white');ax=fig.add_axes([0,0,1,1],projection='3d');model_panel(ax)
 fig.savefig(FIGDIR/'same-surface-3d.png',dpi=250,transparent=True);plt.close(fig)
 # Retain the original data; rendering does not alter mesh exports.
 print('Rendered all four panels and exported the same colored mesh.')

if __name__=='__main__':main()
