import numpy as np
from matplotlib import pyplot as plt
from matplotlib import animation
import os
import pyvista as pv

## choose the timestep of the simulation to visualize ##
timestamp = '2026-07-20--10_12_20'
plot_every_other = 10
fps = 12
cmap = 'plasma'
obs_color = np.array([155,155,200])


## This may need to be changed if more obstacles besides sphere and silo are added ##
timestep_vals = np.load(f'./data/plots/{timestamp}/timestep_vals.npy')
xx = np.load(f'./data/plots/{timestamp}/xx.npy')
yy = np.load(f'./data/plots/{timestamp}/yy.npy')
zz = np.load(f'./data/plots/{timestamp}/zz.npy')
obs = np.load(f'./data/plots/{timestamp}/obstacle.npy')
params = np.load(f'./data/plots/{timestamp}/shape_params.npy')

# setup grids to plot
y_slice = np.argmin(np.abs(yy - params[1]))
z_slice = np.argmin(np.abs(zz - params[2]))
Y,Z,X = np.meshgrid(yy,zz,xx, indexing='ij')
fname = f'./data/plots/{timestamp}/C_plots.npy'
plots = np.load(fname)

grid = pv.StructuredGrid(X,Y,Z)
plot = plots[:,:,:,0]
grid['c'] = plot.transpose((2,1,0)).ravel()

Lx = np.max(xx)
Ly = np.max(yy)
Lz = np.max(zz)

pl = pv.Plotter()
pl.camera.position = (params[0],-4*Ly,params[2]+Lz)
pl.camera.focal_point = (params[0], params[1], params[2])

# add obstacles
if obs:
    shape = params[-1]
    if shape==0:
        # sphere
        x0 = params[0:3]
        pl.add_mesh(pv.Sphere(radius=params[3],center=x0),color=obs_color)
    elif shape==1:
        x0 = params[0:3]
        pl.add_mesh(pv.Sphere(radius=params[3],center=x0),color=obs_color)
        pl.add_mesh(pv.Cylinder(direction=[0,0,1],radius=params[3],center=[params[0],params[1],params[2]/2], height=params[2]),color=obs_color)
pl.add_mesh(pv.Plane(j_size=55,i_size=55,center=[params[0],params[1],0]),color=[80, 80, 80])

box = pv.Cube(bounds=(0,Lx,0,Ly,0,Lz))
edges = box.extract_all_edges()
pl.add_mesh(edges, show_edges=True, line_width=5, color='k')

txt = pl.add_text(f'{np.round(timestep_vals[0],2)}', position='upper_right', name='txt')

vol = pl.add_volume(grid, scalars = 'c', name='vol',
               scalar_bar_args={'title': 'concentration',
                                'position_x': .22,
                                'position_y': .82,
                                'outline': False,
                                'fmt': '%10.2f',
                                'n_labels': 3},
               cmap = cmap
               )

pl.open_gif(f"./data/gifs/{timestamp}_volume.gif", fps=fps)
print('rendering gif...')
for i in np.arange(0,len(timestep_vals),plot_every_other):
    
    plot = plots[:,:,:,i]

    ds = vol.mapper.dataset
    ds['c'] = plot.transpose((2,1,0)).ravel()
    
    pl.update_scalar_bar_range([0,np.max(plot)], name='concentration')

    pl.remove_actor('txt')
    pl.add_text(f'time: {np.round(timestep_vals[i],2)}', position='upper_right', name='txt')

    pl.write_frame()
pl.close()