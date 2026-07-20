import numpy as np
from matplotlib import pyplot as plt
from matplotlib import animation
import os
import pyvista as pv

## choose the timestep of the simulation to visualize ##
timestamp = '2026-07-02--11_08_06'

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
plotxy = plots[:,z_slice,:,0]
plotxy_zvals = np.zeros(np.shape(plotxy))+zz[z_slice]
plotxz = plots[y_slice,:,:,0]
plotxz_yvals = np.zeros(np.shape(plotxz))+yy[y_slice]

x_gridxy = X[:,z_slice,:]
y_gridxy = Y[:,z_slice,:]

x_gridxz = X[y_slice,:,:]
z_gridxz = Z[y_slice,:,:]

# begin creating grid plotting objects
gridxy = pv.StructuredGrid(x_gridxy, y_gridxy, plotxy_zvals)
gridxy['c'] = plotxy.ravel()

gridxz = pv.StructuredGrid(x_gridxz, plotxz_yvals, z_gridxz)
gridxz['c'] = plotxz.ravel()

cmax = np.max(plots)

plotter = pv.Plotter(notebook=False, off_screen=True)
plotter.camera.position = (params[0],-20,params[2]+15)
plotter.camera.focal_point = (params[0], params[1], params[2])
plotter.add_mesh(
    gridxy,
    lighting=False,
    show_edges=True,
    # clim=[0,cmax],
    cmap='Reds',
    scalar_bar_args={'title': 'gridxy'}
)
plotter.add_mesh(
    gridxz,
    lighting=False,
    show_edges=True,
    # clim=[0,cmax],
    cmap='Reds',
    scalar_bar_args={'title': 'gridxz'}
)

# draw obstacles
if obs:
    shape = params[-1]
    if shape==0:
        # sphere
        x0 = params[0:3]
        plotter.add_mesh(pv.Sphere(radius=params[3],center=x0),color=[100,100,100])
    elif shape==1:
        x0 = params[0:3]
        plotter.add_mesh(pv.Sphere(radius=params[3],center=x0),color=[100,100,100])
        plotter.add_mesh(pv.Cylinder(direction=[0,0,1],radius=params[3],center=[params[0],params[1],params[2]/2], height=params[2]),color=[100,100,100])
plotter.add_mesh(pv.Plane(j_size=24,i_size=24,center=[params[0],params[1],0]),color=[80, 80, 80])

# create gif
plotter.open_gif(f"./data/gifs/{timestamp}_planes.gif")
for i in np.arange(len(timestep_vals)):
    
    plotxy = plots[:,z_slice,:,i]
    gridxy["c"] = plotxy.transpose().ravel()
    plotter.update_scalar_bar_range([0,np.max(plotxy)],name='gridxy')

    plotxz = plots[y_slice,:,:,i]
    gridxz["c"] = plotxz.transpose().ravel()

    plotter.update_scalar_bar_range([0,np.max(plotxz)],name='gridxz')

    plotter.write_frame()
plotter.close()