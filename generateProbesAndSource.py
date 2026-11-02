import math
import os
import sys

xpos = [32, 16, 8, 4]
ypos = [-2, 0, 2]
zpos = [2, 4, 6]

fp = open("probeLocations.H", "w")
fs = open("sourceLocations.H", "w")
fn = open("cNames.H", "w")
counter = 0
for x in xpos:
    for y in ypos:
        for z in zpos:
            fp.write(f"( {x} {y} {z} )\n")
            mx = -x
            fs.write(f"( {mx} {y} {z} )\n")
            fn.write(f"c{counter}\n")
            counter = counter + 1

